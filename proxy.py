import os
import sys
import json
import uvicorn
import uuid
import argparse
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from httpx import AsyncClient, Timeout, Limits
from datetime import datetime
from dotenv import load_dotenv
from loguru import logger
from pathlib import Path

# ==================== 环境配置 ====================
load_dotenv()

parser = argparse.ArgumentParser(description="vLLM Proxy")
parser.add_argument("--port", type=int, help="PORT (backend)")
parser.add_argument("--proxy_port", type=int, help="PROXY_PORT (proxy)")
parser.add_argument("--model_name", type=str, help="MODEL_NAME")
args = parser.parse_args()

HOST = os.getenv("HOST", "0.0.0.0")
PORT = args.port or int(os.getenv("PORT", 50000))
MODEL_NAME = args.model_name or os.getenv("MODEL_NAME", "qwen3.6-27b")
PROXY_PORT = args.proxy_port or int(os.getenv("PROXY_PORT", 50001))
API_BASE_URL = f"http://{HOST}:{PORT}/v1"

# ==================== 日志配置 ====================
LOG_ROOT = "/data/log"
LOG_FILE = os.path.join(LOG_ROOT, f"vLLM_proxy_{MODEL_NAME}.log")
TEMP_ROOT = "/data/log/temp"
TEMP_JSONL = os.path.join(TEMP_ROOT, f"{MODEL_NAME}.jsonl")

log_on = True
os.makedirs(LOG_ROOT, exist_ok=True)

if log_on:
    logger.remove()

    logger.add(
        sink=LOG_FILE,
        rotation="00:00",
        retention="1 days",
        level="INFO",
        format="{message}",
        encoding="utf-8",
        enqueue=True,
        backtrace=True,
        diagnose=True,
        mode="w"
    )
logger.add(sys.stderr, format="{time:HH:mm:ss} | {level} | {message}", colorize=False)

EMOJI_MAP = {"Hermes": "🐎", "OpenClaw": "🦀", "Claude": "🤖", "Unknown": "❓"}
STOP_REASON_DIC = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}

# ==================== 应用初始化 ====================
# 全局异步客户端
http_client = AsyncClient(
    timeout=Timeout(connect=10.0, read=1200.0, write=120.0, pool=60.0),
    limits=Limits(
        max_connections=200,
        max_keepalive_connections=50,
        keepalive_expiry=300
    ),
    follow_redirects=True
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await http_client.aclose()
    logger.info("服务已关闭，客户端已释放")

app = FastAPI(title=f"vLLM Proxy {PROXY_PORT} → {PORT} (OpenAI + Anthropic 兼容)", lifespan=lifespan)

# ==================== 日志工具 ====================
def ensure_log_dir():
    os.makedirs(TEMP_ROOT, exist_ok=True)

def log_json(data: dict | list, path: str, mode: str = "w"):
    if not log_on or not path:
        return

    try:
        ensure_log_dir()
        if mode == "w":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        elif mode == "a":
            line = json.dumps(data, ensure_ascii=False, default=str) + "\n\n"
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception as e:
        logger.error(f"[LOG_JSON] 写入失败: {e}")

async def async_log_json(data: dict | list, path: str, mode: str = "w"):
    await asyncio.to_thread(log_json, data, path, mode)

# ==================== 通用：消息日志打印 ====================
def _new_msg_log(messages: list, target_url: str, agent_type: str, extra_msg: list | None = None):
    logger.info(f"{'═' * 15} {EMOJI_MAP.get(agent_type, '❓')} {'═' * 15}")
    logger.success(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |{agent_type} → {target_url}")

    if extra_msg:
        asyncio.create_task(async_log_json(extra_msg[-1], TEMP_JSONL, mode="a"))
        asyncio.create_task(async_log_json(messages[-1], TEMP_JSONL, mode="a"))

    if not messages:
        return
    try:
        last_msg = messages[-1]
        role = last_msg.get("role", "unknown")
        if role == "tool":
            role = "toolResult"
        content = last_msg.get("content", "")
        text = []
        if isinstance(content, str):
            text.append(content.strip())
        elif isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    text.append(c.get("text", ""))
                if isinstance(c, dict) and c.get("type") == "image_url" and "<image>" not in text:
                    text = ["<image> base64"] + text
        text = "\n".join(text).strip()
        logger.info(f"[{role.upper()}] {text.strip()[:150]}")
    except Exception as e:
        logger.warning(f"_new_msg_log 异常: {e}")

# ==================== OpenAI 接口 ====================
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    target_url = f"{API_BASE_URL}/chat/completions"
    headers = dict(request.headers)
    body = await request.json()
    stream = body.get("stream", False)

    for k in ("content-length", "host", "connection"):
        headers.pop(k, None)

    messages = body.get("messages", [])
    agent_type = "Unknown"
    if messages:
        if messages[0].get("role") == "system":
            content = messages[0].get("content", "")
            if "Hermes" in content:
                agent_type = "Hermes"
            elif "OpenClaw" in content:
                agent_type = "OpenClaw"

    _new_msg_log(messages, target_url, agent_type)

    log_data = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "forward_url": target_url,
        "headers": headers,
        "body": body
    }
    asyncio.create_task(async_log_json(log_data, f"{TEMP_ROOT}/{MODEL_NAME}_{agent_type}.json"))

    # ==================== 非流式 ====================
    if not stream:
        try:
            resp = await http_client.post(target_url, headers=headers, json=body, timeout=120)
            resp.raise_for_status()
            oai_result = resp.json()

            usage = oai_result.get("usage", {})
            choices = oai_result.get("choices", [])
            if not choices:
                return JSONResponse(content=oai_result, status_code=resp.status_code)

            choice = choices[0]
            message = choice.get("message", {})
            finish_reason = choice.get("finish_reason", "")
            if (stop_reason := STOP_REASON_DIC.get(finish_reason)) is None:
                stop_reason = "end_turn"
                logger.warning(f"未知 finish_reason: {finish_reason}")

            content = message.get("content", "")
            tool_calls = message.get("tool_calls", [])

            logger.info(f"Non-streaming 🔇🔇🔇")
            if usage:
                in_tk = usage.get('prompt_tokens', 0)
                out_tk = usage.get('completion_tokens', 0)
                logger.success(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |<in={in_tk} out={out_tk} total={usage.get('total_tokens',0)}> | {stop_reason}")
            if content:
                logger.info(f"[ASSISTANT] {content.strip()[:150]}")
            if tool_calls:
                for tc in tool_calls:
                    try:
                        tool_name = tc.get("function", {}).get("name", "")
                        tool_args = tc.get("function", {}).get("arguments", "")
                        tool_json = json.loads(tool_args) if tool_args.strip() else {}
                        safe_msg = f"[TOOL] <{tool_name}>: {json.dumps(tool_json, ensure_ascii=False)}"
                        logger.info(safe_msg)
                    except (json.JSONDecodeError, ValueError) as e:
                        logger.warning(f"[TOOL_ARGS] 解析失败 {tool_name}: {e}")

            return JSONResponse(content=oai_result, status_code=resp.status_code)
        except Exception as e:
            logger.error(f"OpenAI非流式异常: {e}")
            return JSONResponse({"error": "backend error"}, status_code=500)

    # ==================== 流式 ====================
    async def stream_generator():
        output_buffer = []
        tool_buffer = []
        tool_json_list = []
        tool_name_list = []
        usage = None

        try:
            async with http_client.stream("POST", target_url, headers=headers, json=body, timeout=600) as resp:
                async for chunk in resp.aiter_bytes():
                    yield chunk
                    try:
                        chunk_str = chunk.decode("utf-8").strip()
                        if not chunk_str.startswith("data:"):
                            continue
                        data_str = chunk_str[5:]

                        if "[DONE]" in data_str:
                            return

                        data = json.loads(data_str)
                        choices = data.get("choices", [])
                        if not choices:
                            continue
                        choice = choices[0]

                        if finish_reason := choice.get("finish_reason", ""):
                            usage = data.get("usage", {})
                            in_tk = usage.get("prompt_tokens", 0)
                            out_tk = usage.get("completion_tokens", 0)
                            if (stop_reason := STOP_REASON_DIC.get(finish_reason)) is None:
                                stop_reason = "end_turn"
                                logger.warning(f"未知 finish_reason: {finish_reason}")
                            logger.success(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |<in={in_tk} out={out_tk} total={usage.get('total_tokens',0)}> | {stop_reason} ")

                            if text := ''.join(output_buffer):
                                logger.info(f"[ASSISTANT] {text[:200]}")
                            if stop_reason == "tool_use" and tool_name_list:
                                if tool_buffer:
                                    tool_json_list.append(''.join(tool_buffer))
                                    tool_buffer = []
                                for tname, tjson_str in zip(tool_name_list, tool_json_list):
                                    try:
                                        tjson = json.loads(tjson_str)
                                        safe_msg = f"[TOOL] <{tname}>: {json.dumps(tjson, ensure_ascii=False)}"
                                        logger.info(safe_msg)
                                    except (json.JSONDecodeError, ValueError) as e:
                                        logger.warning(f"[TOOL_ARGS] 解析失败 {tname}: {e}")
                            continue

                        delta = choice.get("delta", {})
                        if delta.get("role"):
                            continue

                        if content := delta.get("content", ""):
                            output_buffer.append(content)

                        if tool_calls := delta.get("tool_calls", []):
                            if len(tool_calls) > 1:
                                logger.warning(f"[STREAM] 多个 tool_calls，仅处理第一个")
                            tool_call = tool_calls[0]

                            if tool_call.get("id"):
                                function = tool_call.get("function", {})
                                tool_name = function.get("name", "")
                                tool_name_list.append(tool_name)
                                if tool_buffer:
                                    tool_json_list.append(''.join(tool_buffer))
                                    tool_buffer = []
                                continue

                            function = tool_call.get("function", {})
                            tool_arguments = function.get("arguments", "")
                            tool_buffer.append(tool_arguments)

                    except Exception as e:
                        logger.warning(f"[STREAM_PARSE_ERROR] {e}")
                        pass
        except Exception as e:
            logger.error(f"流式异常: {e}")

    return StreamingResponse(stream_generator(), media_type="text/event-stream; charset=utf-8")

# ==================== Anthropic 兼容接口 ====================
@app.post("/anthropic/v1/messages")
async def anthropic_messages(request: Request):
    target_url = f"{API_BASE_URL}/chat/completions"
    anth_headers = dict(request.headers)
    anth_body = await request.json()
    anth_messages = anth_body.get("messages", [])
    anth_system = anth_body.get("system", [])
    anth_tools = anth_body.get("tools", [])
    model = anth_body.get("model", MODEL_NAME)
    model = MODEL_NAME # anthropic模型名称不一定按照settings
    max_tokens = anth_body.get("max_tokens", 512)
    stream = anth_body.get("stream", False)

    auth = anth_headers.get("authorization")
    if not auth:
        logger.warning("Anthropic 请求缺少 authorization 头")
        return JSONResponse({"error": "missing authorization header"}, status_code=401)

    oai_headers = {
        "Content-Type": "application/json",
        "Authorization": auth
    }
    log_data = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "forward_url": target_url,
        "headers": anth_headers,
        "body": anth_body
    }
    asyncio.create_task(async_log_json(log_data, f"{TEMP_ROOT}/{MODEL_NAME}_ANTH.json"))

    # 系统提示词转换
    system_text = ""
    if isinstance(anth_system, list):
        system_parts = []
        for msg in anth_system:
            if msg.get("type") == "text":
                system_parts.append(msg.get("text", ""))
        system_text = "\n".join(system_parts).strip()
    elif isinstance(anth_system, str):
        system_text = anth_system.strip()

    oai_messages = [{"role": "system", "content": system_text}] if system_text else []

    # 消息格式转换
    for msg in anth_messages:
        role = msg.get("role", "")
        content = msg.get("content", [])
        if role == "user":
            text_parts = []
            image_parts = []
            tool_msg = []
            if isinstance(content, str):
                text_parts.append(content.strip())
            else:
                for c in content:
                    ct = c.get("type")
                    if ct == "text":
                        text_parts.append(c.get("text", ""))
                    elif ct == "image":
                        source = c.get("source", {})
                        if source.get("type") == "base64":
                            media_type = source.get("media_type", "image/png")
                            b64data = source.get("data", "")
                            image_parts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:{media_type};base64,{b64data}"}
                            })
                    elif ct == "tool_result":
                        tool_call_id = c.get("tool_use_id", f"call_{uuid.uuid4().hex[:24]}")
                        tool_content = c.get("content", "")
                        tool_msg.append({
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": tool_content
                        })

            user_content = []
            if text_parts:
                user_content.append({"type": "text", "text": "\n".join(text_parts).strip()})
            user_content.extend(image_parts)
            if user_content:
                if len(user_content) == 1 and user_content[0].get("type") == "text":
                    oai_messages.append({"role": "user", "content": user_content[0]["text"]})
                else:
                    oai_messages.append({"role": "user", "content": user_content})
            oai_messages.extend(tool_msg)

        elif role == "assistant":
            text_parts = []
            tool_calls = []
            for c in content:
                if c.get("type") == "text":
                    text_parts.append(c.get("text", ""))
                elif c.get("type") == "tool_use":
                    tool_id = c.get("id", f"call_00_{uuid.uuid4().hex[:24]}")
                    tool_calls.append({
                        "id": tool_id,
                        "type": "function",
                        "function": {
                            "name": c.get("name"),
                            "arguments": json.dumps(c.get("input", {}), ensure_ascii=False)
                        }
                    })
            assistant_msg = {"role": "assistant", "content": "\n".join(text_parts).strip()}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            oai_messages.append(assistant_msg)

    # 工具转换
    openai_tools = [{
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t.get("input_schema", {})
        }
    } for t in anth_tools]

    oai_body = {
        "model": model,
        "messages": oai_messages,
        "max_tokens": max_tokens,
        "stream": stream,
        "parallel_tool_calls": True
    }
    if openai_tools:
        oai_body["tools"] = openai_tools

    _new_msg_log(oai_messages, target_url, 'Claude', extra_msg=anth_messages)

    log_data = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "forward_url": target_url,
        "headers": oai_headers,
        "body": oai_body
    }
    asyncio.create_task(async_log_json(log_data, f"{TEMP_ROOT}/{MODEL_NAME}_OAI.json"))

    # ==================== 非流式 ====================
    if not stream:
        try:
            resp = await http_client.post(target_url, headers=oai_headers, json=oai_body, timeout=120)
            resp.raise_for_status()
            oai_result = resp.json()

            asyncio.create_task(async_log_json(oai_result, TEMP_JSONL, mode="a"))

            message_id = oai_result.get("id", "").strip()
            try:
                uuid.UUID(message_id, version=4)
            except (ValueError, AttributeError):
                message_id = str(uuid.uuid4())

            usage = oai_result.get("usage", {})
            choices = oai_result.get("choices", [])
            if not choices:
                anth_resp = {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [{"type": "text", "text": ""}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0
                    }
                }
                return JSONResponse(anth_resp)

            choice = choices[0]
            message = choice.get("message", {})
            role = message.get("role", "")
            content = message.get("content", "")
            finish_reason = choice.get("finish_reason", "")
            if (stop_reason := STOP_REASON_DIC.get(finish_reason)) is None:
                stop_reason = "end_turn"
                logger.warning(f"未知 finish_reason: {finish_reason}")

            tool_calls = message.get("tool_calls", [])
            
            # anth_content = [{"type":"thinking","thinking":"","signature":str(uuid.uuid4())}]
            anth_content = []
            tool_list = []

            logger.info(f"Non-streaming 🔇🔇🔇")
            if usage:
                in_tk = usage.get('prompt_tokens', 0)
                out_tk = usage.get('completion_tokens', 0)
                logger.success(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |<in={in_tk} out={out_tk} total={usage.get('total_tokens',0)}>")
            if content:
                anth_content.append({"type": "text", "text": content})
                logger.info(f"[ASSISTANT] {content.strip()[:150]}")

            if tool_calls:
                for idx, tc in enumerate(tool_calls):
                    try:
                        tool_id = f"call_{idx:02d}_{uuid.uuid4().hex[:24]}"
                        tool_name = tc.get("function", {}).get("name", "")
                        tool_args = tc.get("function", {}).get("arguments", "")
                        tool_json = json.loads(tool_args) if tool_args.strip() else {}
                        tool_list.append({"type": "tool_use", "id": tool_id, "name": tool_name, "input": tool_json})
                        safe_msg = f"[TOOL] <{tool_name}>: {json.dumps(tool_json, ensure_ascii=False)}"
                        logger.info(safe_msg)
                    except (json.JSONDecodeError, ValueError) as e:
                        logger.warning(f"[TOOL_ARGS] 解析失败 {tool_name}: {e}")
            anth_content.extend(tool_list)

            anth_resp = {
                "id": message_id,
                "type": "message",
                "role": role,
                "model": model,
                "content": anth_content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": usage.get("completion_tokens", 0),
                    "service_tier": "standard"
                }
            }

            asyncio.create_task(async_log_json(anth_resp, TEMP_JSONL, mode="a"))
            return JSONResponse(anth_resp)
        except Exception as e:
            logger.error(f"Anthropic非流式异常: {e}")
            return JSONResponse({"error": "backend error"}, status_code=500)

    # ==================== 流式 ====================
    async def event_generator():
        index = 0
        has_text = False
        has_tool = False
        output_buffer = []
        tool_buffer = []
        tool_json_list = []
        tool_name_list = []
        oai_chunks = []
        anth_chunks = []

        try:
            async with http_client.stream("POST", target_url, headers=oai_headers, json=oai_body, timeout=600) as resp:
                async for chunk in resp.aiter_bytes():
                    try:
                        chunk_str = chunk.decode("utf-8").strip()
                        if not chunk_str.startswith("data:"):
                            continue
                        data_str = chunk_str[5:]

                        if "[DONE]" in data_str:
                            anth_chunk = {'type':'message_stop'}
                            anth_chunks.append(anth_chunk)
                            yield f"event: message_stop\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            asyncio.create_task(async_log_json(oai_chunks, TEMP_JSONL, mode="a"))
                            asyncio.create_task(async_log_json(anth_chunks, TEMP_JSONL, mode="a"))
                            return

                        data = json.loads(data_str)
                        oai_chunks.append(data)
                        choices = data.get("choices", [])
                        if not choices:
                            continue
                        choice = choices[0]

                        if finish_reason := choice.get("finish_reason", ""):
                            if has_text or has_tool:
                                anth_chunk = {'type':'content_block_stop','index':index}
                                anth_chunks.append(anth_chunk)
                                yield f"event: content_block_stop\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                            usage = data.get("usage", {})
                            in_tk = usage.get("prompt_tokens", 0)
                            out_tk = usage.get("completion_tokens", 0)
                            if (stop_reason := STOP_REASON_DIC.get(finish_reason)) is None:
                                stop_reason = "end_turn"
                                logger.warning(f"未知 finish_reason: {finish_reason}")
                            logger.success(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |<in={in_tk} out={out_tk} total={usage.get('total_tokens',0)}> | {stop_reason}")

                            if text := ''.join(output_buffer):
                                logger.info(f"[ASSISTANT] {text[:200]}")
                            if stop_reason == "tool_use" and tool_name_list:
                                if tool_buffer:
                                    tool_json_list.append(''.join(tool_buffer))
                                    tool_buffer = []
                                for tname, tjson_str in zip(tool_name_list, tool_json_list):
                                    try:
                                        tjson = json.loads(tjson_str)
                                        safe_msg = f"[TOOL] <{tname}>: {json.dumps(tjson, ensure_ascii=False)}"
                                        logger.info(safe_msg)
                                    except (json.JSONDecodeError, ValueError) as e:
                                        logger.warning(f"[TOOL_ARGS] 解析失败 {tname}: {e}")

                            anth_chunk = {'type':'message_delta','delta':{'stop_reason':stop_reason,'stop_sequence':None},'usage':{'input_tokens':in_tk,'cache_creation_input_tokens':0,'cache_read_input_tokens':0,'output_tokens':out_tk,'service_tier':'standard'}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: message_delta\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            continue

                        delta = choice.get("delta", {})
                        if role := delta.get("role"):
                            message_id = data.get("id", str(uuid.uuid4()))
                            try:
                                uuid.UUID(message_id, version=4)
                            except (ValueError, AttributeError):
                                message_id = str(uuid.uuid4())
                            usage = data.get("usage", {})
                            in_tk = usage.get("prompt_tokens", 0)
                            out_tk = usage.get("completion_tokens", 0)

                            anth_chunk = {'type':'message_start','message':{'id':message_id,'type':'message','role':role,'model':model,'content':[],'stop_reason':None,'stop_sequence':None,'usage':{'input_tokens':in_tk,'cache_creation_input_tokens':0,'cache_read_input_tokens':0,'output_tokens':out_tk,'service_tier':'standard'}}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: message_start\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            
                            # thinking 板块
                            '''
                            anth_chunk = {'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':'','signature':''}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_start\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            
                            anth_chunk = {'type':'content_block_delta','index':0,'content_block':{'type':'thinking','thinking':''}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_delta\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                            anth_chunk = {'type':'content_block_delta','index':0,'delta':{'type':'signature_delta','signature':str(uuid.uuid4())}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_delta\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                            anth_chunk = {'type':'content_block_stop','index':0}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_stop\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            '''
                            continue

                        if content := delta.get("content", ""):
                            output_buffer.append(content)
                            if not has_text:
                                has_text = True
                                anth_chunk = {'type':'content_block_start','index':index,'content_block':{'type':'text','text':''}}
                                anth_chunks.append(anth_chunk)
                                yield f"event: content_block_start\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                            anth_chunk = {'type':'content_block_delta','index':index,'delta':{'type':'text_delta','text':content}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_delta\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                            continue

                        if tool_calls := delta.get("tool_calls", []):
                            if has_text and not has_tool:
                                anth_chunk = {'type':'content_block_stop','index':index}
                                anth_chunks.append(anth_chunk)
                                yield f"event: content_block_stop\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                                index += 1

                            if len(tool_calls) > 1:
                                logger.warning(f"[STREAM] 多个 tool_calls，仅处理第一个")
                            tool_call = tool_calls[0]
                            idx = tool_call.get("index", 0)

                            if original_id := tool_call.get("id", ""):
                                if not has_tool:
                                    has_tool = True
                                else:
                                    anth_chunk = {'type':'content_block_stop','index':index}
                                    index += 1
                                    anth_chunks.append(anth_chunk)
                                    yield f"event: content_block_stop\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                                function = tool_call.get("function", {})
                                tool_name = function.get("name", "")
                                tool_id = f"call_{idx:02d}_{original_id[-24:]}"
                                tool_name_list.append(tool_name)
                                if tool_buffer:
                                    tool_json_list.append(''.join(tool_buffer))
                                    tool_buffer = []

                                anth_chunk = {'type':'content_block_start','index':index,'content_block':{'type':'tool_use','id':tool_id,'name':tool_name,'input':{}}}
                                anth_chunks.append(anth_chunk)
                                yield f"event: content_block_start\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"
                                continue

                            function = tool_call.get("function", {})
                            tool_arguments = function.get("arguments", "")
                            tool_buffer.append(tool_arguments)

                            anth_chunk = {'type':'content_block_delta','index':index,'delta':{'type':'input_json_delta','partial_json':tool_arguments}}
                            anth_chunks.append(anth_chunk)
                            yield f"event: content_block_delta\ndata: {json.dumps(anth_chunk, ensure_ascii=False)}\n\n"

                    except Exception as e:
                        logger.warning(f"[ANTH_STREAM_ERROR] {e}")
                        pass
        except Exception as e:
            logger.error(f"Anthropic流式异常: {e}")

    return StreamingResponse(event_generator(), media_type="text/event-stream; charset=utf-8")

@app.head("/anthropic")
async def anthropic_head():
    return JSONResponse({"status": "ok"})

# ==================== 模型列表 ====================
@app.get("/v1/models")
async def list_models(request: Request):
    target_url = f"{API_BASE_URL}/models"
    headers = {k: v for k, v in request.headers.items() if k.lower() != "host"}
    try:
        resp = await http_client.get(target_url, headers=headers, timeout=5)
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except Exception:
        return JSONResponse({"error": "fetch models failed"}, status_code=500)

# ==================== 启动 ====================
if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info(f"[STARTUP] vLLM Proxy 启动")
    logger.info(f"[STARTUP] 代理端口: {PROXY_PORT}")
    logger.info(f"[STARTUP] 后端端口: {PORT}")
    logger.info(f"[STARTUP] 模型: {MODEL_NAME}")
    logger.info("=" * 50)

    uvicorn.run(
        app,
        host=HOST,
        port=PROXY_PORT,
        log_level="info",
        access_log=False
    )
