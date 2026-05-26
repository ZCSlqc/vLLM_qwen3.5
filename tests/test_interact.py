import os
import base64
import requests
import json
from dotenv import load_dotenv
from loguru import logger

# 加载环境变量（优先从项目根目录找 .env）
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_env_path = os.path.join(_project_root, ".env")
if os.path.isfile(_env_path):
    load_dotenv(_env_path)
HOST = os.getenv("HOST")
PORT = os.getenv("PORT")
API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
API_BASE_URL = f"http://{HOST}:{PORT}/v1"
# 🔥 新增：ANTHROPIC 接口地址（给 Claude Code 用）
ANTHROPIC_API_URL = f"http://{HOST}:50001/anthropic/v1/messages"

# 测试连通性
def test_connection(url: str) -> bool:
    try:
        res = requests.get(f"{url}/models", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=5)
        if res.status_code == 200:
            logger.success(f"✅ 连通成功：{url}")
            for m in res.json()["data"]:
                logger.info(f"   模型：{m['id']}")
            return True
        logger.error(f"❌ 连通失败：{res.status_code}")
    except Exception as e:
        logger.error(f"❌ 连接异常：{e}")
    return False

# 基础对话测试
def test_chat(url: str, message="你好，请介绍一下自己，100字"):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": message}],
        "temperature": 0.7,
        "max_tokens": 200,
        "stream": False,
        "include_usage": True,
        "reasoning_effort": "none" 
    }
    try:
        res = requests.post(f"{url}/chat/completions", json=payload, headers={"Authorization": f"Bearer {API_KEY}"}, timeout=60)
        if res.status_code == 200:
            data = res.json()
            reply = data["choices"][0]["message"]
            usage = data.get("usage", {})
            logger.success("✅ 对话测试成功")
            logger.info(f"输入 tokens：{usage.get('prompt_tokens', 0)}")
            logger.info(f"输出 tokens：{usage.get('completion_tokens', 0)}")
            logger.info(f"回复：\n{reply}")
        else:
            logger.error(f"❌ 对话失败：{res.status_code}")
    except Exception as e:
        logger.error(f"❌ 对话异常：{e}")

# ToolCall 工具调用测试
def test_tool_call(url: str):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": "今天北京天气多少度？请调用工具查询"}
        ],
        "stream": False,
        "max_tokens": 300,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询城市的实时天气",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "城市名称，例如：北京"
                            }
                        },
                        "required": ["city"]
                    }
                }
            }
        ]
    }

    try:
        res = requests.post(
            f"{url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=60
        )
        if res.status_code == 200:
            data = res.json()
            message = data["choices"][0]["message"]
            
            print("✅ ToolCall 工具调用测试成功")
            print("模型返回：", json.dumps(message, indent=2, ensure_ascii=False))

            # 解析工具调用
            tool_calls = message.get("tool_calls", [])
            if tool_calls:
                for tool in tool_calls:
                    func_name = tool["function"]["name"]
                    args = json.loads(tool["function"]["arguments"])
                    print(f"\n🚀 模型成功调用工具：{func_name}")
                    print(f"📥 工具参数：{args}")
        else:
            print(f"❌ ToolCall 失败：{res.status_code} {res.text}")
    except Exception as e:
        print(f"❌ ToolCall 异常：{e}")

# 图片转 base64
def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# 多模态看图对话
def test_vision_chat(url: str, image_path: str):
    if not os.path.exists(image_path):
        logger.error(f"❌ 图片不存在：{image_path}")
        return

    payload = {
        "model": MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "详细描述这张图片"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_to_base64(image_path)}"}}
            ]
        }],
        "temperature": 0.7,
        "max_tokens": 1024,
        "stream": False
    }
    try:
        res = requests.post(f"{url}/chat/completions", json=payload, headers={"Authorization": f"Bearer {API_KEY}"}, timeout=60)
        if res.status_code == 200:
            reply = res.json()["choices"][0]["message"]["content"]
            logger.success("✅ 多模态测试成功")
            logger.info(f"回复：\n{reply}")
        else:
            logger.error(f"❌ 多模态失败：{res.status_code}")
    except Exception as e:
        logger.error(f"❌ 多模态异常：{e}")

# 交互式聊天
def interactive_chat(url: str):
    logger.info("\n=== 进入交互式对话（输入 exit 退出）===")
    while True:
        q = input("\n请输入问题：").strip()
        if q.lower() in ("exit", "quit", "q"):
            logger.info("=== 退出对话 ===")
            break
        if not q:
            continue

        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": q}],
            "temperature": 0.7,
            "max_tokens": 4096,
            "stream": False
        }
        try:
            res = requests.post(f"{url}/chat/completions", json=payload, headers={"Authorization": f"Bearer {API_KEY}"}, timeout=60)
            if res.status_code == 200:
                reply = res.json()["choices"][0]["message"]["content"]
                logger.success("\n🤖 模型回复：")
                logger.info(reply)
            else:
                logger.error(f"❌ 请求失败：{res.status_code}")
        except Exception as e:
            logger.error(f"❌ 异常：{e}")

# ==============================================================================
# 🔥 新增：ANTHROPIC 协议对话测试（Claude Code 标准格式）
# ==============================================================================
def test_anthropic_chat():
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "max_tokens": 300,
        "messages": [{"role": "user", "content": "用20字介绍人工智能"}]
    }
    try:
        res = requests.post(ANTHROPIC_API_URL, headers=headers, json=payload, timeout=60)
        if res.status_code == 200:
            data = res.json()
            text = data["content"][0]["text"]
            logger.success("✅ ANTHROPIC 对话测试成功")
            logger.info(f"回复：{text}")
        else:
            logger.error(f"❌ ANTHROPIC 对话失败：{res.status_code}")
    except Exception as e:
        logger.error(f"❌ ANTHROPIC 对话异常：{e}")

# ==============================================================================
# 🔥 新增：ANTHROPIC 协议 ToolCall 测试（Claude Code 专用）
# ==============================================================================
def test_anthropic_tool_call():
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "max_tokens": 500,
        "messages": [{"role": "user", "content": "今天北京天气多少度？请调用工具查询"}],
        "tools": [
            {
                "name": "get_weather",
                "description": "查询城市天气",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "城市名称"}},
                    "required": ["city"]
                }
            }
        ]
    }
    try:
        res = requests.post(ANTHROPIC_API_URL, headers=headers, json=payload, timeout=60)
        if res.status_code == 200:
            data = res.json()
            logger.success("✅ ANTHROPIC ToolCall 测试成功")
            logger.info(f"返回：{json.dumps(data, indent=2, ensure_ascii=False)}")
        else:
            logger.error(f"❌ ANTHROPIC ToolCall 失败：{res.status_code}")
    except Exception as e:
        logger.error(f"❌ ANTHROPIC ToolCall 异常：{e}")

# 主入口
if __name__ == "__main__":
    logger.info("========== 开始测试 vLLM 服务 ==========")
    if test_connection(API_BASE_URL):
        logger.info("\n===== 基础对话测试 =====")
        test_chat(API_BASE_URL)

        logger.info("\n===== ToolCall 工具调用测试 =====")
        test_tool_call(API_BASE_URL)

        # logger.info("\n===== ANTHROPIC 对话测试 =====")
        # test_anthropic_chat()

        # logger.info("\n===== ANTHROPIC ToolCall 测试 =====")
        # test_anthropic_tool_call()

        # 测试图片路径（优先用环境变量，fallback 默认）
        _test_pic = os.getenv("TEST_IMAGE_PATH", os.path.join(os.path.dirname(__file__), "..", "assets", "pic", "test.jpg"))
        logger.info("\n===== 多模态测试 =====")
        test_vision_chat(API_BASE_URL, _test_pic)

        logger.info("\n===== 交互式对话 =====")
        interactive_chat(API_BASE_URL)
    logger.info("\n========== 测试结束 ==========")