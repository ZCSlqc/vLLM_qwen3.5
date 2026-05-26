import requests
import json
import os
from loguru import logger

# ===================== 配置（仅定义，不执行） =====================
APP_ID = "cli_a92d5d6b69395cd6"
APP_SECRET = "JfbVI1GUPDsioTOtPzHSffuFKtg0nYYm"
GROUP_CHAT_ID = "oc_948d9a67d6185924de6f1d74b8382935"
SAVE_DIR = "/home/zigaa/.openclaw/media/inbound"
# =================================================================

def get_tenant_token():
    """获取飞书租户凭证 token"""
    try:
        logger.debug("开始获取 tenant_access_token...")
        resp = requests.post(
            "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
            json={"app_id": APP_ID, "app_secret": APP_SECRET},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        
        if data.get("code") != 0:
            logger.error(f"获取token失败，飞书接口返回错误：{data}")
            return None
        
        token = data["tenant_access_token"]
        logger.debug("成功获取 tenant_access_token")
        return token
    
    except requests.exceptions.RequestException as e:
        logger.exception(f"获取token网络请求异常")
        return None
    except Exception as e:
        logger.exception(f"获取token未知异常")
        return None


def fetch_prev_image_msgid():
    """
    拉取最新2条，返回【上一条图片消息的 msgid】
    @后调用这个函数！
    """
    try:
        logger.debug("开始拉取群聊历史消息，获取上一条消息ID...")
        token = get_tenant_token()
        if not token:
            logger.error("获取消息失败：token为空")
            return None

        url = "https://open.feishu.cn/open-apis/im/v1/messages"
        params = {
            "container_id": GROUP_CHAT_ID,
            "container_id_type": "chat",
            "page_size": 2,
            "sort_type": "ByCreateTimeDesc"
        }

        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            params=params,
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != 0:
            logger.error(f"拉取消息接口返回错误：code={data.get('code')}, msg={data.get('msg')}")
            return None

        items = data.get("data", {}).get("items", [])
        logger.debug(f"成功拉取到 {len(items)} 条群消息")

        if len(items) >= 2:
            msg_id = items[1]["message_id"]
            logger.debug(f"成功获取上一条消息ID：{msg_id}")
            return msg_id
        else:
            logger.warning(f"消息数量不足2条，无法获取上一条消息，当前数量：{len(items)}")
            return None

    except requests.exceptions.RequestException as e:
        logger.exception("拉取消息网络请求异常")
        return None
    except Exception as e:
        logger.exception("拉取消息未知异常")
        return None


def download_image(message_id, image_key):
    """下载图片到本地"""
    try:
        if not message_id or not image_key:
            logger.error(f"下载图片参数异常：message_id={message_id}, image_key={image_key}")
            return None

        logger.debug(f"开始下载图片：image_key={image_key}")
        os.makedirs(SAVE_DIR, exist_ok=True)

        token = get_tenant_token()
        if not token:
            logger.error("下载图片失败：token获取失败")
            return None

        url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/resources/{image_key}"
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            params={"type": "image"},
            timeout=30
        )

        if resp.status_code != 200:
            logger.error(f"图片下载失败，HTTP状态码：{resp.status_code}, 响应内容：{resp.text[:200]}")
            return None

        path = os.path.join(SAVE_DIR, f"{image_key}.jpg")
        with open(path, "wb") as f:
            f.write(resp.content)
        
        file_size = round(len(resp.content) / 1024, 2)
        logger.debug(f"图片下载并保存成功：{path}，文件大小：{file_size} KB")
        return path

    except requests.exceptions.RequestException as e:
        logger.exception("下载图片网络异常")
        return None
    except Exception as e:
        logger.exception("下载图片未知异常")
        return None

# ===================== 测试入口（仅直接运行时执行） =====================
if __name__ == "__main__":
    logger.debug("=" * 50)
    logger.debug("飞书图片下载工具 - 启动测试")
    logger.debug("=" * 50)

    msgid = fetch_prev_image_msgid()
    image_key = "img_v3_02100_6bf33eea-f695-407f-8cea-a9671a74e76g"
    
    if msgid:
        img_path = download_image(msgid, image_key)
    else:
        logger.error("无法下载图片：消息ID获取失败")

    logger.debug("测试流程执行完成\n")




    # ==================== 图片注入 ====================
    # image_path = None
    # if "Chat history since last reply" in text:
    #     try:
    #         clean_text = re.sub(r"\n\s*", " ", text)
    #         parts = re.split(r"```(?:json)?", clean_text)
    #         parts = [p.strip() for p in parts if p.strip()]
    #         data = json.loads(parts[5])
    #         body_str = data[-1]["body"]
    #         match = re.search(r'"image_key":"(.*?)"', body_str)
    #         if match:
    #             image_key = match.group(1)
    #             message_id = fetch_prev_image_msgid()
    #             if message_id:
    #                 image_path = download_image(message_id, image_key)
    #                 if image_path:
    #                     logger.debug(f"[IMAGE] Loaded successfully")
    #     except Exception:
    #         pass

    # if image_path and os.path.exists(image_path):
    #     try:
    #         with open(image_path, "rb") as f:
    #             base64_str = base64.b64encode(f.read()).decode("utf-8")

    #         new_content = [
    #             {"type": "text", "text": text},
    #             {
    #                 "type": "image_url",
    #                 "image_url": {
    #                     "url": f"data:image/jpeg;base64,{base64_str}"
    #                 }
    #             }
    #         ]
    #         messages[-1] = {"role": role, "content": new_content}
    #         body["messages"] = messages
    #     except Exception as e:
    #         logger.error(f"[IMAGE] Process failed: {e}")