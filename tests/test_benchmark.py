import os
import time
import sys
import requests
from concurrent.futures import ThreadPoolExecutor
from loguru import logger

# 确保同目录可导入
sys.path.insert(0, os.path.dirname(__file__))
from test_interact import API_KEY, MODEL_NAME, API_BASE_URL, test_connection, test_vision_chat
from dotenv import load_dotenv

# ===================== 配置 =====================
# 加载 .env（优先从项目根目录）
_load_dotenv_done = False
for _candidate in [
    os.path.join(os.path.dirname(__file__), "..", ".env"),
    os.path.join(os.getcwd(), ".env"),
]:
    if os.path.isfile(_candidate):
        load_dotenv(_candidate)
        _load_dotenv_done = True
        break
if not _load_dotenv_done:
    load_dotenv()

TEST_TEXT_PROMPT = "请详细介绍一下人工智能的发展历史"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE_DIR = os.path.join(PROJECT_ROOT, "assets", "pic")

WARMUP_IMAGE = os.path.join(IMAGE_DIR, "test.jpg")
BENCHMARK_IMAGES = ["bird.jpg", "castle.jpg", "doll.jpg", "fish.jpg"]
BENCHMARK_IMAGE_PATHS = [os.path.join(IMAGE_DIR, f) for f in BENCHMARK_IMAGES]

WARMUP_IMAGE_TIMES = 2
WARMUP_TEXT_TIMES = 2

# 并发压测配置（3并发 × 3轮 = 9次请求）
CONCURRENCY = 3
BENCHMARK_ROUNDS = 3

# ===================== 测试函数 =====================
def run_single_chat(url: str) -> float:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": TEST_TEXT_PROMPT}],
        "temperature": 0.7,
        "max_tokens": 4096,
        "stream": False
    }
    start = time.perf_counter()
    try:
        res = requests.post(
            f"{url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=120
        )
        cost = time.perf_counter() - start

        if res.status_code == 200:
            logger.success(f"文字请求耗时：{cost:.2f}s")
        else:
            logger.error(f"请求失败：{res.status_code}")
            return -1
    except Exception as e:
        logger.error(f"请求异常：{e}")
        return -1
    return cost

def run_image_task(url: str, image_path: str) -> float:
    start = time.perf_counter()
    test_vision_chat(url, image_path)
    cost = time.perf_counter() - start
    logger.success(f"图片 {os.path.basename(image_path)} 耗时：{cost:.2f}s")
    return cost

# ===================== 并发执行 =====================
def run_concurrent_batch(url: str, concurrency: int) -> list:
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        tasks = [executor.submit(run_single_chat, url) for _ in range(concurrency)]
        return [t.result() for t in tasks]

# ===================== 主流程 =====================
if __name__ == "__main__":
    logger.info("========== vLLM 性能测评自动化脚本 ==========")

    if not test_connection(API_BASE_URL):
        logger.error("连接失败")
        exit(1)

    # 预热
    logger.info("\n【预热阶段】")
    for i in range(WARMUP_IMAGE_TIMES):
        logger.info(f"预热图片 {i+1}/{WARMUP_IMAGE_TIMES}")
        run_image_task(API_BASE_URL, WARMUP_IMAGE)
        time.sleep(0.5)

    for i in range(WARMUP_TEXT_TIMES):
        logger.info(f"预热文字 {i+1}/{WARMUP_TEXT_TIMES}")
        run_single_chat(API_BASE_URL)
        time.sleep(0.5)

    # 正式测试：图片
    logger.info("\n【正式测试：4张图片】")
    image_results = {os.path.basename(p): run_image_task(API_BASE_URL, p) for p in BENCHMARK_IMAGE_PATHS}
    time.sleep(1)

    # 正式测试：文字 3并发 × 3轮
    logger.info(f"\n【正式测试：{CONCURRENCY}并发 × {BENCHMARK_ROUNDS}轮】")
    text_results = []
    for i in range(BENCHMARK_ROUNDS):
        logger.info(f"\n--- 第 {i+1}/{BENCHMARK_ROUNDS} 批并发请求 ---")
        costs = run_concurrent_batch(API_BASE_URL, CONCURRENCY)
        text_results.extend([c for c in costs if c > 0])
        time.sleep(1)

    # 报告
    logger.info("\n==============================================")
    logger.info("                 测评结果报告                  ")
    logger.info("==============================================")

    logger.info("\n🖼️  图片测试：")
    for name, t in image_results.items():
        logger.info(f"{name:<12} {t:.2f}s")
    logger.info(f"\n平均图片耗时：{sum(image_results.values())/len(image_results):.2f}s")

    valid = [t for t in text_results if t > 0]
    logger.info(f"\n✍️ 文字并发压测（{CONCURRENCY}并发×{BENCHMARK_ROUNDS}轮）：")
    logger.info(f"总成功数：{len(valid)}")
    logger.info(f"平均耗时：{sum(valid)/len(valid):.2f}s")
    logger.info(f"最快：{min(valid):.2f}s")
    logger.info(f"最慢：{max(valid):.2f}s")

    logger.info("\n🎉 测试全部完成！")