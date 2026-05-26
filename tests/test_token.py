import sys
from transformers import AutoTokenizer
from loguru import logger

# ===================== 加载你的 Tokenizer =====================
MODEL_DIR = "/data/openclaw/qwen/Qwen3.5-2B-BASE"

logger.info("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    trust_remote_code=True
)
logger.info("✅ Tokenizer 加载成功！")
logger.info("=" * 60)
logger.info("📝 交互 Token 转换器 | 输入文字 → 输出 Token ID + Word List")
logger.info("=" * 60)
logger.info("输入 exit 或 quit 退出")
logger.info("-" * 60)

# ===================== 交互循环 =====================
while True:
    user_input = input("\n请输入要转换的文字：")
    user_input = user_input.strip()
    
    # 退出条件
    if user_input.lower() in ["exit", "quit"]:
        logger.info("👋 退出程序")
        break
    
    if not user_input:
        logger.warning("⚠️  请输入有效文字")
        continue

    # ===================== 核心转换 =====================
    token_ids = tokenizer.encode(user_input, add_special_tokens=False)
    token_words = []
    for i in token_ids:
        token_words.append(tokenizer.decode([i]))

    # ===================== 打印结果 =====================
    print("\n" + "="*80)
    print(f"📌 输入文字：{user_input}")
    print("="*80)
    
    print(f"🔢 Token IDs：")
    print(token_ids)
    
    print(f"\n📄 Token Words：")
    print(token_words)
    
    print(f"\n📊 长度：{len(token_ids)}")
    print("-"*80)