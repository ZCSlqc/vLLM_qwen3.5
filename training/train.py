import os
import sys
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from loguru import logger

# ===================== 环境变量 =====================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
torch.backends.cudnn.benchmark = True
torch.cuda.empty_cache()

# ===================== loguru 日志 =====================
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{message}</level>",
    level="INFO"
)

# ===================== 路径配置 =====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = "/data/openclaw/qwen/Qwen3.5-2B-BASE"
DATA_PATH = "/data/openclaw/dataset/mlabonne/FineTome-100k"
TRAIN_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "train_2bSFT")

# ===================== 加载模型 & Tokenizer =====================
logger.info("Loading model & tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    trust_remote_code=True
)

model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True
)
model.train()  # 切换训练模式 ✅

# 官方标准设置 👍 绝对正确
tokenizer.pad_token = tokenizer.eos_token
model.config.use_cache = False

# ===================== 固定 Token ID（从你的json里来）=====================
IM_START_ID = 248045   # <|im_start|>
IM_END_ID   = 248046   # <|im_end|>
ROLE_ASSISTANT = 74455 # assistant

SYSTEM_PROMPT = "You are a helpful, accurate, and friendly AI assistant."

# ===================== 加载数据集 =====================
logger.info("Loading dataset...")
dataset = Dataset.from_file(f"{DATA_PATH}/fine_tome-100k-train.arrow")

# ===================== Qwen 官方对话格式 =====================
def format_qwen_chat(example):
    conv = example["conversations"]
    user_msg = conv[0]["value"].strip()
    assistant_msg = conv[1]["value"].strip()

    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_msg}<|im_end|>"
    )
    return {"text": text}

dataset = dataset.map(format_qwen_chat, keep_in_memory=True)

# ===================== 统计长度 =====================
logger.info("Calculating max sequence length...")

def batch_get_length(batch):
    return {"length": [len(ids) for ids in tokenizer(
        batch["text"], add_special_tokens=False
    )["input_ids"]]}

dataset_with_len = dataset.map(
    batch_get_length,
    batched=True,
    batch_size=512,
    num_proc=8,
    keep_in_memory=True
)

max_seq_len = int(np.percentile(dataset_with_len["length"], 99)) + 8
logger.info(f"✅ max_seq_len = {max_seq_len}")

dataset = dataset_with_len.filter(
    lambda x: x["length"] <= max_seq_len,
    num_proc=8
)
logger.info(f"✅ Filtered dataset size: {len(dataset)}")

# ===================== 核心：Tokenize + Mask（最终稳定版）=====================
def tokenize_and_mask(examples):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_len,
        padding="max_length",
    )

    input_ids = tokenized["input_ids"]
    labels = []

    for ids in input_ids:
        label = [-100] * len(ids)
        try:
            for i in range(len(ids)):
                # 找到 <|im_start|> + assistant
                if ids[i] == IM_START_ID and i+1 < len(ids) and ids[i+1] == ROLE_ASSISTANT:
                    start = i + 2
                    end = ids.index(IM_END_ID, start)
                    label[start:end] = ids[start:end]
                    break
        except:
            pass
        labels.append(label)

    tokenized["labels"] = labels
    return tokenized

tokenized_data = dataset.map(
    tokenize_and_mask,
    batched=True,
    batch_size=512,
    num_proc=8
)

# ===================== 训练前预览 =====================
import random
random.seed(42)

logger.info("=" * 100)
logger.info("🔍 随机 3 条预览 | 学习区域【开始】和【结束】位置各打印前后3token（共7个）| 还原文字")
logger.info("=" * 100)

sample_indices = random.sample(range(len(tokenized_data)), min(3, len(tokenized_data)))

for idx, sample_idx in enumerate(sample_indices, 1):
    data = tokenized_data[sample_idx]
    input_ids = data["input_ids"]
    labels = data["labels"]
    
    ignore_cnt = labels.count(-100)
    total_len = len(labels)
    trainable_cnt = total_len - ignore_cnt

    logger.info(f"📌 样本 {idx} | 总长度:{total_len} | 忽略:{ignore_cnt} | 训练:{trainable_cnt}")

    # === 1. 找到学习开始位置（第一个不是 -100 的地方）===
    start_pos = None
    for i in range(len(labels)):
        if labels[i] != -100:
            start_pos = i
            break

    # === 2. 找到学习结束位置（最后一个不是 -100 的地方）===
    end_pos = None
    for i in reversed(range(len(labels))):
        if labels[i] != -100:
            end_pos = i
            break

    # --------------------
    # 打印 开始位置 前后3个token
    # --------------------
    if start_pos is not None:
        s_start = max(0, start_pos - 3)
        s_end = min(len(input_ids), start_pos + 4)
        start_window_ids = input_ids[s_start:s_end]
        start_window_words = tokenizer.convert_ids_to_tokens(start_window_ids)
        
        logger.info(f"📍 【学习开始】位置附近 7 token ID: {start_window_ids}")
        logger.info(f"📍 【学习开始】位置附近 7 token 文字: {start_window_words}")
    else:
        logger.info("📍 无有效学习区域")

    # --------------------
    # 打印 结束位置 前后3个token
    # --------------------
    if end_pos is not None:
        e_start = max(0, end_pos - 3)
        e_end = min(len(input_ids), end_pos + 4)
        end_window_ids = input_ids[e_start:e_end]
        end_window_words = tokenizer.convert_ids_to_tokens(end_window_ids)
        
        logger.info(f"📍 【学习结束】位置附近 7 token ID: {end_window_ids}")
        logger.info(f"📍 【学习结束】位置附近 7 token 文字: {end_window_words}")

    logger.info("-" * 100)

logger.info("=" * 100)

# ===================== 训练参数（2B 防重复专用）=====================
logger.info("Start training...")

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=TRAIN_OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=3e-6,       # 2B 安全学习率
        num_train_epochs=1,       # 只训1轮，不过拟合
        max_grad_norm=0.3,        # 防止训飞
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        logging_steps=50,
        save_steps=500,
        save_total_limit=3,
        report_to="none",
        optim="adamw_torch",
        weight_decay=0.01,
        disable_tqdm=True
    ),
    train_dataset=tokenized_data,
)

# ===================== 启动训练 =====================
trainer.train()

# 保存 SFT
model_save_dir = os.path.join(PROJECT_ROOT, "model", "train_2bSFT_final")
os.makedirs(os.path.dirname(model_save_dir), exist_ok=True)
model.save_pretrained(model_save_dir)
tokenizer.save_pretrained(model_save_dir)

logger.info("🎉 Training finished successfully!") 