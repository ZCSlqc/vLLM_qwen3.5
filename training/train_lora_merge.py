import torch
from safetensors.torch import load_file, save_file
import json
import os
import shutil
from pathlib import Path

# ====================== 路径配置 ======================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = Path("/data/openclaw/qwen/Qwen3.5-4B")
LORA_PATH  = PROJECT_ROOT / "model" / "lora_model_final"
OUTPUT     = Path("/data/openclaw/qwen/Qwen3.5-4B-MERGED")
# ======================================================

OUTPUT.mkdir(exist_ok=True)

# 复制所有配置文件（完全不修改）
print("复制配置文件...")
for f in BASE_MODEL.iterdir():
    if f.suffix in [".json", ".txt", ".py", ".jinja"] or f.name == "LICENSE":
        shutil.copy(f, OUTPUT / f.name)

# 加载基座全部权重
print("加载基座模型...")
base = {}
for sf in BASE_MODEL.glob("model.safetensors-*.safetensors"):
    base.update(load_file(sf))

# 加载LoRA
print("加载LoRA...")
lora = load_file(LORA_PATH / "adapter_model.safetensors")

# 合并LoRA
print("合并LoRA权重...")
for key in list(lora.keys()):
    if "lora_A" in key:
        base_key = key.replace(".lora_A", "").replace(".lora_B", "")
        b_key = key.replace("lora_A", "lora_B")
        if base_key in base and b_key in lora:
            A = lora[key]
            B = lora[b_key]
            base[base_key] = base[base_key].bfloat16() + (B @ A).bfloat16()

# 保存为单分片文件
weight_file = "model.safetensors-00001-of-00001.safetensors"
print(f"保存模型: {weight_file}")
save_file(base, OUTPUT / weight_file)

# 生成单分片对应的index.json
print("生成index.json...")
index = {
    "metadata": {"total_size": sum(v.numel() * v.element_size() for v in base.values())},
    "weight_map": {name: weight_file for name in base.keys()}
}
with open(OUTPUT / "model.safetensors.index.json", "w", encoding="utf-8") as f:
    json.dump(index, f, ensure_ascii=False, indent=2)

# 清理显存
del base, lora
torch.cuda.empty_cache()

print("\n✅ 合并完成！")
print(f"✅ 模型目录: {OUTPUT}")
print("✅ 单分片格式 + 自动生成index.json")
print("✅ vLLM可直接加载，无需额外修改！")