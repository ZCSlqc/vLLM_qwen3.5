# vLLM Qwen3.5

基于 vLLM 的多模型部署、代理转发、LoRA 微调及评测平台。支持 Qwen3.6-27B 与 Qwen3.6-35B-A3B 双模型并发服务，提供 OpenAI 兼容与 Anthropic 兼容双协议 API。

## 架构概览

```
Client (OpenAI/Anthropic SDK)
        │
        ▼
┌─────────────────────┐
│   Proxy Service     │  FastAPI 代理，协议转换 + 日志记录
│   port: 50001/50011 │  ├─ /v1/chat/completions   (OpenAI)
│   proxy.py           │  ├─ /anthropic/v1/messages (Anthropic)
└─────────┬───────────┘  └─ SSE 流式 + Tool Call
          │ 转发
          ▼
┌─────────────────────┐
│   vLLM Backend      │  vLLM 推理引擎，GPU 并行
│   port: 50005/50010 │  ├─ Qwen3.6-27B   (GPU 0-3, port 50005)
│   start_vllm.sh     │  └─ Qwen3.6-35B-A3B (GPU 4-7, port 50010)
└─────────────────────┘
```

## 功能

| 模块 | 说明 |
|------|------|
| **Proxy 服务** | FastAPI 代理，同时支持 OpenAI 和 Anthropic Messages API 格式，自动转换两种协议，支持流式输出、Tool Call、多模态 |
| **vLLM 部署** | 8 GPU (4+4) 双模型并发，Tensor Parallel，最大上下文 262K |
| **LoRA 微调** | 基于 Qwen3.5-4B 的 LoRA 微调脚本 (r=16, alpha=32) |
| **全量微调** | 基于 Qwen3.5-2B-BASE 的全参数 SFT 训练脚本 |
| **模型合并** | LoRA 权重合并回基座模型 |
| **模型/数据集下载** | 支持 ModelScope、HF-Mirror、HF 官方三渠道 |
| **测试工具** | 连通性、对话、Tool Call、多模态、交互式聊天测试 |
| **性能评测** | 文字/图片并发压测，预热 + 多轮统计 |
| **飞书图片工具** | 从飞书群聊拉取历史图片并下载 |

## 环境要求

- Python >= 3.13
- NVIDIA GPU (8x RTX 4090 24GB 为推荐配置)
- CUDA Toolkit

## 安装

```bash
pip install -r requirements.txt
```

### 依赖

| 包 | 版本 | 用途 |
|----|------|------|
| vllm | 0.19.0 | 大模型推理引擎 |
| datasets | 4.8.4 | HuggingFace 数据集处理 |
| modelscope | 1.36.1 | ModelScope SDK |
| tenacity | 9.1.4 | 重试装饰器 |
| addict | 2.4.0 | 字典式属性访问 |
| peft | 0.19.1 | LoRA 等参数高效微调 |

## 快速开始

### 1. 配置环境变量

编辑 `.env` 文件（可参考 `.env.example`）：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| HOST | 服务监听地址 | 0.0.0.0 |
| API_KEY | API 鉴权密钥 | sk-123456789abcdef |
| PORT | vLLM 后端端口 | 50005 |
| PROXY_PORT | Proxy 代理端口 | 50006 |
| MODEL_NAME | 模型名称 | qwen3.6-27b |
| HF_TOKEN | HuggingFace 访问令牌 | - |

### 2. 启动服务

```bash
# 启动 vLLM 后端 (Qwen3.6-27B + Qwen3.6-35B-A3B 双模型)
bash start_vllm.sh

# 启动 Proxy 代理 (双模型转发)
bash start.sh
```

### 3. 停止服务

```bash
# 停止 Proxy
bash stop.sh

# 停止 vLLM 后端
bash stop_vllm.sh
```

### 4. 验证服务

```bash
python tests/test_interact.py
```

支持以下测试：
- **连通性检测** — 检查 `/v1/models` 端点
- **基础对话** — 发送文本消息获取回复
- **Tool Call** — 测试工具调用能力
- **多模态** — 上传图片进行视觉理解
- **Anthropic 协议** — 测试 Anthropic Messages API 兼容
- **交互式聊天** — 命令行对话模式

### 5. 性能评测

```bash
python tests/test_benchmark.py
```

含预热阶段 + 4 张图片测试 + 3并发 x 3轮文字压测。

## API 端点

### OpenAI 兼容 (`http://host:50001/v1`)

```bash
curl http://localhost:50001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-123456789abcdef" \
  -d '{
    "model": "qwen3.6-27b",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": false
  }'
```

### Anthropic 兼容 (`http://host:50001/anthropic/v1`)

```bash
curl http://localhost:50001/anthropic/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-123456789abcdef" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen3.6-27b",
    "max_tokens": 300,
    "messages": [{"role": "user", "content": "你好"}]
  }'
```

## 微调

### LoRA 微调

```bash
# 基于 Qwen3.5-4B 进行 LoRA 微调
python training/train_lora.py

# 合并 LoRA 权重到基座模型
python training/train_lora_merge.py
```

**LoRA 配置**：r=16, alpha=32, dropout=0.05，target_modules 覆盖 q/k/v/o_proj 和 gate/up/down_proj。

### 全量 SFT 微调

```bash
# 基于 Qwen3.5-2B-BASE 全参数微调
python training/train.py
```

详细训练说明见 [training/train_README.md](training/train_README.md)。

## 模型/数据集下载

```bash
python download.py
```

支持三种下载渠道：`modelscope`（国内高速）、`hf_mirror`（HF 国内镜像）、`hf_official`（HF 官方）。可下载模型与数据集见 `download.py` 中的注释配置。

## 目录结构

```
.
├── proxy.py                    # FastAPI 代理（OpenAI + Anthropic 兼容）
├── download.py                 # 模型/数据集下载工具
├── start.sh                    # 启动 Proxy 服务
├── stop.sh                     # 停止 Proxy 服务
├── start_vllm.sh               # 启动 vLLM 后端
├── stop_vllm.sh                # 停止 vLLM 后端
├── requirements.txt            # Python 依赖
├── pyproject.toml              # uv 项目配置
├── .python-version             # Python 版本锁定
├── .env                        # 环境变量配置
├── .env.example                # 环境变量模板
├── PARAMTER.md                 # vLLM 启动参数参考
├── tests/                      # 测试脚本
│   ├── test_interact.py        # 交互式测试 & API 验证
│   ├── test_benchmark.py       # 性能评测脚本
│   └── test_token.py           # Token 转换器
├── training/                   # 训练脚本
│   ├── train.py                # 全量 SFT 微调 (Qwen3.5-2B-BASE)
│   ├── train_lora.py           # LoRA 微调 (Qwen3.5-4B)
│   ├── train_lora_merge.py     # LoRA 权重合并
│   ├── train_lora.log          # LoRA 训练日志
│   └── train_README.md         # 训练项目详细文档
├── model/                      # 微调输出 & LoRA 模型
│   └── lora_model_final/
├── utils/
│   └── feishu_img_tool.py      # 飞书图片下载工具
├── assets/
│   ├── pic/                    # 测试图片
│   ├── json/                   # 代理请求/响应日志样本
│   └── .tiktoken/              # token 编码文件
└── uv.lock                     # uv 依赖锁文件
```

## 技术栈

- **推理**: vLLM (PagedAttention, tensor parallelism, prefix caching)
- **代理**: FastAPI + httpx AsyncClient (连接池, SSE 流式)
- **训练**: PyTorch + Transformers + PEFT (LoRA)
- **协议**: OpenAI Chat Completions + Anthropic Messages API
- **日志**: loguru (按日轮转, JSON 备份)
- **部署**: 8-GPU (4+4) 双模型并发, PID 管理
