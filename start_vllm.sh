#!/bin/bash

# PID 存放目录
PID_DIR="/data/log"
mkdir -p $PID_DIR

# 定义 PID 文件路径
PID_27B="$PID_DIR/vllm_qwen3.6-27b.pid"
PID_35B="$PID_DIR/vllm_qwen3.6-35b-a3b.pid"

echo "================================"
echo "  启动 vLLM Qwen3.6 服务"
echo "================================"

# 先停止旧进程（只杀自己的PID）
if [ -f $PID_27B ]; then
    kill -9 $(cat $PID_27B) 2>/dev/null
    rm -f $PID_27B
fi
if [ -f $PID_35B ]; then
    kill -9 $(cat $PID_35B) 2>/dev/null
    rm -f $PID_35B
fi
sleep 1

# ==================== 启动 27B (GPU 0,1,2,3) ====================
cd /data/openclaw/vLLM_qwen3.5 && \
export CUDA_VISIBLE_DEVICES=0,1,2,3 && \
nohup uv run python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/Qwen3.6-27B \
--host 0.0.0.0 \
--port 50005 \
--api-key sk-123456789abcdef \
--served-model-name qwen3.6-27b \
--tensor-parallel-size 4 \
--gpu-memory-utilization 0.90 \
--max-num-seqs 128 \
--max-model-len 262144 \
--dtype bfloat16 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser qwen3 \
--trust-remote-code \
--enable-prefix-caching \
--default-chat-template-kwargs '{"enable_thinking": false}' \
--enable-force-include-usage \
> /data/log/vLLM_qwen3.6_27b.log 2>&1 &

PID1=$!
echo $PID1 > $PID_27B
echo "✅ 27B 启动成功 PID：$PID1"

# ==================== 启动 35B (GPU 4,5,6,7) ====================
export CUDA_VISIBLE_DEVICES=4,5,6,7 && \
nohup uv run python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/Qwen3.6-35B-A3B \
--host 0.0.0.0 \
--port 50010 \
--api-key sk-123456789abcdef \
--served-model-name qwen3.6-35b-a3b \
--tensor-parallel-size 4 \
--gpu-memory-utilization 0.90 \
--max-num-seqs 128 \
--max-model-len 262144 \
--dtype bfloat16 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser qwen3 \
--trust-remote-code \
--enable-prefix-caching \
--default-chat-template-kwargs '{"enable_thinking": false}' \
--enable-force-include-usage \
> /data/log/vLLM_qwen3.6_35b_a3b.log 2>&1 &

PID2=$!
echo $PID2 > $PID_35B
echo "✅ 35B 启动成功 PID：$PID2"

echo -e "\n📌 所有服务启动完成！"
echo "PID 文件："
echo "  - $PID_27B"
echo "  - $PID_35B"