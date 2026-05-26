#!/bin/bash

PID_DIR="/data/log"
PID_27B="$PID_DIR/vllm_qwen3.6-27b.pid"
PID_35B="$PID_DIR/vllm_qwen3.6-35b-a3b.pid"

echo "================================"
echo "  停止 vLLM Qwen3.6 服务"
echo "================================"

# 停止 27B
if [ -f $PID_27B ]; then
    PID=$(cat $PID_27B)
    echo "🔪 停止 27B 进程 PID：$PID"
    kill -9 $PID 2>/dev/null
    rm -f $PID_27B
else
    echo "ℹ️ 27B 未运行"
fi

# 停止 35B
if [ -f $PID_35B ]; then
    PID=$(cat $PID_35B)
    echo "🔪 停止 35B 进程 PID：$PID"
    kill -9 $PID 2>/dev/null
    rm -f $PID_35B
else
    echo "ℹ️ 35B 未运行"
fi

echo -e "\n✅ 所有服务已停止！"