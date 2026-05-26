#!/bin/bash

# PID 路径与启动脚本保持一致
PID_DIR="/data/log"
PID_27B="$PID_DIR/proxy_qwen3.6-27b.pid"
PID_35B="$PID_DIR/proxy_qwen3.6-35b-a3b.pid"

echo "====================================="
echo "          停止 Proxy 服务"
echo "====================================="

# 停止 27b
if [ -f "$PID_27B" ]; then
    PID=$(cat "$PID_27B")
    echo "🔪 停止 27b 进程 PID: $PID"
    kill -9 "$PID" 2>/dev/null
    rm -f "$PID_27B"
else
    echo "ℹ️ 27b 未运行"
fi

# 停止 35b
if [ -f "$PID_35B" ]; then
    PID=$(cat "$PID_35B")
    echo "🔪 停止 35b-a3b 进程 PID: $PID"
    kill -9 "$PID" 2>/dev/null
    rm -f "$PID_35B"
else
    echo "ℹ️ 35b-a3b 未运行"
fi

echo -e "\n✅ 所有 Proxy 服务已停止完成！"