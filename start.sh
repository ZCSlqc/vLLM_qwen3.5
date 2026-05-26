#!/bin/bash

# 定义 PID 文件路径 (已更改为 PID_27B 和 PID_35B)
PID_DIR="/data/log"
PID_27B="$PID_DIR/proxy_qwen3.6-27b.pid"
PID_35B="$PID_DIR/proxy_qwen3.6-35b-a3b.pid"

# 创建目录
mkdir -p "$PID_DIR"

# ==================== 精准杀死旧进程（只杀自己的PID，不全局杀） ====================
echo "🔪 正在停止旧服务进程..."

# 杀 27b
if [ -f "$PID_27B" ]; then
    kill -9 $(cat "$PID_27B") 2>/dev/null
    rm -f "$PID_27B"
fi

# 杀 35b
if [ -f "$PID_35B" ]; then
    kill -9 $(cat "$PID_35B") 2>/dev/null
    rm -f "$PID_35B"
fi

sleep 1

# 进入目录
cd /data/openclaw/vLLM_qwen3.5

# ==================== 启动 27b（无日志） ====================
nohup uv run python proxy.py > /dev/null 2>&1 &
PID_27B_NEW=$!
echo "$PID_27B_NEW" > "$PID_27B"
echo "✅ 27b 启动成功 PID: $PID_27B_NEW"

# ==================== 启动 35b（无日志） ====================
nohup uv run python proxy.py \
--port 50010 \
--proxy_port 50011 \
--model_name qwen3.6-35b-a3b \
> /dev/null 2>&1 &
PID_35B_NEW=$!
echo "$PID_35B_NEW" > "$PID_35B"
echo "✅ 35b-a3b 启动成功 PID: $PID_35B_NEW"

echo -e "\n📌 服务启动完成 | 日志全部关闭 | PID 已保存到 $PID_DIR"