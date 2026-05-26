# 启动命令

## qwen/Qwen2.5-14b-Instruct-GPTQ-Int4 16.8GB(0.7)是vLLM预启动极限

python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/Qwen2.5-14b-Instruct-GPTQ-Int4 \
--quantization gptq_marlin \
--host 0.0.0.0 \
--port 50000 \
--api-key sk-123456789abcdef \
--served-model-name qwen2.5-14b \
--gpu-memory-utilization 0.85 \
--max-num-seqs 64 \
--enable-auto-tool-choice \
--tool-call-parser hermes

## qwen/Qwen3.5-4B-MERGED

python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/Qwen3.5-4B-MERGED \
--host 0.0.0.0 \
--port 50000 \
--api-key sk-123456789abcdef \
--served-model-name qwen3.5-4b \
--gpu-memory-utilization 0.9 \
--max-model-len 16384 \
--max-num-seqs 4 \
--trust-remote-code \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder

## qwen/Qwen3.5-9B

python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/Qwen3.5-9B \
--enforce-eager \
--quantization fp8 \
--kv-cache-dtype fp8 \
--host 0.0.0.0 \
--port 50000 \
--api-key sk-123456789abcdef \
--served-model-name qwen3.5-9b \
--gpu-memory-utilization 0.95 \
--max-num-seqs 8 \
--max-model-len 131072 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser qwen3 \
--default-chat-template-kwargs '{"enable_thinking": false}' \
--enable-prefix-caching \
--enable-force-include-usage

## qwen/tclf90/Qwen3.5-9B-AWQ

nohup python -m vllm.entrypoints.openai.api_server \
--model /data/openclaw/qwen/tclf90/Qwen3.5-9B-AWQ \
--quantization awq_marlin \
--kv-cache-dtype fp8 \
--host 0.0.0.0 \
--port 50000 \
--api-key sk-123456789abcdef \
--served-model-name qwen3.5-9b \
--gpu-memory-utilization 0.95 \
--max-num-seqs 8 \
--max-model-len 131072 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser qwen3 \
--default-chat-template-kwargs '{"enable_thinking": false}' \
--enable-prefix-caching \
--enable-force-include-usage \
> /data/openclaw/vLLM_qwen3.5.log 2>&1 &