#!/bin/bash
# Start or stop the vLLM server on 127.0.0.1:${PORT:-8100}.   ./serve.sh train | eval | stop
#   train: 40% of GPU memory ($TRAIN_UTIL overrides), leaving the rest to train.py on the same GPU;  eval: 90%.
#   $MAXLEN: context length (default 8192; prompt + output must fit). $MAXSEQS: concurrent sequences (default 192).
#   Model: $VLM_MODEL (default Qwen/Qwen3-VL-2B-Instruct). Runtime LoRA loading is on, for the adapters train.py writes.
cd "$(dirname "$0")"; mkdir -p logs
PORT=${PORT:-8100}; MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-2B-Instruct}
# logs/gencfg (optional, added 2026-12-05 for the verl runs): passed as --generation-config. "vllm" stops vLLM from
# filling unset sampling parameters from the model's generation_config.json (Qwen3-VL-2B: top-p 0.8, top-k 20), so a
# request with only temperature=1.0 samples at plain temperature 1.0. Without the file vLLM's default ("auto") applies,
# as in every earlier run.
GC=$(cat logs/gencfg 2>/dev/null)
stop() { P=$(cat logs/serve.pid 2>/dev/null); [ -n "$P" ] && kill "$P" 2>/dev/null
         for i in $(seq 1 60); do [ -n "$P" ] && kill -0 "$P" 2>/dev/null || break; sleep 2; done; rm -f logs/serve.pid; }
stop; [ "$1" = stop ] && exit 0
case "$1" in train) UTIL=${TRAIN_UTIL:-0.40} ;; eval) UTIL=0.90 ;; *) echo "usage: $0 train|eval|stop"; exit 2 ;; esac
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
setsid vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --kv-cache-dtype fp8 --max-model-len ${MAXLEN:-8192} \
  --gpu-memory-utilization $UTIL --max-num-seqs ${MAXSEQS:-192} --max-num-batched-tokens 16384 --limit-mm-per-prompt '{"image": 8, "video": 0}' \
  ${GC:+--generation-config $GC} --trust-remote-code --enable-prefix-caching --seed 1234 --disable-uvicorn-access-log --enable-lora --max-lora-rank 16 --max-loras 2 \
  > "logs/serve_$1.log" 2>&1 < /dev/null &
echo $! > logs/serve.pid
until curl -sf "localhost:$PORT/v1/models" >/dev/null || ! kill -0 "$(cat logs/serve.pid)" 2>/dev/null; do sleep 5; done
curl -sf "localhost:$PORT/v1/models" >/dev/null && echo "server up ($1, $MODEL)" || { echo "server failed to start:"; tail -20 "logs/serve_$1.log"; exit 1; }
