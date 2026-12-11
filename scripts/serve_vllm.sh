#!/usr/bin/env bash
# Serve the merged fine-tuned model with vLLM's OpenAI-compatible API (Linux + NVIDIA GPU).
#
# vLLM pins its own torch version, so it lives in a separate virtual environment
# (.venv-vllm) and never touches the training environment.
#
# Usage, from the project root:
#   bash scripts/serve_vllm.sh                       # serves outputs/merged/lora
#   MODEL_DIR=outputs/merged/qlora bash scripts/serve_vllm.sh
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-outputs/merged/lora}"
SERVED_NAME="${SERVED_NAME:-esai-support}"
PORT="${PORT:-8000}"
API_KEY="${ESAI_API_KEY:-esai-local-key}"
GPU_MEMORY="${GPU_MEMORY:-0.85}"     # share of the GPU vLLM may use (weights + KV cache)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1024}" # prompts are < 300 tokens and answers <= 256 tokens
VENV="${VENV:-.venv-vllm}"

if [ ! -x "$VENV/bin/vllm" ]; then
  echo "Creating $VENV and installing vLLM (first run only, a few minutes)..."
  # PYTHON can point to a specific interpreter (the notebook passes sys.executable):
  # from a Jupyter kernel, `python` is not always on the PATH.
  PY="${PYTHON:-$(command -v python3 || command -v python)}"
  "$PY" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q vllm
fi

exec "$VENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY"
