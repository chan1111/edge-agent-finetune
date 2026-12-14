#!/usr/bin/env bash
# Serve a quantized GGUF model locally with llama.cpp's llama-server.
# Usage: ./scripts/serve.sh models/model-q4.gguf [port]
set -euo pipefail

MODEL="${1:?usage: ./scripts/serve.sh <model.gguf> [port]}"
PORT="${2:-8080}"

if [ ! -f "$MODEL" ]; then
  echo "model file not found: $MODEL" >&2
  exit 1
fi
if ! command -v llama-server >/dev/null 2>&1; then
  echo "llama-server not found. Install llama.cpp first: https://github.com/ggml-org/llama.cpp" >&2
  exit 1
fi

exec llama-server -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c 4096
