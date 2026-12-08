#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Launch the vLLM-Omni server and the M5-TTS Gradio demo together.
#
# Usage:
#   ./run_gradio_demo.sh                                  # CustomVoice preset voices
#   MODEL=./M5-TTS-50M-VoiceClone ./run_gradio_demo.sh    # cloning checkpoint
#   SERVER_PORT=8091 GRADIO_PORT=7862 ./run_gradio_demo.sh
#
# Convert the bundle first:
#   python tools/convert_m5_tts_checkpoint.py \
#       --src ASLP-lab/M5-TTS-50M-CustomVoice --dst ./M5-TTS-50M-CustomVoice
set -euo pipefail

MODEL="${MODEL:-./M5-TTS-50M-CustomVoice}"
SERVED_NAME="${SERVED_NAME:-m5_tts}"
SERVER_PORT="${SERVER_PORT:-8091}"
GRADIO_PORT="${GRADIO_PORT:-7862}"
GRADIO_IP="${GRADIO_IP:-127.0.0.1}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Starting vLLM-Omni server for ${MODEL} (served as ${SERVED_NAME}) on :${SERVER_PORT}"
# `--omni` selects the vLLM-Omni engine, which auto-loads
# vllm_omni/deploy/m5_tts.yaml. `--served-model-name` keeps the demo's model id
# stable regardless of the checkpoint directory name.
vllm serve "${MODEL}" --omni --host 0.0.0.0 --port "${SERVER_PORT}" \
  --served-model-name "${SERVED_NAME}" &
SERVER_PID=$!

echo "Waiting for /health on :${SERVER_PORT} ..."
for _ in $(seq 1 120); do
  if curl -sf -o /dev/null "http://127.0.0.1:${SERVER_PORT}/health"; then
    break
  fi
  sleep 2
done

echo "Starting Gradio demo on ${GRADIO_IP}:${GRADIO_PORT}"
exec python "$(dirname "$0")/gradio_demo.py" \
  --api-base "http://127.0.0.1:${SERVER_PORT}" \
  --model "${SERVED_NAME}" \
  --host "${GRADIO_IP}" \
  --port "${GRADIO_PORT}"
