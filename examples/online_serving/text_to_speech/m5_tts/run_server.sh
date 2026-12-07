#!/usr/bin/env bash
# Serve M5-TTS behind the OpenAI-compatible /v1/audio/speech API.
#
# Convert the checkpoint first (adds model_type, flattens the tokenizer):
#   python tools/convert_m5_tts_checkpoint.py \
#       --src ASLP-lab/M5-TTS-50M-CustomVoice --dst ./M5-TTS-50M-CustomVoice
set -euo pipefail

MODEL="${M5_TTS_MODEL:-./M5-TTS-50M-CustomVoice}"
PORT="${PORT:-8091}"

# `--omni` selects the vLLM-Omni engine, which auto-loads
# vllm_omni/deploy/m5_tts.yaml (the pipeline's default_deploy_config_name).
# Plain `vllm serve` would fall back to vLLM defaults (gpu_memory_utilization
# 0.92) and fail to start on a shared GPU.
exec vllm serve "${MODEL}" --omni --host 0.0.0.0 --port "${PORT}"
