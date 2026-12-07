# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS config registration with Transformers AutoConfig."""

from transformers import AutoConfig

from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig

AutoConfig.register("m5_tts", M5TTSConfig)

__all__ = ["M5TTSConfig"]
