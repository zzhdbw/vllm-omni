# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS config registration with Transformers AutoConfig."""

from transformers import AutoConfig

from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig

AutoConfig.register("m5_tts", M5TTSConfig)


class M5TTSBatchedConfig(M5TTSConfig):
    """Same weights and fields, distinct pipeline key for the two-stage topology."""

    model_type = "m5_tts_batched"


AutoConfig.register("m5_tts_batched", M5TTSBatchedConfig)

__all__ = ["M5TTSConfig", "M5TTSBatchedConfig"]
