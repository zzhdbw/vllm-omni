# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS config registration with Transformers AutoConfig."""

from transformers import AutoConfig

from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig

AutoConfig.register("m5_tts", M5TTSConfig)


class M5TTSBatchedConfig(M5TTSConfig):
    """Same weights and fields, distinct pipeline key for the two-stage topology.

    The talker samples codec ids, so the engine's vocabulary is the audio
    vocabulary; without it vLLM divides by ``vocab_size`` and fails.
    """

    model_type = "m5_tts_batched"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vocab_size = int(getattr(self, "audio_vocab_size", 0) or 0)


class M5TTSBatchConfig(M5TTSBatchedConfig):
    """Single-stage topology with a batchable frame loop."""

    model_type = "m5_tts_batch"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)


AutoConfig.register("m5_tts_batched", M5TTSBatchedConfig)
AutoConfig.register("m5_tts_batch", M5TTSBatchConfig)

__all__ = ["M5TTSConfig", "M5TTSBatchedConfig", "M5TTSBatchConfig"]
