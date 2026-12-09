# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS pipeline topology (frozen).

Single-stage AR TTS: text -> speech waveform in one pass. The 50M-parameter
backbone/depth-decoder pair and the 170M Qwen3-TTS 12 Hz codec both run inside
``M5TTSForGeneration.forward()``, which drives the generator pattern
(``_create_stream_gen()`` stored per-request; one audio chunk yielded per
forward) so the AR scheduler streams audio progressively.

``compute_logits()`` forces EOS once the last audio chunk has been yielded, so
``stop_token_ids`` is only a hard backstop.

A two-stage split (talker -> code2wav) was considered and rejected for this
model: the depth decoder must finish all 16 codebooks before a single frame is
audible, so the codec cannot start earlier than the frame loop anyway, and the
LM is two orders of magnitude cheaper than the codec it feeds.
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.outputs.output_modality import (
    TensorAccumulationStrategy,
    register_key_accumulation_strategy,
)

register_key_accumulation_strategy("audio_truncated", TensorAccumulationStrategy.REPLACE)

M5_TTS_PIPELINE = PipelineConfig(
    model_type="m5_tts",
    default_deploy_config_name="m5_tts.yaml",
    model_arch="M5TTSForGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="m5_tts",
            supports_native_mrv2_data_plane=True,
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            owns_tokenizer=True,
            engine_output_type="audio",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2],
            },
        ),
    ),
)

__all__ = ["M5_TTS_PIPELINE"]
