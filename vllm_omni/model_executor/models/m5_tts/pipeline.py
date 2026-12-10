# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS pipeline topologies.

Both are single-stage AR TTS: text -> speech waveform in one pass. The 50M
backbone/depth-decoder pair and the 170M Qwen3-TTS 12 Hz codec run inside the
model's own frame loop, which is what keeps a frame near 10 ms: an engine step per
frame would cost more than the model work it schedules.

- ``m5_tts`` keeps one Python generator per request and streams a chunk every
  ``codec_chunk_frames`` frames.
- ``m5_tts_batch`` drives the same loop from per-request state so every request
  that advances in the same ``forward`` shares one depth decode. It uses a
  scheduler that waits a few milliseconds for peers, and a lone request takes the
  generator path unchanged.

``compute_logits()`` forces EOS once the last audio chunk has been yielded, so
``stop_token_ids`` is only a hard backstop.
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

M5_TTS_BATCH_PIPELINE = PipelineConfig(
    model_type="m5_tts_batch",
    default_deploy_config_name="m5_tts_batch.yaml",
    model_arch="M5TTSBatchedForGeneration",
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
            scheduler_cls="vllm_omni.model_executor.models.m5_tts.scheduler.M5ARCoalescingScheduler",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2],
            },
        ),
    ),
)

__all__ = ["M5_TTS_PIPELINE", "M5_TTS_BATCH_PIPELINE"]
