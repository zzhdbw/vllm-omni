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
# The talker emits one [16] frame per step; the codec stage wants them stacked.
register_key_accumulation_strategy("codes.audio", TensorAccumulationStrategy.CONCAT_DIM0)
# The talker re-emits a finish flag every step; it is a snapshot, not content.
register_key_accumulation_strategy("finished", TensorAccumulationStrategy.REPLACE)

_PROC = "vllm_omni.model_executor.stage_input_processors.m5_tts"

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

M5_TTS_BATCHED_PIPELINE = PipelineConfig(
    model_type="m5_tts_batched",
    default_deploy_config_name="m5_tts_batched.yaml",
    model_arch="M5TTSTalkerForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="m5_tts_talker",
            supports_native_mrv2_data_plane=True,
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            extras={"skip_tokenizer_init": True},
            custom_process_next_stage_input_func=f"{_PROC}.talker2code2wav_full_payload",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [0],
            },
            # The talker keeps per-frame state outside the token stream, so a
            # preemption that drops tokens cannot resume it.
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="m5_tts_code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="M5TTSCode2Wav",
            extras={"skip_tokenizer_init": True},
            sync_process_input_func=f"{_PROC}.talker2code2wav_token_only",
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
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

__all__ = ["M5_TTS_PIPELINE", "M5_TTS_BATCHED_PIPELINE", "M5_TTS_BATCH_PIPELINE"]
