# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-stage M5-TTS wiring: pipeline, deploy config, registry and payload.

Steps 1-3 built the pieces (talker, codec stage, batched decode). This checks they
are reachable: the pipeline is registered under its own model type, both stages
resolve to real classes, the deploy config covers both stages, and the stage-0 to
stage-1 payload carries the frames through with the codec's 16-codebook shape.
"""

from __future__ import annotations

import pytest
import torch

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.model_executor.stage_input_processors.m5_tts import (
    talker2code2wav_full_payload,
    talker2code2wav_token_only,
)


def test_batched_pipeline_is_registered_alongside_the_single_stage_one() -> None:
    single = OMNI_PIPELINES["m5_tts"]
    batched = OMNI_PIPELINES["m5_tts_batched"]

    assert len(single.stages) == 1
    assert len(batched.stages) == 2
    assert batched.stages[0].execution_type.value == "llm_ar"
    assert batched.stages[1].input_sources == (0,)
    assert batched.stages[1].final_output is True
    assert batched.stages[1].final_output_type == "audio"
    assert [stage.stage_id for stage in batched.stages] == [0, 1]


def test_batched_pipeline_stage_archs_resolve() -> None:
    from vllm_omni.model_executor.models.registry import _OMNI_MODELS

    for arch, (module, filename, cls_name) in {
        "M5TTSTalkerForConditionalGeneration": ("m5_tts", "m5_tts_talker", "M5TTSTalkerForConditionalGeneration"),
        "M5TTSCode2Wav": ("m5_tts", "m5_tts_code2wav", "M5TTSCode2Wav"),
    }.items():
        assert _OMNI_MODELS[arch] == (module, filename, cls_name), f"{arch} is not registered"
        module_obj = __import__(f"vllm_omni.model_executor.models.{module}.{filename}", fromlist=[cls_name])
        assert hasattr(module_obj, cls_name), f"{arch} does not resolve to a class"


def test_deploy_config_has_one_entry_per_stage() -> None:
    import yaml

    from vllm_omni.model_executor.models.m5_tts.pipeline import M5_TTS_BATCHED_PIPELINE

    path = f"vllm_omni/deploy/{M5_TTS_BATCHED_PIPELINE.default_deploy_config_name}"
    config = yaml.safe_load(open(path))
    assert [stage["stage_id"] for stage in config["stages"]] == [0, 1]
    # The full-payload path is the one implemented; async chunking needs its own
    # stage-0 producer and is not wired yet.
    assert config["async_chunk"] is False


class _FinishedRequest:
    def __init__(self, request_id: str, finished: bool) -> None:
        self.request_id = request_id
        self.finished = finished


def test_full_payload_carries_every_frame() -> None:
    codes = torch.arange(4 * 16, dtype=torch.long).reshape(4, 16)
    payload = talker2code2wav_full_payload(None, {"codes.audio": codes}, _FinishedRequest("r", True))

    assert payload["finished"] is True
    assert payload["codes_audio"].shape == (4, 16)
    assert torch.equal(payload["codes_audio"], codes)


def test_full_payload_rejects_wrong_codebook_count() -> None:
    codes = torch.zeros(3, 8, dtype=torch.long)
    with pytest.raises(ValueError, match="expected 16"):
        talker2code2wav_full_payload(None, {"codes.audio": codes}, _FinishedRequest("r", False))


def test_full_payload_tolerates_an_empty_step() -> None:
    payload = talker2code2wav_full_payload(None, {}, _FinishedRequest("r", False))
    assert payload["codes_audio"].shape == (0, 16)


def test_token_only_schedules_only_finished_outputs() -> None:
    """The placeholder token is what makes the engine schedule stage 1 at all."""
    finished = _FinishedRequest("r1", True)
    running = _FinishedRequest("r2", False)

    outputs = talker2code2wav_token_only([finished, running])

    assert len(outputs) == 1, "only finished stage-0 outputs may spawn a decode request"
    assert list(outputs[0]["prompt_token_ids"]) == [0]
