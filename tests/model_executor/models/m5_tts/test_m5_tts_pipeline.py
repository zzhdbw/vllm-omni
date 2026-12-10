# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Both M5-TTS pipelines must be reachable and keep their stage contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.model_executor.models.registry import _OMNI_MODELS
from vllm_omni.transformers_utils.configs.m5_tts import M5TTSBatchConfig

_DEPLOY_DIR = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy"

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_CASES = (
    ("m5_tts", "M5TTSForGeneration", "m5_tts.yaml"),
    ("m5_tts_batch", "M5TTSBatchedForGeneration", "m5_tts_batch.yaml"),
)


@pytest.mark.parametrize(("model_type", "arch", "deploy_name"), _CASES)
def test_pipeline_is_single_stage_and_wired(model_type: str, arch: str, deploy_name: str) -> None:
    pipeline = OMNI_PIPELINES[model_type]

    assert pipeline.model_arch == arch
    assert pipeline.default_deploy_config_name == deploy_name
    assert len(pipeline.stages) == 1, "both M5-TTS topologies are single-stage"
    stage = pipeline.stages[0]
    assert stage.execution_type.value == "llm_ar"
    assert stage.final_output is True
    assert stage.final_output_type == "audio"

    module, filename, class_name = _OMNI_MODELS[arch]
    assert module == "m5_tts"
    assert class_name == arch
    imported = __import__(f"vllm_omni.model_executor.models.{module}.{filename}", fromlist=[class_name])
    assert hasattr(imported, class_name)


@pytest.mark.parametrize(("_model_type", "_arch", "deploy_name"), _CASES)
def test_deploy_config_describes_one_stage(_model_type: str, _arch: str, deploy_name: str) -> None:
    config = yaml.safe_load((_DEPLOY_DIR / deploy_name).read_text())
    assert [stage["stage_id"] for stage in config["stages"]] == [0]
    assert config["stages"][0]["max_num_seqs"] >= 1


def test_batched_config_reports_the_audio_vocabulary() -> None:
    """The engine sizes its logits buffer from ``vocab_size``; zero divides."""
    config = M5TTSBatchConfig(audio_vocab_size=2051)
    assert config.vocab_size == 2051
