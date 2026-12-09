# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The two new M5-TTS models must satisfy vLLM's model protocol.

The engine rejects a stage whose model class cannot be recognised as a text
generation model, so the protocol methods (``embed_input_ids``, ``compute_logits``)
and the weight loader are part of the wiring, not optional extras.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.m5_tts_code2wav import M5TTSCode2Wav
from vllm_omni.model_executor.models.m5_tts.m5_tts_talker import (
    M5TTSTalkerForConditionalGeneration,
)

MODEL = "/models/M5-TTS-50M-CustomVoice"


def test_both_models_satisfy_the_vllm_generation_protocol() -> None:
    from vllm.model_executor.models.interfaces_base import (
        _check_vllm_model_embed_input_ids,
        _check_vllm_model_forward,
        _check_vllm_model_init,
        is_text_generation_model,
    )

    for cls in (M5TTSTalkerForConditionalGeneration, M5TTSCode2Wav):
        assert _check_vllm_model_init(cls), f"{cls.__name__} lacks a vllm_config __init__"
        assert _check_vllm_model_embed_input_ids(cls), f"{cls.__name__} lacks embed_input_ids"
        assert _check_vllm_model_forward(cls), f"{cls.__name__} lacks a usable forward"
        assert is_text_generation_model(cls), f"{cls.__name__} is not seen as a generation model"


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_talker_load_weights_covers_every_parameter() -> None:
    """Every backbone/depth parameter must be reported as loaded, whatever prefix."""
    from safetensors.torch import load_file
    from transformers import AutoConfig

    bundle = Path(MODEL)
    if not (bundle / "model.safetensors").is_file():
        pytest.skip("M5-TTS bundle not available")

    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)
    talker = M5TTSTalkerForConditionalGeneration(config=cfg)
    checkpoint = load_file(str(bundle / "model.safetensors"))
    loaded = talker.load_weights(list(checkpoint.items()))

    params = set(dict(talker.network.named_parameters())) | set(dict(talker.network.named_buffers()))
    # Derived buffers (rotary inverse frequencies, codebook offsets) are computed at
    # build time and are not part of the checkpoint.
    params = {name for name in params if not name.split(".")[-1].startswith("_")}
    missing = params - loaded
    assert not missing, f"{len(missing)} parameters were not loaded, e.g. {sorted(missing)[:3]}"

    # A prefixed checkpoint (the engine may hand us one) must load the same set.
    prefixed = {f"talker.{name}": tensor for name, tensor in checkpoint.items()}
    talker2 = M5TTSTalkerForConditionalGeneration(config=cfg)
    loaded_prefixed = talker2.load_weights(list(prefixed.items()))
    assert params <= loaded_prefixed, "prefixed checkpoint names did not resolve"


def test_code2wav_consumes_the_protocol_calls() -> None:
    class _Stub:
        pass

    stage = M5TTSCode2Wav.__new__(M5TTSCode2Wav)
    stage._states = {}
    assert stage.compute_logits(torch.zeros(1, 4)) is None
    ids = torch.tensor([1, 2, 3])
    embeds = stage.embed_input_ids(ids)
    assert embeds.shape[0] == ids.shape[0]
