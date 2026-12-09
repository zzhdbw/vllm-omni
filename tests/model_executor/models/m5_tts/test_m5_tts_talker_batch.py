# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multi-request isolation: another request in the batch must not change a row.

Both runs use two rows in one ``forward`` call, so the batched depth decode is on
the hot path. Only the neighbour's codebook-0 sequence differs; the first row's
emitted frames must be identical.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.m5_tts_talker import (
    M5TTSTalkerForConditionalGeneration,
)

MODEL = "/models/M5-TTS-50M-CustomVoice"
_STEPS = 3


def _run_pair(network, prompt_a, prompt_b, c0_a, c0_b, device):
    """Drive two requests together and return row 0's frames."""
    talker = M5TTSTalkerForConditionalGeneration(config=network).to(device=device, dtype=torch.bfloat16).eval()
    talker.network.load_state_dict(
        {k: v for k, v in load_file(f"{MODEL}/model.safetensors").items() if not k.startswith("tokenizer.")},
        strict=False,
    )
    infos = [{"req_id": "A", "seed": 7}, {"req_id": "B", "seed": 7}]
    with torch.inference_mode():
        talker.forward(
            input_ids=torch.stack([prompt_a, prompt_b]),
            runtime_additional_information=infos,
        )
        frames = []
        for step in range(_STEPS):
            out = talker.forward(
                input_ids=torch.tensor([[c0_a[step]], [c0_b[step]]], device=device),
                runtime_additional_information=infos,
            )
            frames.append(out.multimodal_outputs["codes"]["audio"][0].clone())
    return torch.stack(frames)


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_neighbour_request_does_not_change_a_row() -> None:
    if not (Path(MODEL) / "model.safetensors").is_file():
        pytest.skip("M5-TTS bundle not available")

    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)

    prompt_a = torch.randint(100, 1000, (8,), device=device)
    prompt_b = torch.randint(100, 1000, (8,), device=device)
    c0_a = [101, 202, 303]
    c0_b_first = [404, 505, 606]
    c0_b_second = [707, 808, 909]

    first = _run_pair(cfg, prompt_a, prompt_b, c0_a, c0_b_first, device)
    second = _run_pair(cfg, prompt_a, prompt_b, c0_a, c0_b_second, device)

    assert first.shape == (_STEPS, int(cfg.audio_num_codebooks))
    assert torch.equal(first, second), "row 0 changed when only row 1's codes changed"
    # Emitted codes are shifted to the codec convention (``codec_id``), so the
    # first codebook is the engine's id minus one.
    assert torch.equal(first[:, 0], torch.tensor(c0_a, device=device) - 1), "codebook 0 must echo the engine's id"
