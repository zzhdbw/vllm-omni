# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VLLM-Omni project
"""End-to-end composition of the two M5-TTS stages, without the engine.

Drives the talker frame by frame (greedy codebook 0 from its own logits), passes
the frames through the real stage-0 -> stage-1 payload function, decodes them in the
codec stage, and checks the result is audible audio of the expected duration.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.m5_tts_code2wav import M5TTSCode2Wav
from vllm_omni.model_executor.models.m5_tts.m5_tts_talker import (
    M5TTSTalkerForConditionalGeneration,
)
from vllm_omni.model_executor.stage_input_processors.m5_tts import (
    talker2code2wav_full_payload,
)

MODEL = "/models/M5-TTS-50M-CustomVoice"
_STEPS = 16  # frames
_SAMPLES_PER_FRAME = 1920


class _Request:
    def __init__(self, request_id: str, finished: bool) -> None:
        self.request_id = request_id
        self.finished = finished


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_two_stages_compose_into_audio(monkeypatch) -> None:
    # The codec decode is sensitive to CUDA state left behind by other tests in the
    # same process, so this runs on demand in a dedicated process:
    #     M5_TWO_STAGE_E2E=1 pytest tests/.../test_m5_tts_two_stage_e2e.py
    if os.environ.get("M5_TWO_STAGE_E2E") != "1":
        pytest.skip("set M5_TWO_STAGE_E2E=1 to run the isolated two-stage check")
    # The codec stage's CUDA graph is covered by its own test; here it would only
    # add capture state that other tests in the same process can disturb.
    monkeypatch.setenv("M5_TTS_CODEC_GRAPH", "0")
    if not (Path(MODEL) / "model.safetensors").is_file():
        pytest.skip("M5-TTS bundle not available")

    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)
    n_cb = int(cfg.audio_num_codebooks)

    talker = M5TTSTalkerForConditionalGeneration(config=cfg).to(device=device, dtype=torch.bfloat16).eval()
    talker.network.load_state_dict(
        {k: v for k, v in load_file(f"{MODEL}/model.safetensors").items() if not k.startswith("tokenizer.")},
        strict=False,
    )
    codec_stage = M5TTSCode2Wav(model_path=MODEL, device=device)

    # Fixed prompt so the frame sequence is identical on every run; a random one
    # can make the talker emit an all-zero (end-of-speech) frame straight away.
    prompt = torch.tensor([9707, 1879, 11, 2231, 1833, 13, 449, 497, 220, 16, 15, 2395], device=device)
    infos = [{"req_id": "e2e", "seed": 11, "top_k": 1}]

    with torch.inference_mode():
        out = talker.forward(input_ids=prompt.unsqueeze(0), runtime_additional_information=infos)
        frames = []
        hidden = out.text_hidden_states
        for _ in range(_STEPS):
            c0 = int(torch.argmax(talker.compute_logits(hidden)[0]))
            out = talker.forward(input_ids=torch.tensor([[c0]], device=device), runtime_additional_information=infos)
            frame = out.multimodal_outputs["codes"]["audio"][0]
            if not bool(frame.any()):
                break  # end-of-speech frame; the engine stops here too
            frames.append(frame.clone())
            hidden = out.text_hidden_states

        code_matrix = torch.stack(frames)
        assert code_matrix.ndim == 2 and code_matrix.shape[1] == n_cb
        assert bool(code_matrix.any()), "talker produced only empty frames"

    # The two models do not need to be resident at once; releasing the talker keeps
    # the codec stage from competing for memory with the rest of the suite.
    del talker
    torch.accelerator.empty_cache()
    codec_stage = M5TTSCode2Wav(model_path=MODEL, device=device)

    with torch.inference_mode():
        payload = talker2code2wav_full_payload(None, {"codes.audio": code_matrix}, _Request("e2e", True))
        staged = payload["codes"]["audio"]

        audio_parts = []
        for start in range(0, staged.shape[0], 8):
            piece = staged[start : start + 8]
            result = codec_stage.forward(
                runtime_additional_information=[{"codes.audio": piece, "finished": start + 8 >= staged.shape[0]}],
                request_ids=["e2e"],
            )
            audio_parts.append(result["model_outputs"][0])
        audio = torch.cat([part for part in audio_parts if part.numel()])

    assert torch.isfinite(audio).all(), "codec stage returned non-finite samples"
    rms = float(audio.pow(2).mean().sqrt())
    assert rms > 1e-3, f"audio is effectively silent (rms={rms:.6f})"
    assert audio.numel() == code_matrix.shape[0] * _SAMPLES_PER_FRAME, (
        f"expected {code_matrix.shape[0] * _SAMPLES_PER_FRAME} samples for "
        f"{code_matrix.shape[0]} frames, got {audio.numel()}"
    )
    assert int(result["sr"][0]) == 24000
