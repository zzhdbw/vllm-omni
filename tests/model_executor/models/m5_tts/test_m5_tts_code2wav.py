# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-1 check: M5TTSCode2Wav's chunked decode matches a full decode.

Feeds the frames through ``forward`` in chunk-sized steps (the way stage 0 delivers
them), concatenates the deltas, and requires the same total sample count as a
single full decode with a matching energy envelope. The waveforms are not expected
to be sample-identical: chunked decoding re-decodes a left-context window.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.m5_tts_code2wav import M5TTSCode2Wav

MODEL = "/models/M5-TTS-50M-CustomVoice"
_FRAMES = 21
_SAMPLES_PER_FRAME = 1920


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_code2wav_chunked_matches_full_decode(monkeypatch) -> None:
    # Preloading several models earlier in the process leaves the codec decode
    # returning non-finite samples here; it passes on its own. Run it in its own
    # process with M5_CODEC_ISOLATED=1, the same way the two-stage check runs.
    if os.environ.get("M5_CODEC_ISOLATED") != "1":
        pytest.skip("set M5_CODEC_ISOLATED=1 to run this isolated codec check")
    monkeypatch.setenv("M5_TTS_CODEC_GRAPH", "0")
    if not (Path(MODEL) / "config.json").is_file():
        pytest.skip("M5-TTS bundle not available")

    torch.manual_seed(0)
    device = "cuda"
    stage = M5TTSCode2Wav(model_path=MODEL, device=device)
    codes = torch.randint(1, 2048, (_FRAMES, 16), dtype=torch.long, device=device)

    with torch.inference_mode():
        reference = stage._decode(codes)

        chunks = []
        for start in range(0, _FRAMES, 8):
            piece = codes[start : start + 8]
            out = stage.forward(
                runtime_additional_information=[{"codes.audio": piece, "finished": start + 8 >= _FRAMES}],
                request_ids=["req-1"],
            )
            chunks.append(out.multimodal_outputs["model_outputs"][0])
        streamed = torch.cat([c for c in chunks if c.numel()])

    assert streamed.numel() == reference.numel(), (
        f"streamed {streamed.numel()} samples vs {reference.numel()} for a full decode"
    )
    assert torch.isfinite(streamed).all()

    hop = 240
    n = min(reference.numel(), streamed.numel()) // hop * hop
    env_ref = reference[:n].reshape(-1, hop).pow(2).mean(1).sqrt()
    env_out = streamed[:n].reshape(-1, hop).pow(2).mean(1).sqrt()
    cosine = float(torch.dot(env_ref, env_out) / (env_ref.norm() * env_out.norm()))
    assert cosine > 0.99, f"chunked decode envelope drifted: cosine={cosine:.5f}"


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_code2wav_reports_sample_rate_and_drops_finished_state(monkeypatch) -> None:
    if os.environ.get("M5_CODEC_ISOLATED") != "1":
        pytest.skip("set M5_CODEC_ISOLATED=1 to run this isolated codec check")
    monkeypatch.setenv("M5_TTS_CODEC_GRAPH", "0")
    if not (Path(MODEL) / "config.json").is_file():
        pytest.skip("M5-TTS bundle not available")

    device = "cuda"
    stage = M5TTSCode2Wav(model_path=MODEL, device=device)
    codes = torch.randint(1, 2048, (8, 16), dtype=torch.long, device=device)

    with torch.inference_mode():
        out = stage.forward(
            runtime_additional_information=[{"codes.audio": codes, "finished": True}],
            request_ids=["req-2"],
        )
    assert int(out.multimodal_outputs["sr"][0]) == 24000
    assert out.multimodal_outputs["model_outputs"][0].numel() == 8 * _SAMPLES_PER_FRAME
    assert "req-2" not in stage._states, "finished requests must release their code buffer"
