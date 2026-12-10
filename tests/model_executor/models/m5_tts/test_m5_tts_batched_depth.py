# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batched M5-TTS depth decode: rows must not interfere.

This is the cross-talk gate for the batched decode loop: a B=4 call must return
exactly what four B=1 calls return for the same rows, and each row must keep its
own codebooks. Sampling is driven by an explicit noise tensor so the comparison is
deterministic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork

MODEL = "/models/M5-TTS-50M-CustomVoice"
_ROWS = 4


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_batched_depth_decode_has_no_cross_talk() -> None:
    bundle = Path(MODEL)
    if not (bundle / "model.safetensors").is_file():
        pytest.skip("M5-TTS bundle not available")

    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)
    net = M5TTSNetwork(cfg).to(device=device, dtype=torch.bfloat16).eval()
    net.load_state_dict(
        {k: v for k, v in load_file(str(bundle / "model.safetensors")).items() if not k.startswith("tokenizer.")},
        strict=False,
    )

    vocab = int(cfg.audio_vocab_size)
    num_cb = int(cfg.audio_num_codebooks)
    last_h = torch.randn(_ROWS, cfg.backbone_spec.hidden_size, device=device, dtype=torch.bfloat16)
    c0 = torch.randint(1, 2048, (_ROWS,), device=device)
    noise = torch.randn(_ROWS, num_cb, vocab, device=device)

    with torch.inference_mode():
        batched = net.decode_frame_depth_batched(last_h, c0, top_k=10, temperature=0.9, noise=noise)
        per_row = torch.stack(
            [
                net.decode_frame_depth_batched(
                    last_h[row : row + 1],
                    c0[row : row + 1],
                    top_k=10,
                    temperature=0.9,
                    noise=noise[row : row + 1],
                )[0]
                for row in range(_ROWS)
            ]
        )

    assert batched.shape == (_ROWS, num_cb)
    assert torch.equal(batched, per_row), "a row's codes changed when the batch was widened"
    assert len({tuple(row.tolist()) for row in batched.cpu()}) == _ROWS, "rows collapsed onto one another"
    assert torch.equal(batched[:, 0], c0), "codebook 0 must be the id that was passed in"


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_batched_kv_cache_keeps_rows_apart() -> None:
    """The per-layer cache writes each row's keys into its own slot."""
    from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5StackSpec
    from vllm_omni.model_executor.models.m5_tts.m5_tts_llm import M5LayerKVCache

    spec = M5StackSpec(num_layers=1, hidden_size=8, num_heads=2, num_kv_heads=1, intermediate_size=16)
    cache = M5LayerKVCache(spec, max_len=4, device=torch.device("cuda"), dtype=torch.float32, batch_size=3)

    k = torch.arange(3 * 1 * 4, device="cuda", dtype=torch.float32).reshape(3, 1, 1, 4)
    v = k + 100
    k_all, v_all = cache.append(k, v)
    assert k_all.shape == (3, 1, 1, 4)
    for row in range(3):
        assert torch.equal(k_all[row, 0, 0], k[row, 0, 0])
        assert torch.equal(v_all[row, 0, 0], v[row, 0, 0])

    # A 3-D append is the unbatched request path and must keep its old shape.
    single = M5LayerKVCache(spec, max_len=4, device=torch.device("cuda"), dtype=torch.float32)
    k3 = torch.ones(1, 1, 4, device="cuda")
    k_out, _ = single.append(k3, k3)
    assert k_out.shape == (1, 1, 4)
