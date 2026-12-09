# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The batched M5-TTS sampler must equal the per-row kernel, row by row.

Batching the sampler is what lets N co-scheduled requests finish a codebook in one
launch; a row-order or masking difference would silently mix requests.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts import m5_tts_fused as fused


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_batched_sampler_matches_per_row_kernel() -> None:
    if not fused.fused_kernels_available("cuda") or not torch.cuda.is_available():
        pytest.skip("Triton/CUDA unavailable")

    torch.manual_seed(0)
    rows, vocab = 4, 2051
    for _ in range(10):
        logits = torch.randn(rows, vocab, device="cuda", dtype=torch.float32) * 3
        noise = torch.randn(rows, vocab, device="cuda", dtype=torch.float32)
        for k in (1, 2, 10, 50):
            batched = fused.sample_top_k_gumbel_batched(logits, noise, top_k=k)
            per_row = torch.stack(
                [fused.sample_top_k_gumbel(logits[row], noise[row], top_k=k) for row in range(rows)]
            )
            assert torch.equal(batched, per_row), f"top_k={k}: {batched.tolist()} vs {per_row.tolist()}"


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_batched_sampler_respects_forbid_zero() -> None:
    if not fused.fused_kernels_available("cuda") or not torch.cuda.is_available():
        pytest.skip("Triton/CUDA unavailable")

    torch.manual_seed(0)
    rows, vocab = 4, 2051
    logits = torch.zeros(rows, vocab, device="cuda", dtype=torch.float32)
    noise = torch.randn(rows, vocab, device="cuda", dtype=torch.float32)
    batched = fused.sample_top_k_gumbel_batched(logits, noise, top_k=10, forbid_zero=True)
    per_row = torch.stack(
        [fused.sample_top_k_gumbel(logits[row], noise[row], top_k=10, forbid_zero=True) for row in range(rows)]
    )
    assert torch.equal(batched, per_row)
    assert bool((batched != 0).all()), "forbid_zero must suppress the end-of-speech id"


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_batched_sampler_rejects_wrong_rank() -> None:
    logits = torch.zeros(2051, device="cuda")
    with pytest.raises(ValueError, match="expected .B, V. logits"):
        fused.sample_top_k_gumbel_batched(logits, logits, top_k=10)
