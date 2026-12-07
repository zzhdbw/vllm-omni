# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA-graph depth-decoder loop: equivalence, determinism, speed.

The graph path must not change what the model computes. Proving that through
sampled codes is impossible in general -- two branches sampled from an exact
logit tie are both correct but different. So the equivalence test compares the
**KV cache**, which is a pure function of the op sequence, and separately checks
that any code divergence happens exactly where the eager logits are tied.

L4: needs a GPU and the released checkpoint (`M5_TTS_LM_REPO`, default the
CustomVoice repo id).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig
from vllm_omni.model_executor.models.m5_tts.m5_tts_depth_graph import M5DepthGraphRunner
from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork, sample_top_k

pytestmark = [pytest.mark.full_model, pytest.mark.tts]

LM_REPO = os.environ.get("M5_TTS_LM_REPO", "ASLP-lab/M5-TTS-50M-CustomVoice")

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")


def _build_network() -> M5TTSNetwork:
    from safetensors.torch import load_file

    root = Path(LM_REPO).expanduser()
    if not root.is_dir():
        from vllm_omni.transformers_utils.repo_utils import hf_api

        root = Path(hf_api().snapshot_download(repo_id=LM_REPO, allow_patterns=["*.safetensors"]))
    state = load_file(str(root / "model.safetensors"), device="cpu")
    config = M5TTSConfig(
        backbone_flavor="llama-30M",
        decoder_flavor="llama-20M",
        text_vocab_size=int(state["text_embeddings.weight"].shape[0]),
        audio_vocab_size=2051,
        audio_num_codebooks=16,
    )
    network = M5TTSNetwork(config).bfloat16()
    network.load_state_dict({k: v.bfloat16() for k, v in state.items()}, strict=True)
    return network.to("cuda:0").eval()


@pytest.fixture(scope="module")
def setup():
    network = _build_network()
    torch.manual_seed(0)
    last_h = torch.randn(network.config.backbone_spec.hidden_size, device="cuda:0", dtype=torch.bfloat16)
    c0 = torch.tensor(500, device="cuda:0")
    return network, last_h, c0


def _eager_run(network, last_h, c0, *, top_k: int, temperature: float, generator):
    """Upstream-shaped depth loop, recording logits and the final KV cache."""
    config = network.config
    vocab = config.audio_vocab_size
    cache = network.decoder.new_cache(config.audio_num_codebooks + 2)
    curr_h = torch.stack([last_h, network.audio_embeddings(c0)], dim=0)
    positions = torch.arange(2, device="cuda:0")
    codes = [int(c0)]
    logits = []
    with torch.inference_mode():
        for step in range(1, config.audio_num_codebooks):
            hidden = network.decoder(network.projection(curr_h), cache, positions)
            step_logits = (hidden[-1] @ network.audio_head[step - 1]).float()
            logits.append(step_logits)
            ci = sample_top_k(step_logits, top_k=top_k, temperature=temperature, generator=generator)
            codes.append(int(ci))
            curr_h = network.audio_embeddings(ci + step * vocab).unsqueeze(0)
            positions = torch.tensor([cache.length], device="cuda:0")
    depth = config.audio_num_codebooks
    kv = (cache.layers[0].k[:depth].clone(), cache.layers[0].v[:depth].clone())
    return codes, logits, kv


@cuda_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_depth_graph_reproduces_eager_computation(setup) -> None:
    """KV cache must be bit-identical up to the first sampled-code divergence.

    Greedy decoding (top_k=1) removes sampling randomness, so any remaining
    difference is the graph's op sequence disagreeing with the eager one. The
    only tolerated divergence is at an exact logit tie, where both branches are
    legitimate samples.
    """
    network, last_h, c0 = setup
    eager_codes, eager_logits, eager_kv = _eager_run(
        network,
        last_h,
        c0,
        top_k=1,
        temperature=1.0,
        generator=torch.Generator(device="cuda:0").manual_seed(5),
    )

    runner = M5DepthGraphRunner(network, num_steps=network.config.audio_num_codebooks)
    runner.noise.zero_()  # neutralises the Gumbel term -> deterministic argmax
    runner.ensure_captured(1)
    graph_codes = runner.run(last_h, c0, top_k=1, temperature=1.0, generator=None).tolist()

    first_diff = next(
        (i for i, (a, b) in enumerate(zip(eager_codes, graph_codes, strict=True)) if a != b),
        None,
    )
    # Codebook ``d`` diverging means embed(c_d) only reaches position ``d + 1``,
    # so positions 0..d were produced from identical inputs.
    checked = len(eager_codes) if first_diff is None else first_diff + 1
    for name, eager_buf, graph_buf in (
        ("K", eager_kv[0], runner.cache.layers[0].k),
        ("V", eager_kv[1], runner.cache.layers[0].v),
    ):
        torch.testing.assert_close(
            eager_buf[:checked].float(),
            graph_buf[:checked].float(),
            rtol=0,
            atol=0,
            msg=lambda m, name=name: f"{name} diverged before any sampling difference: {m}",
        )

    if first_diff is not None:
        # A divergence is only acceptable where the eager logits are tied.
        step_logits = eager_logits[first_diff - 1]
        top2 = torch.topk(step_logits, 2).values
        assert float(top2[0] - top2[1]) == 0.0, (
            f"codes diverged at codebook {first_diff} with a non-zero top-2 gap "
            f"{float(top2[0] - top2[1]):.6f}; the graph path is not computing the same thing"
        )


@cuda_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_depth_graph_samples_in_range_and_is_deterministic(setup) -> None:
    network, last_h, c0 = setup
    runner = M5DepthGraphRunner(network, num_steps=network.config.audio_num_codebooks)
    runner.ensure_captured(10)

    def one_frame(seed: int) -> torch.Tensor:
        return runner.run(
            last_h,
            c0,
            top_k=10,
            temperature=0.9,
            generator=torch.Generator(device="cuda:0").manual_seed(seed),
        )

    first = one_frame(11)
    assert first.numel() == network.config.audio_num_codebooks
    assert int(first.min()) >= 0
    assert int(first.max()) <= network.config.audio_vocab_size - 1
    torch.testing.assert_close(first, one_frame(11), rtol=0, atol=0)


@cuda_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_depth_graph_is_faster_than_eager(setup) -> None:
    """Launch overhead dominates at 512-wide seq-1 decode; the graph must win."""
    network, last_h, c0 = setup
    runner = M5DepthGraphRunner(network, num_steps=network.config.audio_num_codebooks)
    runner.ensure_captured(10)

    def bench(fn, iterations: int = 15) -> float:
        for _ in range(3):
            fn()
        torch.accelerator.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.accelerator.synchronize()
        return (time.perf_counter() - start) / iterations * 1000.0

    generator = torch.Generator(device="cuda:0").manual_seed(1)
    graph_ms = bench(lambda: runner.run(last_h, c0, top_k=10, temperature=0.9, generator=generator))
    eager_ms = bench(lambda: network.decode_frame_depth(last_h, c0, top_k=10, temperature=0.9, generator=generator))
    assert graph_ms < eager_ms / 1.2, (
        f"graph replay {graph_ms:.2f} ms is not meaningfully faster than eager {eager_ms:.2f} ms"
    )
