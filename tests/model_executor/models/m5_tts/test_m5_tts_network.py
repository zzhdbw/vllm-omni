# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU logic tests for the M5-TTS network port.

These pin the parts of the port that silently degrade audio rather than
crash: RoPE rescaling, cached-vs-full attention equivalence, the depth
decoder's position budget, and the released parameter counts.
"""

import pytest
import torch

from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import (
    DEFAULT_DECODER_FLAVOR,
    FLAVORS,
    M5TTSConfig,
)
from vllm_omni.model_executor.models.m5_tts.m5_tts_llm import (
    M5TransformerStack,
    llama3_rope_inv_freq,
    rope_cos_sin,
)
from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork, sample_top_k

pytestmark = [pytest.mark.core_model, pytest.mark.tts, pytest.mark.cpu]

# Released M5-TTS-50M checkpoint: backbone 30.42M + decoder 19.01M + tables.
_RELEASED_TOTAL = 149_850_112


def _tiny_config(**overrides) -> M5TTSConfig:
    kwargs = dict(
        backbone_flavor="llama-30M",
        decoder_flavor=DEFAULT_DECODER_FLAVOR,
        text_vocab_size=256,
        audio_vocab_size=128,
        audio_num_codebooks=4,
    )
    kwargs.update(overrides)
    return M5TTSConfig(**kwargs)


def _rope_reference(inv_freq: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Plain textbook RoPE cos/sin with HF's ``cat([f, f])`` layout."""
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def test_config_rejects_unknown_flavor():
    with pytest.raises(ValueError, match="backbone_flavor"):
        M5TTSConfig(backbone_flavor="llama-7B")
    with pytest.raises(ValueError, match="decoder_flavor"):
        M5TTSConfig(decoder_flavor="nope")


def test_config_geometry_defaults():
    cfg = M5TTSConfig()
    assert cfg.backbone_spec.num_layers == 8
    assert cfg.backbone_spec.hidden_size == 512
    assert cfg.backbone_spec.head_dim == 64
    assert cfg.decoder_spec.num_layers == 5
    assert cfg.decoder_steps == 15
    assert cfg.samples_per_frame == 1920
    assert cfg.hidden_size == 512
    assert cfg.codec_path() == "ASLP-lab/M5-TTS-Audio-Tokenizer"


@pytest.mark.parametrize("flavor", sorted(FLAVORS))
def test_flavor_specs_match_upstream_head_dims(flavor):
    """Every flavor keeps an explicit head dim of 64 or 128 (upstream shapes)."""
    spec = FLAVORS[flavor]
    assert spec.hidden_size % spec.num_heads == 0
    assert spec.num_heads % spec.num_kv_heads == 0
    assert spec.head_dim in (64, 128)


def test_rope_inv_freq_matches_llama3_formula():
    """theta 5e5 + factor 32 + high 4.0 / low 1.0, blended in the middle band."""
    spec = FLAVORS["llama-30M"]
    inv_freq = llama3_rope_inv_freq(spec, torch.device("cpu"))
    dim = spec.head_dim
    plain = 1.0 / (spec.rope_theta ** (torch.arange(0, dim, 2).float() / dim))

    wavelen = 2 * torch.pi / plain
    low = spec.rope_original_max_position / spec.rope_low_freq_factor
    high = spec.rope_original_max_position / spec.rope_high_freq_factor
    expected = torch.where(wavelen < high, plain, plain / spec.rope_scale_factor)
    middle = (wavelen >= high) & (wavelen <= low)
    smooth = (spec.rope_original_max_position / wavelen[middle] - spec.rope_low_freq_factor) / (
        spec.rope_high_freq_factor - spec.rope_low_freq_factor
    )
    expected[middle] = (1 - smooth) * (plain[middle] / spec.rope_scale_factor) + smooth * plain[middle]

    torch.testing.assert_close(inv_freq, expected)
    # The long-context rescaling must actually bite: at least one frequency is
    # divided by the factor, otherwise the config silently regressed.
    assert (inv_freq < plain).any()


def test_rope_layout_matches_reference():
    spec = FLAVORS["llama-30M"]
    inv_freq = llama3_rope_inv_freq(spec, torch.device("cpu"))
    positions = torch.tensor([0, 1, 5, 17])
    cos, sin = rope_cos_sin(inv_freq, positions)
    ref_cos, ref_sin = _rope_reference(inv_freq, positions)
    assert cos.shape == (4, 1, spec.head_dim)
    torch.testing.assert_close(cos.squeeze(1), ref_cos)
    torch.testing.assert_close(sin.squeeze(1), ref_sin)


def test_incremental_cache_matches_full_forward():
    """Prefill+decode through the KV cache == one full causal pass.

    This is the single most dangerous part of the port: a wrong causal mask or
    cache offset still produces well-shaped audio, just incoherent.
    """
    torch.manual_seed(0)
    spec = FLAVORS["llama-30M"]
    stack = M5TransformerStack(spec).eval()
    seq = 7

    x = torch.randn(seq, spec.hidden_size)
    positions = torch.arange(seq)

    with torch.inference_mode():
        full = stack(x, stack.new_cache(seq + 1), positions)

        cache = stack.new_cache(seq + 1)
        prefill = stack(x[:3], cache, positions[:3])
        tail = stack(x[3:], cache, positions[3:])
        incremental = torch.cat([prefill, tail], dim=0)

    torch.testing.assert_close(incremental, full, rtol=1e-5, atol=1e-5)


def test_kv_cache_grows_by_prompt_length():
    spec = FLAVORS["llama-30M"]
    stack = M5TransformerStack(spec).eval()
    cache = stack.new_cache(16)
    with torch.inference_mode():
        stack(torch.randn(5, spec.hidden_size), cache, torch.arange(5))
        assert cache.length == 5
        stack(torch.randn(1, spec.hidden_size), cache, torch.tensor([5]))
        assert cache.length == 6
    # A cache sized for 4 positions must reject the 5th frame.
    with pytest.raises(RuntimeError, match="overflow"):
        with torch.inference_mode():
            stack(torch.randn(5, spec.hidden_size), stack.new_cache(4), torch.arange(5))


def test_depth_decoder_position_budget():
    """N codebooks must consume exactly N positions and emit N-1 logits rows."""
    cfg = _tiny_config()
    net = M5TTSNetwork(cfg).eval()
    seen = {}
    original = net.decoder.forward

    def spy(x, cache, positions):
        seen["positions"] = len(positions)
        seen["cache_before"] = cache.length
        return original(x, cache, positions)

    net.decoder.forward = spy  # type: ignore[method-assign]
    last_h = torch.randn(cfg.backbone_spec.hidden_size)
    with torch.inference_mode():
        codes = net.decode_frame_depth(last_h, torch.tensor(1), top_k=4, temperature=1.0, generator=None)

    n_cb = cfg.audio_num_codebooks
    assert codes.shape == (n_cb,)
    assert seen["positions"] == 1  # only the last step is a single position
    assert seen["cache_before"] == n_cb - 1  # cache holds h_t + every earlier codebook


def test_predict_frame_returns_codec_range():
    """EOS suppressed -> always a full frame of codec-legal ids.

    ``forbid_eos=False`` lets codebook 0 sample id 0 (end-of-speech) and return
    ``None``, which made an earlier version of this test fail about one run in
    ``audio_vocab_size`` depending on the shared RNG state. Pin both the flag
    and the generator so the assertion is about the id range, not luck.
    """
    cfg = _tiny_config()
    net = M5TTSNetwork(cfg).eval()
    last_h = torch.randn(cfg.backbone_spec.hidden_size)
    with torch.inference_mode():
        for seed in range(8):
            frame = net.predict_frame(
                last_h,
                top_k=8,
                temperature=1.0,
                generator=torch.Generator().manual_seed(seed),
                forbid_eos=True,
            )
            assert frame is not None
            assert frame.shape == (cfg.audio_num_codebooks,)
            assert int(frame.min()) >= 0
            # 2048-wide codebooks: never emit a code the codec cannot decode.
            assert int(frame.max()) <= 2047


def test_sample_top_k_forbid_zero_blocks_eos():
    """Upstream's ``need_finish`` guard: id 0 must be unreachable early on."""
    logits = torch.zeros(64)
    logits[0] = 1e4  # would win outright without the guard
    generator = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        for _ in range(32):
            token = sample_top_k(logits, top_k=64, temperature=1.0, generator=generator, forbid_zero=True)
            assert int(token) != 0


def test_sample_top_k_restricts_support():
    logits = torch.arange(100, dtype=torch.float32)
    generator = torch.Generator().manual_seed(0)
    seen = set()
    with torch.inference_mode():
        for _ in range(200):
            seen.add(int(sample_top_k(logits, top_k=3, temperature=1.0, generator=generator)))
    assert seen <= {97, 98, 99}


def test_released_parameter_count():
    """The published checkpoint is ~150M once embedding tables are counted.

    The advertised "50M LM" is backbone + decoder only; if this drifts, the
    config no longer matches the released weights and ``strict=True`` loading
    would fail anyway -- this test fails earlier and more legibly.
    """
    cfg = M5TTSConfig()
    net = M5TTSNetwork(cfg)
    total = sum(p.numel() for p in net.parameters())
    core = sum(p.numel() for p in net.backbone.parameters()) + sum(p.numel() for p in net.decoder.parameters())
    tables = total - core
    assert core == 49_428_480, f"backbone+decoder drifted: {core:,}"
    assert tables == 100_421_632, f"embedding/head tables drifted: {tables:,}"
    assert total == _RELEASED_TOTAL, f"total drifted: {total:,}"
