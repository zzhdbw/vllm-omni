# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU logic tests for the M5-TTS network port.

These pin the parts of the port that silently degrade audio rather than
crash: RoPE rescaling, cached-vs-full attention equivalence, the depth
decoder's position budget, and the released parameter counts.
"""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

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
    """theta 5e5 + factor 32 + high 4.0 / low 1.0, blended in the middle band.

    The trailing assertion requires the rescaling to actually bite -- at least
    one frequency divided by the factor -- so a config that silently regressed to
    plain RoPE cannot pass on shape alone.
    """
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
    assert seen["positions"] == 1, "only the last step is a single position"
    assert seen["cache_before"] == n_cb - 1, "cache holds h_t plus every earlier codebook"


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
            assert int(frame.max()) <= 2047


def test_eos_requires_a_whole_zero_frame(monkeypatch):
    """``c0 == 0`` alone must not end the utterance.

    Upstream breaks on ``torch.all(sample == 0)``. Stopping as soon as codebook 0
    hit the EOS id truncated speech whose depth codebooks were still non-zero.
    """
    import vllm_omni.model_executor.models.m5_tts.m5_tts_network as network_mod

    cfg = _tiny_config()
    net = M5TTSNetwork(cfg).eval()
    last_h = torch.randn(cfg.backbone_spec.hidden_size)

    monkeypatch.setattr(network_mod, "sample_top_k", lambda *a, **k: torch.tensor(0))
    monkeypatch.setattr(
        net,
        "decode_frame_depth",
        lambda *a, **k: torch.tensor([0, 1] + [0] * (cfg.audio_num_codebooks - 2)),
    )

    with torch.inference_mode():
        frame = net.predict_frame(last_h, top_k=4, temperature=1.0, generator=None, forbid_eos=False)

    assert frame is not None
    assert frame.shape == (cfg.audio_num_codebooks,)


def test_all_zero_frame_is_eos(monkeypatch):
    import vllm_omni.model_executor.models.m5_tts.m5_tts_network as network_mod

    cfg = _tiny_config()
    net = M5TTSNetwork(cfg).eval()
    last_h = torch.randn(cfg.backbone_spec.hidden_size)

    monkeypatch.setattr(network_mod, "sample_top_k", lambda *a, **k: torch.tensor(0))
    monkeypatch.setattr(
        net, "decode_frame_depth", lambda *a, **k: torch.zeros(cfg.audio_num_codebooks, dtype=torch.long)
    )

    with torch.inference_mode():
        assert net.predict_frame(last_h, top_k=4, temperature=1.0, generator=None, forbid_eos=False) is None


def test_sample_top_k_forbid_zero_blocks_eos():
    """Upstream's ``need_finish`` guard: id 0 must be unreachable early on."""
    logits = torch.zeros(64)
    logits[0] = 1e4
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


def test_adapter_rejects_top_k_outside_the_audio_vocabulary():
    """``top_k`` is client-controlled, so both ends are checked at admission.

    Only the lower bound used to be validated: ``top_k=2052`` was accepted by the
    adapter and then raised inside the sampler after the request had been
    admitted, and every distinct value also used to add a permanent CUDA graph
    to the cache.
    """
    from unittest.mock import MagicMock

    from vllm_omni.entrypoints.openai.tts_adapters.m5_tts import M5TTSAdapter

    adapter = M5TTSAdapter.__new__(M5TTSAdapter)
    adapter.ctx = MagicMock()
    adapter.ctx.server._apply_uploaded_speaker.return_value = None
    max_top_k = adapter.max_top_k()

    class _Req:
        """Minimal request stub: any unset field reads as ``None``."""

        input = "x"

        def __init__(self, top_k):
            self.extra_params = {"top_k": top_k}

        def __getattr__(self, name):
            return None

    assert max_top_k == 2051
    assert adapter.validate(_Req(1)) is None
    assert adapter.validate(_Req(max_top_k)) is None
    for bad in (0, -3, max_top_k + 1, 9999):
        err = adapter.validate(_Req(bad))
        assert err is not None and "top_k" in err


def test_graph_cache_is_bounded(monkeypatch):
    """Distinct ``top_k`` values must not accumulate graphs forever."""
    from vllm_omni.model_executor.models.m5_tts import m5_tts_depth_graph

    class _FakeRunner(m5_tts_depth_graph.M5DepthGraphRunner):
        def __init__(self):
            self._graphs = {}
            self._graph_order = []
            self.captures = []

        def _capture(self, top_k):
            self.captures.append(top_k)
            return [f"graph-{top_k}"]

    runner = _FakeRunner()
    limit = m5_tts_depth_graph._MAX_CACHED_TOP_K
    for top_k in range(1, limit + 4):
        runner.ensure_captured(top_k)

    assert len(runner._graphs) == limit
    assert len(runner._graph_order) == limit
    assert set(runner._graphs) == {limit + 2, limit + 3}

    runner.ensure_captured(1)
    assert runner._graph_order[-1] == 1


def test_adapter_rejects_nested_zero_temperature():
    """``extra_params.temperature`` must be validated, not only the top-level field.

    Nested zero used to slip through admission, reach the sampler and raise inside
    model forward -- the engine answered 500 and marked the stage dead, so every
    following request failed too.
    """
    from unittest.mock import MagicMock

    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.tts_adapters.m5_tts import M5TTSAdapter

    adapter = M5TTSAdapter.__new__(M5TTSAdapter)
    adapter.ctx = MagicMock()
    adapter.ctx.server._apply_uploaded_speaker.return_value = None

    request = OpenAICreateSpeechRequest(input="x", extra_params={"temperature": 0.0})
    err = adapter.validate(request)
    assert err is not None and "temperature" in err

    for invalid in (-1.0, "hot", float("inf")):
        with pytest.raises(ValidationError):
            OpenAICreateSpeechRequest(input="x", extra_params={"temperature": invalid})

    ok = OpenAICreateSpeechRequest(input="x", extra_params={"temperature": 0.5})
    assert adapter.validate(ok) is None
    top_level = OpenAICreateSpeechRequest(input="x", temperature=0.5)
    assert adapter.validate(top_level) is None


def test_reference_audio_content_validation():
    """Unusable reference audio must be rejected at admission, not inside forward."""
    import numpy as np

    from vllm_omni.model_executor.models.m5_tts.reference_audio import validate_reference_audio

    assert validate_reference_audio(np.zeros(0, dtype=np.float32), 24000)
    assert validate_reference_audio(np.zeros(24000, dtype=np.float32), 24000)
    assert validate_reference_audio(np.array([np.nan] * 100, dtype=np.float32), 24000)
    assert validate_reference_audio(np.array([[np.inf, 0.0]] * 100, dtype=np.float32), 24000)

    speech = np.zeros(24000, dtype=np.float32)
    speech[12000:13200] = 0.25
    assert validate_reference_audio(speech, 24000) is None


def test_overlong_clone_prompt_fails_fast(monkeypatch):
    """An over-budget prompt must raise instead of silently dropping the reference.

    Trimming the text half removed every reference frame from the backbone's
    view while the codec still conditioned on those codes, so the output had the
    wrong timbre and only a truncated flag to show for it.
    """
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import M5TTSForGeneration

    model = M5TTSForGeneration.__new__(M5TTSForGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(max_sequence_length=8, audio_num_codebooks=16, audio_vocab_size=2051)
    model._device = torch.device("cpu")

    frames = torch.zeros(20, 17, dtype=torch.long)
    mask = torch.zeros(20, 17, dtype=torch.bool)
    ref_codes = torch.zeros(10, 16, dtype=torch.long)
    monkeypatch.setattr(model, "_build_prompt", lambda info, text: (frames, mask, 10, ref_codes))

    with pytest.raises(ValueError, match="max_sequence_length"):
        next(model._create_stream_gen({"text": ["long"], "ref_text": ["transcript"], "req_id": "r1"}))


def _stub_adapter():
    from unittest.mock import MagicMock

    from vllm_omni.entrypoints.openai.tts_adapters.m5_tts import M5TTSAdapter

    adapter = M5TTSAdapter.__new__(M5TTSAdapter)
    adapter.ctx = MagicMock()
    adapter.ctx.server._apply_uploaded_speaker.return_value = None
    adapter.ctx.engine_client.vllm_config.model_config.hf_config.max_sequence_length = 20
    adapter._cached_tokenizer = None
    return adapter


def test_adapter_rejects_reserved_conditioning_delimiter():
    """A caller-supplied marker would raise inside forward and kill the stage."""
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    adapter = _stub_adapter()
    for marker in ("<|caption_begin|>", "<|lang_end|>", "<|speaker_start|>"):
        err = adapter.validate(OpenAICreateSpeechRequest(input=f"hello {marker} world"))
        assert err is not None and "delimiter" in err

    ok = adapter.validate(OpenAICreateSpeechRequest(input="plain text"))
    assert ok is None


def test_adapter_rejects_unsupported_public_fields():
    """Fields M5 cannot honour must 4xx instead of pretending to apply them."""
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    adapter = _stub_adapter()
    cases = {
        "speaker_embedding": {"speaker_embedding": [0.1, 0.2]},
        "x_vector_only_mode": {"x_vector_only_mode": True},
        "task_type": {"task_type": "Base"},
        "instructions": {"instructions": "whisper softly"},
    }
    for field_name, payload in cases.items():
        err = adapter.validate(OpenAICreateSpeechRequest(input="x", **payload))
        assert err is not None and field_name in err, field_name


def test_prompt_frame_budget_is_checked_at_admission():
    """Over-long text must be a 400, not an exception inside forward."""
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    adapter = _stub_adapter()

    class _WordTokenizer:
        def encode(self, text):
            return list(range(len(text.split())))

    adapter._tokenizer = lambda: _WordTokenizer()

    long_err = adapter._prompt_frame_error(OpenAICreateSpeechRequest(input="word " * 100), None)
    assert long_err is not None and "max_sequence_length" in long_err

    short_err = adapter._prompt_frame_error(OpenAICreateSpeechRequest(input="two words"), None)
    assert short_err is None


def test_truncation_flag_reaches_collect():
    import torch

    adapter = _stub_adapter()
    collect: dict = {}
    adapter.collect_response_metadata({"audio_truncated": [True]}, collect)
    assert collect.get("audio_truncated") is True

    collect.clear()
    adapter.collect_response_metadata({"audio_truncated": torch.tensor([0])}, collect)
    assert "audio_truncated" not in collect


def test_request_key_unwraps_list_wrapped_ids():
    """State must key off the scalar id the engine uses for ``on_requests_finished``.

    ``global_request_id`` is list-wrapped by the engine; stringifying it directly
    produced ``"['speech-abc']"``, so cleanup looked for ``"speech-abc"``, missed,
    and leaked the generator plus its KV cache on every cancellation.
    """
    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _request_key

    assert _request_key({"req_id": "speech-abc"}) == "speech-abc"
    assert _request_key({"global_request_id": ["speech-abc"]}) == "speech-abc"
    assert _request_key({"global_request_id": "speech-abc"}) == "speech-abc"
    assert _request_key({"_omni_req_id": "speech-abc"}) == "speech-abc"
    assert "[" not in _request_key({"global_request_id": ["speech-abc"]})


def test_abort_closes_stream_generator():
    """Cancelling a request must run the generator's ``finally`` and drop state."""
    import torch

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import M5TTSForGeneration

    closed: list[bool] = []

    def gen():
        try:
            yield torch.zeros(1)
        finally:
            closed.append(True)

    model = M5TTSForGeneration.__new__(M5TTSForGeneration)
    torch.nn.Module.__init__(model)
    model._stream_gens = {"req-a": gen()}
    next(model._stream_gens["req-a"])

    model.on_requests_finished({"req-a"})

    assert model._stream_gens == {}
    assert closed == [True]


def test_reference_audio_matches_upstream_prepare_prompt():
    """The vendored clip must come out of preprocessing like upstream's.

    Upstream ``inference.py::prepare_prompt`` resamples, peak-normalises, cuts at
    >=150 ms gaps and pads each segment by 50 ms. Skipping it fed the codec a
    reference from a different distribution than training, which degrades clone
    similarity without any error. Numbers below were recomputed against the
    upstream implementation for this exact asset.
    """
    import soundfile as sf

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _prepare_reference_audio

    asset = Path(__file__).resolve().parents[3] / "assets" / "qwen3_tts" / "clone_2.wav"
    wav, sr = sf.read(str(asset), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    assert abs(len(wav) / sr - 8.08) < 0.02

    processed = _prepare_reference_audio(wav, sample_rate=sr, target_sample_rate=24000)

    assert processed.ndim == 1
    assert abs(len(processed) / 24000 - 5.86) < 0.05
    assert abs(float(abs(processed).max()) - 1.0) < 1e-6


def test_reference_audio_is_trimmed_and_normalized():
    """Synthetic case: leading/trailing silence goes away and peak hits 1.0."""
    import numpy as np

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _prepare_reference_audio

    sample_rate = 24000
    raw = np.zeros(sample_rate * 3, dtype=np.float32)
    raw[sample_rate : sample_rate * 2] = 0.25

    processed = _prepare_reference_audio(raw, sample_rate, sample_rate)

    assert len(processed) < len(raw) - sample_rate // 2
    assert abs(float(abs(processed).max()) - 1.0) < 1e-6


def test_silent_reference_audio_is_rejected():
    import numpy as np

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _prepare_reference_audio

    with pytest.raises(ValueError, match="non-silent"):
        _prepare_reference_audio(np.zeros(24000, dtype=np.float32), 24000, 24000)


def test_sampling_param_precedence():
    """Request sampling reaches the model from any of the three carriers.

    Offline callers put values straight on ``additional_information``; the
    serving layer puts first-class overrides on ``SamplingParams`` and request
    ``extra_params`` on ``SamplingParams.extra_args``. Reading only one of those
    silently ignored request temperature, top-k and seed -- reproduced by two
    ``seed=42`` requests returning different WAVs.
    """
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _sampling_param

    defaults = {"temperature": 0.9, "top_k": 10, "seed": None}
    params = SimpleNamespace(temperature=0.3, top_k=-1, seed=1234, extra_args={"top_k": 7})

    assert _sampling_param({}, "temperature", "temperature", 0.9) == 0.9
    assert _sampling_param({"sampling_params": params}, "temperature", "temperature", 0.9) == 0.3
    assert _sampling_param({"sampling_params": params}, "top_k", "top_k", 10) == 7
    assert _sampling_param({"sampling_params": params}, "seed", "seed", None) == 1234
    assert _sampling_param({"temperature": 0.5, "sampling_params": params}, "temperature", "temperature", 0.9) == 0.5
    assert _sampling_param({"seed": [99]}, "seed", "seed", None) == 99
    assert _sampling_param({}, "seed", "seed", None) is None
    assert set(defaults) == {"temperature", "top_k", "seed"}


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


def test_fused_top_k_sampler_matches_torch():
    """The fused threshold + Gumbel argmax must pick the same code as torch.

    The kernel removes the first index of the running maximum k times, so
    duplicates behave like ``torch.topk`` and the candidate set is identical.
    """
    import torch as _torch

    from vllm_omni.model_executor.models.m5_tts import m5_tts_fused as fused

    if not fused.fused_kernels_available("cuda") or not _torch.cuda.is_available():
        pytest.skip("Triton/CUDA unavailable")

    generator = _torch.Generator(device="cuda").manual_seed(0)
    n = 2051
    for _ in range(20):
        logits = _torch.randn(n, device="cuda", dtype=_torch.float32) * 3
        noise = _torch.randn(n, device="cuda", dtype=_torch.float32, generator=generator)
        for k in (1, 2, 10, 50, 64):
            got = fused.sample_top_k_gumbel(logits, noise, top_k=k)
            kth = _torch.topk(logits, k).values[-1]
            masked = _torch.where(logits < kth, _torch.full_like(logits, float("-inf")), logits + noise)
            assert int(got) == int(_torch.argmax(masked)), (k, int(got), int(_torch.argmax(masked)))

    ties = _torch.zeros(n, device="cuda")
    noise = _torch.randn(n, device="cuda", generator=generator)
    kth = _torch.topk(ties, 10).values[-1]
    masked = _torch.where(ties < kth, _torch.full_like(ties, float("-inf")), ties + noise)
    assert int(fused.sample_top_k_gumbel(ties, noise, top_k=10)) == int(_torch.argmax(masked))


def test_fused_kernels_match_the_torch_path():
    """The Triton kernels must reproduce the reference expressions on GPU.

    They accumulate in float32 where torch evaluates in bf16, so results agree to
    within a bf16 ulp rather than bit for bit; the CPU parity suite keeps the
    torch path, which is the bit-exact reference against transformers. This is the
    only place the fused kernels are exercised.
    """
    from vllm_omni.model_executor.models.m5_tts import m5_tts_fused as fused

    if not fused.fused_kernels_available("cuda"):
        pytest.skip("Triton/CUDA unavailable")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    torch.manual_seed(0)
    hidden, heads, head_dim = 512, 8, 64
    x = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16)

    normed = fused.rms_norm(x, weight, 1e-5)
    xf = x.float()
    ref = (weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(x.dtype)
    torch.testing.assert_close(normed, ref, rtol=1e-2, atol=1e-2)

    gate = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(fused.silu_mul(gate, up), torch.nn.functional.silu(gate) * up, rtol=1e-2, atol=1e-2)

    q = torch.randn(4, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(4, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(4, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    got = fused.apply_rope(q, cos, sin)
    half = head_dim // 2
    rotated = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    torch.testing.assert_close(got, q * cos + rotated * sin, rtol=1e-2, atol=1e-2)

    attn_out = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
    total, normed2 = fused.add_rms_norm(attn_out, x, weight, 1e-5)
    expected_total = x + attn_out
    torch.testing.assert_close(total, expected_total, rtol=1e-2, atol=1e-2)
    ef = expected_total.float()
    torch.testing.assert_close(
        normed2,
        (weight * ef * torch.rsqrt(ef.pow(2).mean(-1, keepdim=True) + 1e-5)).to(x.dtype),
        rtol=1e-2,
        atol=1e-2,
    )
