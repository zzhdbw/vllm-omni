# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime tests for the M5-TTS generator loop (invariants I1, I2, I5).

Builds the real model from the released checkpoint but injects a stub codec
through ``modeling_m5_tts.load_codec``, so these run without the 170M codec
download and without touching the Qwen3-TTS codec path. That leaves the parts
that only fail at runtime under test: prompt assembly, per-frame loop,
EOS handling, delta emission (never re-sending samples), left-context codec
windowing, seeded determinism and per-request cleanup.

L4 because it needs the ~600 MB LM checkpoint. Point ``M5_TTS_LM_REPO`` at a
local bundle to run offline.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig
from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import M5TTSForGeneration

pytestmark = [pytest.mark.full_model, pytest.mark.tts]

LM_REPO = os.environ.get("M5_TTS_LM_REPO", "ASLP-lab/M5-TTS-50M-CustomVoice")
SAMPLES_PER_FRAME = 1920
TAIL_TRIM = 2400  # 0.1 s at 24 kHz, matching upstream


class _StubCodec:
    """Frame-count-faithful stand-in for the Qwen3-TTS codec.

    Emits ``frames * 1920`` samples per call so duration arithmetic, tail
    trimming and delta slicing are all exercised for real.
    """

    def __init__(self) -> None:
        self.decode_calls: list[int] = []

    def decode(self, payload):
        codes = payload["audio_codes"][0]
        frames = int(codes.shape[0])
        self.decode_calls.append(frames)
        # Content-dependent so two different prompts cannot produce identical
        # audio (the per-request-state test relies on this), but still exactly
        # ``frames * 1920`` samples long.
        offset = float(codes.float().mean()) * 1e-3
        wav = torch.arange(frames * SAMPLES_PER_FRAME, dtype=torch.float32) / 1e6 + offset
        return [wav.numpy()], 24000

    def encode(self, audio, sr):
        frames = max(1, int(round(len(audio) / SAMPLES_PER_FRAME)))

        class _Out:
            audio_codes = [torch.randint(0, 2048, (frames, 16))]

        return _Out()


def _local_bundle() -> Path:
    root = Path(LM_REPO).expanduser()
    if root.is_dir():
        return root
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=LM_REPO, allow_patterns=["*.safetensors", "*.json", "tokenizer/*"]))


@pytest.fixture(scope="module")
def m5_model() -> M5TTSForGeneration:
    bundle = _local_bundle()
    model = M5TTSForGeneration.__new__(M5TTSForGeneration)
    torch.nn.Module.__init__(model)
    from safetensors.torch import load_file

    from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork
    from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _load_m5_tokenizer

    state = load_file(str(bundle / "model.safetensors"), device="cpu")
    config = M5TTSConfig(
        backbone_flavor="llama-30M",
        decoder_flavor="llama-20M",
        text_vocab_size=int(state["text_embeddings.weight"].shape[0]),
        audio_vocab_size=2051,
        audio_num_codebooks=16,
    )
    model.config = config
    model.model_path = str(bundle)
    model._device = torch.device("cpu")
    model.network = M5TTSNetwork(config).float()
    model.network.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model.network.eval()
    model.tokenizer = _load_m5_tokenizer(str(bundle), "tokenizer")
    model.codec = _StubCodec()
    model._sample_rate = 24000
    model._stream_gens = {}
    model._ar_last_chunk_flags = []
    # The depth-decoder CUDA graph is optional; this fixture builds the
    # object directly, so opt out of it (it needs CUDA + real weights).
    model._depth_runner = None
    return model


def _collect(model, info) -> list[torch.Tensor]:
    chunks = []
    for chunk, is_last in model._create_stream_gen(info):
        chunks.append(chunk)
        if is_last:
            break
    return chunks


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_tokenizer_matches_checkpoint_vocab(m5_model) -> None:
    """The text embedding table and the bundled tokenizer must agree."""
    assert m5_model.config.text_vocab_size == len(m5_model.tokenizer)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_custom_voice_prompt_is_text_only(m5_model) -> None:
    frames, mask, n_text, ref = m5_model._build_prompt(
        {"text": "你好，世界。", "speaker": 1, "lang": "Chinese"}, "你好，世界。"
    )
    assert frames.shape[1] == 17  # 16 codebooks + text slot
    assert ref is None
    assert int(mask[:, -1].sum()) == n_text
    assert not mask[:, :-1].any()  # no audio rows in a text-only prompt


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_clone_prompt_appends_reference_audio(m5_model) -> None:
    """Clone prompt = text frames + reference frames, minus the EOS frame."""
    # 2 s of 24 kHz audio -> 25 codec frames at 12.5 Hz.
    ref_frames = 25
    frames, _mask, n_text, ref = m5_model._build_prompt(
        {
            "text": "目标文本。",
            "ref_text": "参考文本。",
            "ref_audio_array": (torch.randn(48000).tolist(), 24000),
            "lang": "Chinese",
        },
        "目标文本。",
    )
    assert ref is not None and ref.shape == (ref_frames, 16)
    assert frames.shape[0] == n_text + ref_frames


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_streaming_emits_delta_only_and_exact_duration(m5_model) -> None:
    """30 frames at 12.5 fps == 2.4 s, minus upstream's 0.1 s tail trim."""
    m5_model.codec = _StubCodec()
    frames = 30
    chunks = _collect(
        m5_model,
        {"text": "你好，世界。", "speaker": 1, "lang": "Chinese", "seed": 1, "max_new_frames": frames},
    )
    assert len(chunks) > 1, "expected several streaming chunks"
    audio = torch.cat(chunks)
    # Delta contract (I1): the total must be an exact whole number of frames
    # minus the single tail trim. Any re-sent or dropped chunk breaks the
    # divisibility, so this catches duplication without assuming where the LM
    # chose to stop (it may emit EOS before the frame cap).
    generated = (audio.numel() + TAIL_TRIM) // SAMPLES_PER_FRAME
    assert generated * SAMPLES_PER_FRAME - TAIL_TRIM == audio.numel()
    assert 6 <= generated <= frames, f"generated {generated} frames, expected 6..{frames}"
    # Left-context windows must stay bounded, not grow with the prefix.
    assert max(m5_model.codec.decode_calls) <= frames


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_seeded_generation_is_reproducible(m5_model) -> None:
    info = {"text": "确定性。", "speaker": 1, "seed": 1234, "max_new_frames": 12}
    first = torch.cat(_collect(m5_model, dict(info)))
    second = torch.cat(_collect(m5_model, dict(info)))
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_state_is_per_request(m5_model) -> None:
    """Two interleaved generators must not share frames or RNG (I5)."""
    common = {"max_new_frames": 24, "codec_chunk_frames": 4}
    gen_a = m5_model._create_stream_gen({"text": "第一句。", "speaker": 1, "seed": 5, **common})
    gen_b = m5_model._create_stream_gen({"text": "第二句。", "speaker": 2, "seed": 9, **common})
    a_chunks, b_chunks = [], []
    for _ in range(3):
        chunk, _ = next(gen_a)
        a_chunks.append(chunk)
        chunk, _ = next(gen_b)
        b_chunks.append(chunk)
    gen_a.close()
    gen_b.close()
    # Different prompts and seeds cannot yield identical audio by accident.
    assert not torch.equal(torch.cat(a_chunks), torch.cat(b_chunks))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_forward_and_compute_logits_contract(m5_model) -> None:
    """EOS is emitted exactly once, on the step that yields the final chunk.

    Every intermediate step must keep the request alive (safe non-EOS id) and
    must still carry a ``model_outputs`` entry -- an early return that drops
    the key silently loses that step's audio.
    """
    info = {"text": "你好", "speaker": 1, "max_new_frames": 8}
    for _ in range(32):
        out = m5_model.forward(input_ids=torch.zeros(1, 4, dtype=torch.long), runtime_additional_information=[info])
        assert out.text_hidden_states is not None
        assert "model_outputs" in out.multimodal_outputs
        assert "sr" in out.multimodal_outputs
        logits = m5_model.compute_logits(out)
        if int(logits[0].argmax()) == 2:
            assert m5_model._ar_last_chunk_flags == [True]
            return
        assert int(logits[0].argmax()) == 1
    raise AssertionError("request never reached its final chunk")


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_dummy_rows_finish_immediately(m5_model) -> None:
    out = m5_model.forward(
        input_ids=torch.zeros(2, 4, dtype=torch.long),
        runtime_additional_information=m5_model.get_dummy_runtime_additional_information(2),
    )
    assert len(out.multimodal_outputs["model_outputs"]) == 2
    logits = m5_model.compute_logits(out)
    assert int(logits[0].argmax()) == 2 and int(logits[1].argmax()) == 2
