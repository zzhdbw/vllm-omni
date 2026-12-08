# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parity of the vendored M5-TTS stacks against transformers' LlamaModel.

The M5 backbone and depth decoder are plain LLaMA layers. vllm-omni
re-implements them (``m5_tts_llm.py``) instead of relying on a transformers
``LlamaDecoderLayer`` signature that has churned across releases. That decision
is only safe if the re-implementation is numerically identical, so this test
loads the **real released checkpoint** into both and compares hidden states.

A mismatch here does not crash anything -- it degrades prosody and
intelligibility -- so an exact-equality assertion is the right bar.

Needs the real weights (~600 MB) and is therefore L4. Set
``M5_TTS_LM_REPO`` to a local converted bundle to run offline.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import M5TTSConfig
from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork

pytestmark = [pytest.mark.full_model, pytest.mark.tts]

LM_REPO = os.environ.get("M5_TTS_LM_REPO", "ASLP-lab/M5-TTS-50M-CustomVoice")
_REF_MAX_POS = 4096


def _load_state_dict(repo: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    root = Path(repo).expanduser()
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id=repo, allow_patterns=["*.safetensors"]))
    return load_file(str(root / "model.safetensors"), device="cpu")


def _reference_llama(spec, state_dict: dict[str, torch.Tensor], prefix: str):
    """Build a stock transformers LlamaModel from the M5-prefixed weights.

    Only the unused token embedding and derived rotary buffers may stay absent
    after the load. ``_REF_MAX_POS`` exceeds the checkpoint's rope original max
    (2048 with factor 32) because torch's LlamaModel requires
    ``orig_max < max_position_embeddings``.
    """
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        vocab_size=8,
        hidden_size=spec.hidden_size,
        num_attention_heads=spec.num_heads,
        num_key_value_heads=spec.num_kv_heads,
        intermediate_size=spec.intermediate_size,
        num_hidden_layers=spec.num_layers,
        rms_norm_eps=spec.rms_norm_eps,
        rope_theta=spec.rope_theta,
        max_position_embeddings=_REF_MAX_POS,
        rope_scaling={
            "rope_type": "llama3",
            "factor": spec.rope_scale_factor,
            "low_freq_factor": spec.rope_low_freq_factor,
            "high_freq_factor": spec.rope_high_freq_factor,
            "original_max_position_embeddings": spec.rope_original_max_position,
        },
        attention_bias=False,
        mlp_bias=False,
    )
    model = LlamaModel(config).float().eval()
    mapped = {
        key[len(prefix) + 1 :]: value.float() for key, value in state_dict.items() if key.startswith(prefix + ".")
    }
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not unexpected, f"unexpected keys under {prefix}.{sorted(unexpected)[:5]}"
    assert all("rotary" in name or "inv_freq" in name or name == "embed_tokens.weight" for name in missing), sorted(
        missing
    )[:5]
    return model


@pytest.fixture(scope="module")
def m5_state() -> dict[str, torch.Tensor]:
    return _load_state_dict(LM_REPO)


@pytest.fixture(scope="module")
def m5_config(m5_state) -> M5TTSConfig:
    return M5TTSConfig(
        backbone_flavor="llama-30M",
        decoder_flavor="llama-20M",
        text_vocab_size=int(m5_state["text_embeddings.weight"].shape[0]),
        audio_vocab_size=2051,
        audio_num_codebooks=16,
    )


@pytest.fixture(scope="module")
def m5_network(m5_state, m5_config) -> M5TTSNetwork:
    network = M5TTSNetwork(m5_config).float()
    network.load_state_dict({k: v.float() for k, v in m5_state.items()}, strict=True)
    return network.eval()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_checkpoint_param_count(m5_state) -> None:
    """Released weights are 149.85M once the embedding tables are counted."""
    assert sum(t.numel() for t in m5_state.values()) == 149_850_112


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("stack", ["backbone", "decoder"])
def test_stack_matches_reference_llama(m5_network: M5TTSNetwork, m5_state, m5_config, stack: str) -> None:
    """Hidden states must be bit-identical to transformers' LlamaModel."""
    spec = m5_config.backbone_spec if stack == "backbone" else m5_config.decoder_spec
    torch.manual_seed(0)
    seq = 24
    x = torch.randn(seq, spec.hidden_size)

    reference = _reference_llama(spec, m5_state, stack)
    mine_stack = getattr(m5_network, stack)
    with torch.inference_mode():
        mine = mine_stack(x, mine_stack.new_cache(seq + 1), torch.arange(seq))
        reference_out = reference(inputs_embeds=x.unsqueeze(0)).last_hidden_state.squeeze(0)

    torch.testing.assert_close(mine, reference_out, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_frame_embedding_matches_upstream_formula(m5_network: M5TTSNetwork, m5_config) -> None:
    """Masked audio+text sum must match ``CSM._embed_tokens`` exactly."""
    torch.manual_seed(0)
    seq = 16
    audio_vocab = m5_config.audio_vocab_size
    n_cb = m5_config.audio_num_codebooks
    audio = torch.randint(0, audio_vocab - 2, (seq, n_cb))
    audio_mask = torch.ones(seq, n_cb, dtype=torch.bool)
    audio_mask[3] = False  # exercise the padding path
    text = torch.randint(0, m5_config.text_vocab_size, (seq,))
    text_mask = torch.ones(seq, dtype=torch.bool)

    with torch.inference_mode():
        mine = m5_network.embed_frames(audio, audio_mask, text, text_mask)
        offsets = torch.arange(n_cb) * audio_vocab
        audio_embeds = m5_network.audio_embeddings(audio + offsets)
        text_embeds = m5_network.text_embeddings(text).unsqueeze(1)
        combined = torch.cat([audio_embeds, text_embeds], dim=1)
        masks = torch.cat([audio_mask.unsqueeze(-1), text_mask.view(seq, 1, 1)], dim=1)
        reference = (combined * masks).sum(dim=1)

    torch.testing.assert_close(mine, reference, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_depth_decoder_emits_all_codebooks(m5_network: M5TTSNetwork, m5_config) -> None:
    last_h = torch.randn(m5_config.backbone_spec.hidden_size)
    with torch.inference_mode():
        codes = m5_network.decode_frame_depth(last_h, torch.tensor(500), top_k=1, temperature=1.0, generator=None)
    assert codes.shape == (m5_config.audio_num_codebooks,)
    assert int(codes.min()) >= 0
    assert int(codes.max()) <= 2047
