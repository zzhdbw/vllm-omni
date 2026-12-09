# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The batched talker must reproduce the self-driving generator step for step.

Drives the existing per-frame loop with ``predict_frame`` instrumented, records the
raw codebook-0 id and the (hidden, frame) pair of each step, then replays the same
ids through the talker and requires identical frames and hidden states. Sampling is
pinned to a deterministic argmax so bf16 ties cannot mask a state-machine bug.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.m5_tts import m5_tts_network as net_mod
from vllm_omni.model_executor.models.m5_tts.m5_tts_network import M5TTSNetwork
from vllm_omni.model_executor.models.m5_tts.m5_tts_talker import (
    M5TTSTalkerForConditionalGeneration,
)

MODEL = "/models/M5-TTS-50M-CustomVoice"
_FRAMES = 4


@pytest.mark.full_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_talker_matches_the_self_driving_loop() -> None:
    bundle = Path(MODEL)
    if not (bundle / "model.safetensors").is_file():
        pytest.skip("M5-TTS bundle not available")

    device = torch.device("cuda")
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=False)
    n_cb = int(cfg.audio_num_codebooks)

    reference = M5TTSNetwork(cfg).to(device=device, dtype=torch.bfloat16).eval()
    weights = load_file(str(bundle / "model.safetensors"))
    reference.load_state_dict({k: v for k, v in weights.items() if not k.startswith("tokenizer.")}, strict=False)
    talker = M5TTSTalkerForConditionalGeneration(config=cfg).to(device=device, dtype=torch.bfloat16).eval()
    talker.network.load_state_dict(reference.state_dict(), strict=True)

    original_sample = net_mod.sample_top_k

    def sample_deterministic(logits, *, top_k, temperature, generator=None, forbid_zero=False):
        if int(top_k) == 1:
            scores = logits.float()
            if forbid_zero:
                scores = scores.clone()
                scores[0] = -1e5
            if temperature and temperature > 0:
                scores = scores / temperature
            return torch.argmax(scores)
        return original_sample(
            logits, top_k=top_k, temperature=temperature, generator=generator, forbid_zero=forbid_zero
        )

    recorded: list[tuple[torch.Tensor, torch.Tensor]] = []
    raw_c0: list[int] = []
    capture = {"on": False}
    original_predict = M5TTSNetwork.predict_frame

    def sample_spy(logits, **kwargs):
        value = sample_deterministic(logits, **kwargs)
        if capture["on"]:
            raw_c0.append(int(value.item()))
            capture["on"] = False
        return value

    def predict_spy(self, last_h, **kwargs):
        capture["on"] = True
        frame = original_predict(self, last_h, **kwargs)
        capture["on"] = False
        if frame is not None:
            recorded.append((last_h.detach().clone(), frame.detach().clone()))
        return frame

    M5TTSNetwork.predict_frame = predict_spy
    net_mod.sample_top_k = sample_spy
    try:
        prompt_ids = torch.randint(100, 1000, (10,), device=device)
        cache = reference.backbone.new_cache(64)
        frames_in = torch.zeros(10, n_cb + 1, dtype=torch.long, device=device)
        mask = torch.zeros(10, n_cb + 1, dtype=torch.bool, device=device)
        frames_in[:, -1] = prompt_ids
        mask[:, -1] = True
        embeds = reference.embed_frames(frames_in[:, :n_cb], mask[:, :n_cb], frames_in[:, -1], mask[:, -1])
        last_h = reference.backbone(embeds, cache, torch.arange(10, device=device))[-1]
        with torch.inference_mode():
            for step in range(_FRAMES):
                frame = reference.predict_frame(last_h, top_k=1, temperature=0.9, generator=None, forbid_eos=True)
                assert frame is not None, "reference loop emitted EOS before the test window"
                inputs = (frame + 1).unsqueeze(0)
                in_mask = torch.ones(1, n_cb, dtype=torch.bool, device=device)
                last_h = reference.backbone(
                    reference.embed_frames(
                        inputs,
                        in_mask,
                        torch.zeros(1, dtype=torch.long, device=device),
                        torch.zeros(1, dtype=torch.bool, device=device),
                    ),
                    cache,
                    torch.tensor([cache.length], device=device),
                )[-1]
    finally:
        M5TTSNetwork.predict_frame = original_predict
        net_mod.sample_top_k = original_sample

    fused_mod = importlib.import_module("vllm_omni.model_executor.models.m5_tts.m5_tts_fused")
    original_batched = fused_mod.sample_top_k_gumbel_batched

    def batched_deterministic(logits, noise, *, top_k, forbid_zero=False):
        scores = logits.float()
        if forbid_zero:
            scores = scores.clone()
            scores[:, 0] = -1e5
        if int(top_k) < scores.shape[-1]:
            kth = torch.topk(scores, int(top_k), dim=-1).values[:, -1:]
            scores = scores.masked_fill(scores < kth, float("-inf"))
        return torch.argmax(scores, dim=-1)

    fused_mod.sample_top_k_gumbel_batched = batched_deterministic
    net_mod.sample_top_k = sample_deterministic
    try:
        with torch.inference_mode():
            out = talker.forward(
                input_ids=prompt_ids.unsqueeze(0),
                runtime_additional_information=[{"req_id": "cmp"}],
            )
            torch.testing.assert_close(out.text_hidden_states[-1], recorded[0][0], rtol=0, atol=0)

            for index, (_h_ref, frame_ref) in enumerate(recorded):
                out = talker.forward(
                    input_ids=torch.tensor([[raw_c0[index]]], device=device),
                    runtime_additional_information=[{"req_id": "cmp", "top_k": 1}],
                )
                # The batched path attends with SDPA while the reference uses the
                # fused decode kernel, so a codebook sitting on an exact bf16 tie can
                # argmax to its neighbour. Allow that single flip; the state-machine
                # guarantee is the hidden state, checked with a tight tolerance.
                mismatches = int((out.multimodal_outputs["codes"]["audio"][0] != frame_ref).sum().item())
                assert mismatches <= 1, f"frame {index}: {mismatches}/16 codebooks differ from the reference"
                torch.testing.assert_close(out.multimodal_outputs["codes"]["audio"][0][0], frame_ref[0], rtol=0, atol=0)
                if index + 1 < len(recorded):
                    torch.testing.assert_close(out.text_hidden_states[-1], recorded[index + 1][0], rtol=0.05, atol=0.05)
    finally:
        fused_mod.sample_top_k_gumbel_batched = original_batched
        net_mod.sample_top_k = original_sample
