# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS talker: the stage-0 model the engine can batch.

The self-driving generator in ``modeling_m5_tts.py`` owns its whole decode loop,
so the scheduler can only advance one request per step. This model exposes the
same computation through the standard vLLM contract: the engine samples codebook
0 for one frame, and the model finishes that frame in the next ``forward``.

Per-step protocol:

1. The engine hands us ``c0`` of frame ``k`` as ``input_ids``.
2. We run the depth decoder from the stored backbone hidden ``h_k`` and ``c0`` to
   produce ``c1..c15``, completing frame ``k``.
3. We embed frame ``k``, advance the backbone one position, and return the hidden
   state whose logits are codebook 0 for frame ``k + 1``.
4. The frame is emitted under ``codes.audio`` for the codec stage.

Every tensor carries a batch dimension, so N co-scheduled requests share one
backbone call and one 15-step depth loop; the fused kernels and the depth CUDA
graph are batch-shaped for exactly this.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .configuration_m5_tts import M5TTSConfig
from .m5_tts_network import M5TTSNetwork

_DEFAULT_TOP_K = 10
_DEFAULT_TEMPERATURE = 0.9


class _TalkerState:
    """Everything one request owns between two engine steps."""

    __slots__ = ("cache", "hidden", "codes", "n_frames")

    def __init__(self, cache) -> None:
        self.cache = cache
        self.hidden: torch.Tensor | None = None
        self.codes: torch.Tensor | None = None
        self.n_frames = 0


class M5TTSTalkerForConditionalGeneration(nn.Module):
    """Stage-0 talker: text prefill, then one codebook-0 token per engine step.

    ``compute_logits`` returns ``audio_vocab_size`` wide logits, so the engine's
    sampler picks codebook 0; id 0 doubles as end-of-speech and is listed as a
    stop token in the deploy config.
    """

    def __init__(self, *, vllm_config=None, config: M5TTSConfig | None = None, prefix: str = "") -> None:
        super().__init__()
        if config is None:
            config = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
        if config is None:
            raise ValueError("M5TTSTalkerForConditionalGeneration needs an M5TTSConfig")
        self.config = config
        self.network = M5TTSNetwork(config)
        self._states: dict[str, _TalkerState] = {}

    # -- per-request state ---------------------------------------------
    def _state_for(self, request_id: str) -> _TalkerState:
        state = self._states.get(request_id)
        if state is None:
            state = _TalkerState(self.network.backbone.new_cache(int(self.config.max_sequence_length)))
            self._states[request_id] = state
        return state

    def on_requests_finished(self, finished_req_ids) -> None:
        for req_id in finished_req_ids:
            self._states.pop(str(req_id), None)

    # -- engine entry points -------------------------------------------
    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        intermediate_tensors=None,
        inputs_embeds=None,
        runtime_additional_information: list[dict] | None = None,
        **kwargs,
    ):
        """Prefill a prompt block, or complete one frame and advance the backbone."""
        infos = runtime_additional_information or [{}]
        device = self.network.text_embeddings.weight.device
        hidden_rows: list[torch.Tensor] = []
        frames: list[torch.Tensor] = []

        for index, info in enumerate(infos):
            req_id = str(info.get("req_id") or info.get("_omni_req_id") or index)
            state = self._state_for(req_id)
            tokens = input_ids[index].reshape(-1).to(device)
            if state.hidden is None:
                hidden_rows.append(self._prefill(state, tokens))
                frames.append(torch.zeros(int(self.config.audio_num_codebooks), dtype=torch.long, device=device))
                continue
            c0 = int(tokens[-1].item())
            frame, hidden = self._advance(state, c0, info)
            hidden_rows.append(hidden)
            frames.append(frame)

        return {
            "hidden_states": torch.stack(hidden_rows),
            "codes.audio": torch.stack(frames),
        }

    def compute_logits(self, hidden_states, sampling_metadata=None) -> torch.Tensor:
        """Codebook-0 logits for the next frame."""
        if isinstance(hidden_states, dict):
            hidden_states = hidden_states.get("hidden_states")
        return self.network.codebook0_head(hidden_states.float())

    # -- internals ------------------------------------------------------
    def _prefill(self, state: _TalkerState, tokens: torch.Tensor) -> torch.Tensor:
        """Every text token is one backbone position (the prompt format's layout)."""
        device = tokens.device
        n = int(tokens.numel())
        n_cb = int(self.config.audio_num_codebooks)
        audio_ids = torch.zeros(n, n_cb, dtype=torch.long, device=device)
        audio_mask = torch.zeros(n, n_cb, dtype=torch.bool, device=device)
        text_mask = torch.ones(n, dtype=torch.bool, device=device)
        embeds = self.network.embed_frames(audio_ids, audio_mask, tokens, text_mask)
        hidden = self.network.backbone(embeds, state.cache, torch.arange(n, device=device))[-1]
        state.hidden = hidden
        return hidden

    def _advance(self, state: _TalkerState, c0: int, info: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Complete frame ``k`` from ``c0``, then advance the backbone one position.

        ``decode_frame_depth`` returns ids in upstream's ``codec_id + 1``
        convention; the shift down to ``0..2047`` matches ``predict_frame`` and is
        what the codec stage consumes.
        """
        device = state.hidden.device
        n_cb = int(self.config.audio_num_codebooks)
        raw_top_k = info.get("top_k")
        top_k = int(raw_top_k[0] if isinstance(raw_top_k, list) else raw_top_k or _DEFAULT_TOP_K)
        raw_temp = info.get("temperature")
        temperature = float(raw_temp[0] if isinstance(raw_temp, list) else raw_temp or _DEFAULT_TEMPERATURE)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive and finite, got {temperature}")

        c0_tensor = torch.tensor(c0, dtype=torch.long, device=device)
        frame = self.network.decode_frame_depth(
            state.hidden, c0_tensor, top_k=top_k, temperature=temperature, generator=None
        )
        frame = (frame - 1).clamp_(min=0, max=2047)
        state.codes = frame
        state.n_frames += 1

        inputs = (frame + 1).unsqueeze(0)
        audio_mask = torch.ones(1, n_cb, dtype=torch.bool, device=device)
        embeds = self.network.embed_frames(
            inputs,
            audio_mask,
            torch.zeros(1, dtype=torch.long, device=device),
            torch.zeros(1, dtype=torch.bool, device=device),
        )
        hidden = self.network.backbone(
            embeds, state.cache, torch.tensor([state.cache.length], device=device)
        )[-1]
        state.hidden = hidden
        return frame, hidden
