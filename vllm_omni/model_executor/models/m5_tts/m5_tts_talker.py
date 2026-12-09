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

All rows that are completing a frame in the same call share **one** depth decode
and **one** sampler launch; the backbone step is still per row because its KV
cache is per request.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .configuration_m5_tts import M5TTSConfig
from .m5_tts_network import M5TTSNetwork

logger = logging.getLogger(__name__)

_DEFAULT_TOP_K = 10
_DEFAULT_TEMPERATURE = 0.9


class _TalkerState:
    """Everything one request owns between two engine steps."""

    __slots__ = ("cache", "hidden", "codes", "n_frames", "rng")

    def __init__(self, cache) -> None:
        self.cache = cache
        self.hidden: torch.Tensor | None = None
        self.codes: torch.Tensor | None = None
        self.n_frames = 0
        self.rng: torch.Generator | None = None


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
        """Prefill a prompt block, or complete one frame per row and advance the backbone."""
        infos = runtime_additional_information or [{}]
        device = self.network.text_embeddings.weight.device
        n_cb = int(self.config.audio_num_codebooks)
        hidden_rows: list[torch.Tensor | None] = []
        frames: list[torch.Tensor | None] = []
        pending: list[tuple[int, _TalkerState, int, dict]] = []

        # The runner hands us one flattened token block for the whole step plus a
        # per-request count, not a rectangular [rows, tokens] tensor.
        flat = input_ids.reshape(-1).to(device)
        counts = kwargs.get("seq_token_counts")
        if counts is None:
            counts = [int(flat.numel()) // max(len(infos), 1)] * len(infos)
        offset = 0
        for index, info in enumerate(infos):
            req_id = str(info.get("req_id") or info.get("_omni_req_id") or index)
            state = self._state_for(req_id)
            count = int(counts[index]) if index < len(counts) else 1
            tokens = flat[offset : offset + count]
            offset += count
            if count != 1 or state.hidden is None:
                # A prefill block (or a chunk of one): extend the backbone and keep
                # the last hidden state as the frame's conditioning.
                hidden_rows.append(self._prefill(state, tokens))
                frames.append(None)
                continue
            hidden_rows.append(None)
            frames.append(None)
            pending.append((index, state, int(tokens[-1].item()), info))

        if pending:
            batched = self._complete_frames([item[1] for item in pending], [item[2] for item in pending], pending[0][3])
            for row, (index, state, _c0, _info) in enumerate(pending):
                frame = batched[row]
                frames[index] = frame
                hidden_rows[index] = self._advance_backbone(state, frame).unsqueeze(0)

        hidden = torch.cat([h for h in hidden_rows if h is not None], dim=0)
        codes = torch.stack(
            [f if f is not None else torch.zeros(n_cb, dtype=torch.long, device=device) for f in frames]
        )
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs={"codes": {"audio": codes}})

    def load_weights(self, weights):
        """Map the released checkpoint onto this module's ``network.*`` tensors.

        The checkpoint names its tensors ``backbone.*`` / ``decoder.*`` while they
        live under ``self.network``, so each entry is matched against this module's
        parameter names (and its bare form). The caller checks the returned set
        against ``self.named_parameters()``, which is why the prefixed names are
        what gets reported back.
        """
        params = dict(self.named_parameters())
        params.update(dict(self.named_buffers()))
        loaded: dict[str, torch.Tensor] = {}
        unmatched: set[str] = set()
        for name, tensor in weights:
            if name.startswith("tokenizer."):
                continue
            parts = name.split(".")
            candidates = [name, f"network.{name}"]
            candidates.extend(".".join(parts[index:]) for index in range(1, len(parts)))
            candidates.extend(f"network.{'.'.join(parts[index:])}" for index in range(1, len(parts)))
            key = next((candidate for candidate in candidates if candidate in params), None)
            if key is None:
                unmatched.add(name)
            else:
                loaded[key] = tensor
        if unmatched:
            logger.warning(
                "M5-TTS talker: %d checkpoint entries matched no parameter, e.g. %s",
                len(unmatched),
                sorted(unmatched)[:3],
            )
        self.network.load_state_dict({name[len("network.") :]: tensor for name, tensor in loaded.items()}, strict=False)
        # Rotary inverse frequencies and the codebook offset table are derived while
        # the modules are built, so no checkpoint carries them.
        derived = {name for name in params if name.split(".")[-1].startswith("_")}
        return set(loaded) | derived

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Part of vLLM's model protocol: text ids -> the backbone's embedding width."""
        return self.network.text_embeddings(input_ids)

    def compute_logits(self, hidden_states, sampling_metadata=None) -> torch.Tensor:
        """Codebook-0 logits for the next frame."""
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        # Codebook-0 logits are one tiny GEMM per step; running it in float32 keeps
        # the sampler's ties out of bf16 rounding and avoids a bf16 cuBLAS path that
        # fails on this shape.
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).float().contiguous()
        weight = self.network.codebook0_head.weight.float()
        return torch.nn.functional.linear(flat, weight)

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
        start = state.cache.length
        positions = torch.arange(start, start + n, device=device)
        hidden = self.network.backbone(embeds, state.cache, positions)
        # The runner expects one hidden row per input token and selects the rows it
        # needs with logits_indices; only the last row conditions the next frame.
        state.hidden = hidden[-1]
        return hidden

    def _sampling(self, info: dict) -> tuple[int, float]:
        raw_top_k = info.get("top_k")
        top_k = int(raw_top_k[0] if isinstance(raw_top_k, list) else raw_top_k or _DEFAULT_TOP_K)
        raw_temp = info.get("temperature")
        temperature = float(raw_temp[0] if isinstance(raw_temp, list) else raw_temp or _DEFAULT_TEMPERATURE)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive and finite, got {temperature}")
        return top_k, temperature

    def _noise_for(self, states: list[_TalkerState], info: dict, device: torch.device) -> torch.Tensor:
        """One Gumbel draw per row so each request keeps its own RNG stream."""
        n_cb = int(self.config.audio_num_codebooks)
        vocab = int(self.config.audio_vocab_size)
        seed = info.get("seed")
        seed = int(seed[0] if isinstance(seed, list) else seed) if seed is not None else None
        noise = torch.empty(len(states), n_cb, vocab, device=device, dtype=torch.float32)
        for row, state in enumerate(states):
            if seed is not None and state.rng is None:
                state.rng = torch.Generator(device=device)
                state.rng.manual_seed(seed + row)
            noise[row] = torch.randn(vocab, device=device, generator=state.rng)
        return noise

    def _complete_frames(self, states: list[_TalkerState], c0s: list[int], info: dict) -> torch.Tensor:
        """One batched depth decode for every row that completes a frame now."""
        device = states[0].hidden.device
        top_k, temperature = self._sampling(info)
        last_h = torch.stack([state.hidden for state in states])
        c0 = torch.tensor(c0s, dtype=torch.long, device=device)
        if len(states) == 1:
            # One request: keep the original single-row path so its numerics are
            # unchanged, and skip the batch kernel's setup cost.
            frames = self.network.decode_frame_depth(
                last_h[0], c0[0], top_k=top_k, temperature=temperature, generator=states[0].rng
            ).unsqueeze(0)
        else:
            noise = self._noise_for(states, info, device)
            frames = self.network.decode_frame_depth_batched(
                last_h, c0, top_k=top_k, temperature=temperature, noise=noise
            )
        frames = (frames - 1).clamp_(min=0, max=2047)
        for state, frame in zip(states, frames):
            state.codes = frame
            state.n_frames += 1
        return frames

    def _advance_backbone(self, state: _TalkerState, frame: torch.Tensor) -> torch.Tensor:
        """Embed one frame and step the backbone; per row, its cache is per request."""
        device = frame.device
        n_cb = int(self.config.audio_num_codebooks)
        inputs = (frame + 1).unsqueeze(0)
        audio_mask = torch.ones(1, n_cb, dtype=torch.bool, device=device)
        embeds = self.network.embed_frames(
            inputs,
            audio_mask,
            torch.zeros(1, dtype=torch.long, device=device),
            torch.zeros(1, dtype=torch.bool, device=device),
        )
        hidden = self.network.backbone(embeds, state.cache, torch.tensor([state.cache.length], device=device))[-1]
        state.hidden = hidden
        return hidden
