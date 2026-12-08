# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS single-stage AR model for vLLM-Omni.

Why single-stage: M5's AR LM and its speech codec are two checkpoints but one
inseparable *loop*. A frame is only audible after the depth decoder finishes
all 16 codebooks, and the codec decodes frames causally at 12.5 fps. Running
the whole loop inside one AR worker (the MOSS-TTS-Nano pattern) keeps the
LM at ~50M parameters -- tiny next to the 170M codec -- so a paged-attention
talker stage would add machinery without moving the bottleneck.

Streaming contract (invariant I1): ``forward()`` emits **delta** audio only.
``_create_stream_gen`` yields ``(new_samples, is_last)`` and never re-sends a
sample it already emitted. Internally the codec is re-run on a bounded
left-context window per chunk, so cost stays linear rather than quadratic.

Per-request state (invariant I5) lives in ``self._stream_gens`` keyed by the
engine's ``global_request_id``: KV caches, generated frames, RNG and the
not-yet-emitted tail are all per request. Nothing is shared across requests,
so ``max_num_seqs > 1`` is safe.

The codec itself is Qwen3-TTS's 12 Hz tokenizer (the M5 checkpoint declares
``model_type = "qwen3_tts_tokenizer_12hz"``), so encode/decode go through the
existing ``qwen3_tts`` implementation instead of a second vendored codec.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms import current_omni_platform

from .conditioning import encode_conditioned_text, install_control_tokens
from .configuration_m5_tts import M5TTSConfig
from .m5_tts_network import M5TTSNetwork

logger = init_logger(__name__)

#: Upstream ``Generator.generate`` defaults (``inference.py``).
_DEFAULT_TEMPERATURE = 0.9
_DEFAULT_TOP_K = 10
#: Frames whose codebook-0 EOS is suppressed, so a hesitant opening cannot
#: truncate the utterance to nothing (upstream ``min_tokens``).
_MIN_FRAMES_BEFORE_EOS = 6
#: 40 s of audio, matching upstream ``max_audio_length_ms`` default.
_DEFAULT_MAX_NEW_FRAMES = 500
#: Frames decoded per codec call. 8 frames = 640 ms: long enough that codec
#: overhead stays amortised, short enough that time-to-first-audio is ~0.6 s.
_DEFAULT_CODEC_CHUNK_FRAMES = 8
#: Frames of left context re-decoded with each chunk. The codec transformer is
#: slid over 72 frames; 32 keeps chunk boundaries inaudible at a fraction of
#: the cost of a full-prefix re-decode.
_DEFAULT_CODEC_LEFT_CONTEXT_FRAMES = 32
#: Upstream discards the final 0.1 s, which the EOS frame decodes into.
_TAIL_TRIM_SECONDS = 0.1


def _pick(info: dict, key: str, default):
    """Extract a scalar from an ``additional_information`` dict (list or plain)."""
    val = info.get(key, default)
    if isinstance(val, (list, tuple)) and len(val) > 0:
        return val[0]
    return val if val is not None else default


def _load_safetensors_state(path: str) -> dict[str, torch.Tensor]:
    """Load ``model.safetensors`` (or shards) from a local directory or repo id."""
    from safetensors.torch import load_file

    root = Path(path).expanduser()
    if not root.is_dir():
        from vllm_omni.transformers_utils.repo_utils import hf_api

        root = Path(
            hf_api().snapshot_download(repo_id=str(path), allow_patterns=["*.safetensors", "*.json", "tokenizer/*"])
        )
    single = root / "model.safetensors"
    if single.is_file():
        return load_file(str(single), device="cpu")
    shards = sorted(root.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors weights found under {root}")
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(str(shard), device="cpu"))
    return state


def _load_m5_tokenizer(model_path: str, subdir: str):
    """Load the bundled Llama-3 BPE tokenizer and install the 8 control markers."""
    from transformers import AutoTokenizer

    root = Path(model_path).expanduser()
    tokenizer_dir = root / subdir if root.is_dir() else None
    if tokenizer_dir is not None and not (tokenizer_dir / "tokenizer_config.json").is_file():
        tokenizer_dir = root
    source = str(tokenizer_dir) if tokenizer_dir is not None else str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=tokenizer_dir is not None)
    return install_control_tokens(tokenizer)


def normalize_text(text: str, *, lang: str | None = None, accent: str | None = None) -> str:
    """WeTextProcessing TN when available; pass-through otherwise.

    Imported lazily so a missing optional ``pynini`` build cannot break model
    construction -- it only costs normalisation quality (digits read literally).
    """
    if not text or not text.strip():
        return text
    language = (lang or "").strip().lower()
    language = {"chinese": "zh", "english": "en"}.get(language, language)
    if language not in {"zh", "en"}:
        return text
    try:
        if language == "zh":
            from tn.chinese.normalizer import Normalizer

            normalizer = Normalizer(remove_interjections=False, remove_erhua=False, remove_puncts=False)
        else:
            from tn.english.normalizer import Normalizer

            normalizer = Normalizer()
    except Exception:  # optional dependency: WeTextProcessing/pynini build missing
        logger.warning_once("M5-TTS: WeTextProcessing unavailable; skipping text normalisation")
        return text
    try:
        return normalizer.normalize(text)
    except Exception:  # TN crashed on this input; raw text is always safe
        logger.warning_once("M5-TTS: text normalisation failed; using raw text")
        return text


#: ``ASLP-lab/M5-TTS-Audio-Tokenizer`` was exported from the reference
#: implementation, whose module tree is one level shallower than the one
#: ``transformers``' ``MimiModel`` wrapper builds. Without this remap the
#: **entire conv encoder** loads as freshly-initialised weights: decoding still
#: works (the decoder keys line up), so the breakage is invisible until voice
#: cloning emits noise from garbage reference codes.
#:
#: Verified against the released checkpoint: 125 of 496 tensors are affected
#: and the remap leaves 0 missing / 0 unexpected.
_ENCODER_KEY_REMAP: tuple[tuple[str, str], ...] = (
    ("encoder.encoder.layers.", "encoder.encoder.encoder_seanet.layers."),
    ("encoder.encoder_transformer.", "encoder.encoder.encoder_transformer."),
    ("encoder.downsample.", "encoder.encoder.downsample."),
)


def _remap_codec_encoder_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        for old, new in _ENCODER_KEY_REMAP:
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        out[key] = value
    return out


def _repair_codec_encoder(codec: Any, codec_path: str) -> int:
    """Load the encoder weights that the default key mapping misses.

    Returns the number of tensors written. Raises if anything under
    ``encoder.`` remains uninitialised afterwards -- silently random encoder
    weights corrupt every clone request, so failing loudly is the only safe
    option.
    """
    from safetensors.torch import load_file

    root = Path(codec_path).expanduser()
    if not root.is_dir():
        from vllm_omni.transformers_utils.repo_utils import hf_api

        root = Path(hf_api().snapshot_download(repo_id=str(codec_path), allow_patterns=["*.safetensors"]))
    weight_file = root / "model.safetensors"
    if not weight_file.is_file():
        logger.warning("M5-TTS: no model.safetensors under %s; skipping encoder key repair", root)
        return 0

    state = _remap_codec_encoder_keys(load_file(str(weight_file), device="cpu"))
    model_state = codec.model.state_dict()
    patch = {k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape}
    missing, _unexpected = codec.model.load_state_dict(patch, strict=False)
    remaining = [name for name in missing if name.startswith("encoder.")]
    if remaining:
        raise RuntimeError(
            "M5-TTS codec encoder is incomplete after key repair: "
            f"{len(remaining)} tensors uninitialised (e.g. {remaining[:3]}). "
            "Voice cloning would produce noise."
        )
    return len(patch)


def load_codec(codec_path: str, device: torch.device):
    """Load the speech codec in float32.

    Isolated behind a module-level function so tests can inject a stub: the
    real codec pulls in the Qwen3-TTS 12 Hz implementation (and therefore
    vllm), which is a heavy dependency for exercising the AR loop.

    Float32 is deliberate -- autocasting the Snake activations / weight-normed
    convs audibly degrades the waveform.
    """
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    try:
        codec = Qwen3TTSTokenizer.from_pretrained(codec_path, dtype=torch.float32)
    except TypeError:
        # transformers < 5 spelled the kwarg ``torch_dtype``.
        codec = Qwen3TTSTokenizer.from_pretrained(codec_path, torch_dtype=torch.float32)
    repaired = _repair_codec_encoder(codec, codec_path)
    if repaired:
        logger.info("M5-TTS: re-keyed %d codec encoder tensors", repaired)
    codec.model.to(device=device).eval()
    # The wrapper holds its own ``device`` and moves inputs to it; leaving this
    # at the load-time default (CPU) while the weights are on GPU raises a
    # device mismatch on the first encode/decode.
    codec.device = device
    for param in codec.model.parameters():
        param.requires_grad_(False)
    return codec


@dataclass
class _M5StreamState:
    """Everything one in-flight request owns.

    Codes are kept as one row per frame (not per-frame blocks) so the codec's
    left-context window can slice across the reference/generated boundary
    without reassembling tensors.
    """

    backbone_cache: Any
    prompt_frames: int
    #: One ``[16]`` codec-id row per frame: context first, then generated.
    code_rows: list[torch.Tensor] = field(default_factory=list)
    #: Rows at the head that are reference audio and must never be emitted.
    n_context: int = 0
    n_generated: int = 0
    #: Absolute index of the next row the codec has not decoded yet.
    decoded_frames: int = 0
    pending_tail: torch.Tensor | None = None
    rng: torch.Generator | None = None


class M5TTSForGeneration(nn.Module):
    """Stage-0 model: text -> 16-codebook frames -> 24 kHz waveform."""

    requires_raw_input_tokens = True
    have_multimodal_outputs = True
    has_preprocess = False
    has_postprocess = False
    enable_update_additional_information = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.config: M5TTSConfig = vllm_config.model_config.hf_config
        self.model_path: str = str(vllm_config.model_config.model)
        self.prefix = prefix

        device = current_omni_platform.get_torch_device()
        self._device: torch.device = device
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            lm_dtype = torch.bfloat16
        elif device.type == "cuda":
            lm_dtype = torch.float16
        else:
            lm_dtype = torch.float32

        logger.info("Loading M5-TTS LM from %s (dtype=%s)", self.model_path, lm_dtype)
        network = M5TTSNetwork(self.config)
        state = _load_safetensors_state(self.model_path)
        network.load_state_dict(state, strict=True)
        del state
        network = network.to(device=device, dtype=lm_dtype).eval()
        self.network: M5TTSNetwork = network

        self.tokenizer = _load_m5_tokenizer(self.model_path, self.config.tokenizer_subdir)

        codec_path = self.config.codec_path()
        logger.info("Loading M5-TTS speech codec from %s (float32)", codec_path)
        self.codec = load_codec(codec_path, device)
        self._sample_rate = int(self.config.sample_rate)

        # Replaying the depth loop from captured graphs removes most of the
        # per-frame Python dispatch. Capture is best-effort: any failure falls
        # back to the eager path rather than failing the deployment.
        self._depth_runner = None
        if (
            device.type == "cuda"
            and getattr(self.config, "use_cuda_graph", True)
            and not os.environ.get("M5_TTS_DISABLE_CUDA_GRAPH")
        ):
            try:
                from .m5_tts_depth_graph import M5DepthGraphRunner

                runner = M5DepthGraphRunner(self.network, num_steps=self.config.audio_num_codebooks)
                runner.ensure_captured(_DEFAULT_TOP_K)
                self._depth_runner = runner
                logger.info("M5-TTS: depth-decoder CUDA graphs captured (top_k=%d)", _DEFAULT_TOP_K)
            except Exception:  # optional optimisation: never fail the deployment for it
                logger.warning(
                    "M5-TTS: CUDA graph capture failed; falling back to the eager depth decoder",
                    exc_info=True,
                )

        self._stream_gens: dict[str, Any] = {}
        self._ar_last_chunk_flags: list[bool] = []

    # ------------------------------------------------------------------
    # Weight loading (weights already materialised in __init__)
    # ------------------------------------------------------------------
    def load_weights(self, weights) -> set[str]:
        for _ in weights:
            pass
        return {name for name, _ in self.named_parameters()}

    # ------------------------------------------------------------------
    # Dummy run support
    # ------------------------------------------------------------------
    def get_dummy_runtime_additional_information(self, num_reqs: int) -> list[dict]:
        return [{"text": "hello", "_is_dummy": True}] * num_reqs

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    @staticmethod
    def _unwrap_ref_audio(raw: Any) -> tuple[Any, int]:
        """Normalise the ``(waveform, sample_rate)`` payload.

        ``additional_information`` values are list-wrapped per row by the
        engine, but a tuple may also arrive as-is. Accept both rather than
        relying on one framing: a wrong unwrap here fails deep inside the
        codec encoder with an opaque shape error.
        """
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 2
            and isinstance(raw[1], (int, float))
            and not isinstance(raw[1], bool)
        ):
            return raw[0], int(raw[1])
        if isinstance(raw, (list, tuple)) and len(raw) == 1:
            return M5TTSForGeneration._unwrap_ref_audio(raw[0])
        raise ValueError(
            "ref_audio_array must be a (waveform, sample_rate) pair; "
            f"got {type(raw).__name__} of length {len(raw) if hasattr(raw, '__len__') else '?'}"
        )

    def _reference_codes(self, info: dict) -> torch.Tensor | None:
        """Encode the reference waveform into ``[R, 16]`` codec ids."""
        raw = info.get("ref_audio_array")
        if raw is None:
            return None
        wav_list, sr = self._unwrap_ref_audio(raw)
        import numpy as np

        audio = np.asarray(wav_list, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        encoded = self.codec.encode(audio, sr=sr)
        codes = encoded.audio_codes[0]
        if isinstance(codes, torch.Tensor):
            codes = codes.detach().cpu().numpy()
        codes = np.asarray(codes)
        if codes.ndim != 2:
            raise ValueError(f"Unexpected reference code shape {codes.shape}")
        # The wrapper returns [frames, codebooks]; upstream's codec path
        # transposes to [codebooks, frames]. Decide by the codebook dimension --
        # comparing the two sizes is ambiguous for short clips and silently
        # produced a transposed prompt for any reference under 16 frames.
        n_cb = self.config.audio_num_codebooks
        if codes.shape[1] == n_cb:
            pass
        elif codes.shape[0] == n_cb:
            codes = codes.T
        else:
            raise ValueError(f"Reference codes must have {n_cb} codebooks; got shape {codes.shape}")
        codes = codes[:, :n_cb]
        return torch.as_tensor(np.ascontiguousarray(codes), dtype=torch.long, device=self._device)

    def _build_prompt(self, info: dict, text: str) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
        """Return ``(frame_tokens [T, C+1], frame_mask, n_text_frames, ref_codes)``.

        Clone mode concatenates ``[text frames][reference audio frames]`` and
        drops the trailing EOS frame; custom-voice mode is text frames only.
        This mirrors upstream ``Generator.generate`` exactly -- the text half
        carries ``ref_text + text`` so the LM sees the transcript it must
        continue from.
        """
        cfg = self.config
        n_cb = cfg.audio_num_codebooks
        speaker = _pick(info, "speaker", None)
        lang = _pick(info, "lang", None)
        accent = _pick(info, "accent", None)
        caption = _pick(info, "caption", None)
        ref_text = _pick(info, "ref_text", None)

        ref_codes = self._reference_codes(info)
        if ref_codes is not None:
            if not ref_text or not str(ref_text).strip():
                raise ValueError("M5-TTS voice cloning requires ref_text (transcript of the reference audio)")
            speech_text = str(ref_text).strip() + text
            speaker = 0
        else:
            if speaker is None:
                speaker = 1
            speech_text = text

        ids = encode_conditioned_text(
            self.tokenizer,
            speech_text,
            speaker=speaker,
            accent=accent,
            lang=lang,
            caption=caption,
        )
        n_text = len(ids)
        frames = torch.zeros(n_text, n_cb + 1, dtype=torch.long, device=self._device)
        mask = torch.zeros(n_text, n_cb + 1, dtype=torch.bool, device=self._device)
        frames[:, -1] = torch.tensor(ids, dtype=torch.long, device=self._device)
        mask[:, -1] = True

        if ref_codes is None:
            return frames, mask, n_text, None

        n_ref = ref_codes.shape[0]
        audio_frames = torch.zeros(n_ref + 1, n_cb + 1, dtype=torch.long, device=self._device)
        audio_mask = torch.zeros(n_ref + 1, n_cb + 1, dtype=torch.bool, device=self._device)
        audio_frames[:n_ref, :n_cb] = ref_codes + 1
        audio_mask[:n_ref, :n_cb] = True
        # Upstream appends a zero "EOS" audio frame then drops the last row.
        frames = torch.cat([frames, audio_frames], dim=0)[:-1]
        mask = torch.cat([mask, audio_mask], dim=0)[:-1]
        return frames, mask, n_text, ref_codes

    # ------------------------------------------------------------------
    # Codec decode with bounded left context
    # ------------------------------------------------------------------
    def _decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """``[T, 16]`` codec ids -> 1-D float32 waveform."""
        wavs, _sr = self.codec.decode({"audio_codes": [codes]})
        wav = torch.as_tensor(wavs[0], dtype=torch.float32, device=self._device).reshape(-1)
        return wav

    def _drain_audio(self, state: _M5StreamState, *, final: bool, chunk_frames: int, left_ctx: int):
        """Return newly decoded samples, holding back the trailing 0.1 s."""
        available = len(state.code_rows) - state.decoded_frames
        ready = available if final else (available if available >= chunk_frames else 0)
        if ready <= 0:
            return None

        start = state.decoded_frames
        end = start + ready
        # Re-decode a bounded left window so the decoder's causal convs and
        # sliding attention see the same context they would in a full pass.
        window_start = max(0, start - left_ctx)
        stacked = torch.stack(state.code_rows[window_start:end], dim=0)
        wav = self._decode_codes(stacked)
        spf = self.config.samples_per_frame
        drop = (start - window_start) * spf
        new = wav[drop:] if drop else wav
        state.decoded_frames = end

        if state.pending_tail is not None and state.pending_tail.numel():
            new = torch.cat([state.pending_tail, new], dim=0)
        trim = int(_TAIL_TRIM_SECONDS * self._sample_rate)
        if final:
            keep = max(0, new.numel() - trim)
            state.pending_tail = None
            return new[:keep] if keep else None
        if new.numel() > trim:
            state.pending_tail = new[new.numel() - trim :].clone()
            return new[: new.numel() - trim]
        state.pending_tail = new
        return None

    # ------------------------------------------------------------------
    # Streaming generator
    # ------------------------------------------------------------------
    def _create_stream_gen(self, info: dict[str, Any]):
        text = str(_pick(info, "text", "") or "")
        if not text.strip():
            logger.warning("M5-TTS received empty text; yielding silence.")
            yield torch.zeros((self._sample_rate // 10,), dtype=torch.float32), True
            return

        lang = _pick(info, "lang", None)
        accent = _pick(info, "accent", None)
        text = normalize_text(text, lang=lang, accent=accent)

        temperature = float(_pick(info, "temperature", _DEFAULT_TEMPERATURE))
        top_k = int(_pick(info, "top_k", _DEFAULT_TOP_K))
        max_new_frames = int(_pick(info, "max_new_frames", _DEFAULT_MAX_NEW_FRAMES))
        chunk_frames = int(_pick(info, "codec_chunk_frames", _DEFAULT_CODEC_CHUNK_FRAMES))
        left_ctx = int(_pick(info, "codec_left_context_frames", _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive and finite, got {temperature}")
        if not 1 <= top_k <= self.config.audio_vocab_size:
            raise ValueError(f"top_k must be in [1, {self.config.audio_vocab_size}], got {top_k}")

        seed = _pick(info, "seed", None)
        rng = None
        if seed is not None:
            rng = torch.Generator(device=self._device)
            rng.manual_seed(int(seed))

        frames, mask, _n_text, ref_codes = self._build_prompt(info, text)

        max_seq = self.config.max_sequence_length
        if frames.shape[0] >= max_seq:
            raise ValueError(f"M5-TTS prompt is {frames.shape[0]} frames, exceeding max_sequence_length={max_seq}")

        network = self.network
        with torch.inference_mode():
            cache = network.backbone.new_cache(max_seq)
            n_cb = self.config.audio_num_codebooks
            prompt_embeds = network.embed_frames(frames[:, :n_cb], mask[:, :n_cb], frames[:, -1], mask[:, -1])
            hidden = network.backbone(
                prompt_embeds,
                cache,
                torch.arange(frames.shape[0], device=self._device),
            )
            last_h = hidden[-1]

            state = _M5StreamState(
                backbone_cache=cache,
                prompt_frames=int(frames.shape[0]),
                rng=rng,
            )
            if ref_codes is not None:
                # Reference audio primes the codec for timbre continuity but
                # is never emitted: the first decodable row follows it.
                state.code_rows = list(ref_codes.unbind(0))
                state.n_context = len(state.code_rows)
                state.decoded_frames = state.n_context

            for step in range(max_new_frames):
                frame = network.predict_frame(
                    last_h,
                    top_k=top_k,
                    temperature=temperature,
                    generator=rng,
                    forbid_eos=step < _MIN_FRAMES_BEFORE_EOS,
                    depth_runner=self._depth_runner,
                )
                if frame is None:
                    break
                state.code_rows.append(frame)
                state.n_generated += 1

                audio = self._drain_audio(state, final=False, chunk_frames=chunk_frames, left_ctx=left_ctx)
                if audio is not None and audio.numel():
                    yield audio.float().cpu(), False

                if frames.shape[0] + step + 1 >= max_seq:
                    break

                inputs = (frame + 1).unsqueeze(0)
                in_mask = torch.ones(1, n_cb, dtype=torch.bool, device=self._device)
                last_h = network.backbone(
                    network.embed_frames(
                        inputs,
                        in_mask,
                        torch.zeros(1, dtype=torch.long, device=self._device),
                        torch.zeros(1, dtype=torch.bool, device=self._device),
                    ),
                    cache,
                    torch.tensor([cache.length], device=self._device),
                )[-1]

            if state.n_generated == 0:
                raise RuntimeError("M5-TTS generated no audio frames")

            audio = self._drain_audio(state, final=True, chunk_frames=chunk_frames, left_ctx=left_ctx)
            if audio is not None and audio.numel():
                yield audio.float().cpu(), True
                return
            yield torch.zeros((0,), dtype=torch.float32), True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def _make_dummy_hidden(self, input_ids: torch.Tensor | None) -> torch.Tensor:
        hidden = int(self.config.hidden_size)
        n = 1 if input_ids is None else max(1, input_ids.shape[0])
        return torch.zeros((n, hidden), device=self._device, dtype=torch.float32)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        sr_tensor = torch.tensor(self._sample_rate, dtype=torch.int32)
        empty = torch.zeros((0,), dtype=torch.float32)
        hidden = self._make_dummy_hidden(input_ids)

        infos = runtime_additional_information or [{}]

        if all(not info or info.get("_is_dummy") for info in infos):
            self._ar_last_chunk_flags = [True] * len(infos)
            return OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={
                    "model_outputs": [empty] * len(infos),
                    "sr": [sr_tensor] * len(infos),
                },
            )

        outputs: list[torch.Tensor] = []
        srs: list[torch.Tensor] = []
        last_chunk_flags: list[bool] = []

        for info in infos:
            if not info or info.get("_is_dummy"):
                outputs.append(empty)
                srs.append(sr_tensor)
                last_chunk_flags.append(True)
                continue

            request_key = str(info.get("global_request_id") or info.get("_omni_req_id") or id(info))
            if request_key not in self._stream_gens:
                self._stream_gens[request_key] = self._create_stream_gen(info)

            generator = self._stream_gens[request_key]
            try:
                chunk, is_last = next(generator)
            except StopIteration:
                self._stream_gens.pop(request_key, None)
                outputs.append(empty)
                last_chunk_flags.append(True)
            else:
                if is_last:
                    self._stream_gens.pop(request_key, None)
                outputs.append(chunk)
                last_chunk_flags.append(bool(is_last))
            srs.append(sr_tensor)

        self._ar_last_chunk_flags = last_chunk_flags
        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={"model_outputs": outputs, "sr": srs},
        )

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        """Close generators for requests the scheduler finished abnormally."""
        for req_id in finished_req_ids:
            gen = self._stream_gens.pop(str(req_id), None)
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    logger.exception("M5-TTS failed to close stream gen for request %s", req_id)

    # ------------------------------------------------------------------
    # AR runner interface
    # ------------------------------------------------------------------
    def compute_logits(self, hidden_states, sampling_metadata: Any = None) -> torch.Tensor:
        """Emit per-row EOS/non-EOS logits to control scheduler lifetime."""
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states
        if hidden_states is None:
            hidden_states = torch.zeros((0, 1), device=self._device, dtype=torch.float32)
        if hidden_states.ndim == 1:
            hidden_states = hidden_states.unsqueeze(-1)
        elif hidden_states.ndim > 2:
            hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])

        vocab_size = int(getattr(self.config, "vocab_size", 32000))
        num_rows = int(hidden_states.shape[0])
        logits = torch.zeros((num_rows, vocab_size), dtype=torch.float32, device=hidden_states.device)
        eos_id = 2 if vocab_size > 2 else 0
        safe_id = 1 if vocab_size > 1 and 1 != eos_id else 0
        flags = self._ar_last_chunk_flags
        for row in range(num_rows):
            is_last = flags[row] if row < len(flags) else True
            if is_last:
                logits[row, eos_id] = 1.0e6
            else:
                logits[row, eos_id] = -1.0e9
                logits[row, safe_id] = 1.0e6
        return logits

    def embed_input_ids(self, input_ids: torch.Tensor, multimodal_embeddings=None, is_multimodal=None) -> torch.Tensor:
        return torch.zeros(
            (input_ids.shape[0], int(self.config.hidden_size)),
            device=input_ids.device,
            dtype=torch.float32,
        )


__all__ = ["M5TTSForGeneration", "load_codec", "normalize_text"]
