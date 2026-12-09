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

Defaults mirror upstream ``inference.py``: temperature 0.9, top-k 10, 40 s of
audio (``max_audio_length_ms``), and the final 0.1 s discarded because the EOS
frame decodes into it. The opening ``_MIN_FRAMES_BEFORE_EOS`` frames suppress the
end-of-speech id so a hesitant start cannot truncate the utterance. Codec chunks
are decoded 8 frames (640 ms) at a time with 32 frames of left context, which
keeps chunk boundaries inaudible at a fraction of a full-prefix re-decode.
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

_DEFAULT_TEMPERATURE = 0.9
_DEFAULT_TOP_K = 10
_MIN_FRAMES_BEFORE_EOS = 6
_DEFAULT_MAX_NEW_FRAMES = 500
_DEFAULT_CODEC_CHUNK_FRAMES = 8
_DEFAULT_CODEC_LEFT_CONTEXT_FRAMES = 32
_TAIL_TRIM_SECONDS = 0.1


def _pick(info: dict, key: str, default):
    """Extract a scalar from an ``additional_information`` dict (list or plain)."""
    val = info.get(key, default)
    if isinstance(val, (list, tuple)) and len(val) > 0:
        return val[0]
    return val if val is not None else default


def _request_key(info: dict) -> str:
    """Key per-request state by the engine's own request id.

    ``global_request_id`` arrives list-wrapped, so stringifying it directly
    yielded a key like ``"['speech-abc']"``. ``on_requests_finished`` then popped
    the bare ``"speech-abc"``, missed, and leaked the generator plus its KV
    cache on every abort or cancellation. ``req_id`` is the scalar the engine
    uses for both callbacks.
    """
    req_id = info.get("req_id")
    if req_id is None:
        req_id = _pick(info, "global_request_id", None)
    if req_id is None:
        req_id = info.get("_omni_req_id")
    return str(req_id if req_id is not None else id(info))


def _sampling_param(info: dict, key: str, attr: str, default):
    """Resolve one sampling value from the three places it can arrive.

    Precedence: an explicit ``additional_information`` entry (offline callers set
    it directly) > ``SamplingParams.extra_args[key]`` (where the serving layer
    puts request ``extra_params``) > the native ``SamplingParams`` attribute
    (temperature and seed are first-class fields) > the model default.
    ``SamplingParams.top_k`` defaults to -1 ("disabled"); M5 is top-k only, so
    callers fall back to the checkpoint default for non-positive values.
    """
    if info.get(key) is not None:
        return _pick(info, key, default)
    params = info.get("sampling_params")
    if params is None:
        return default
    extra = getattr(params, "extra_args", None)
    if isinstance(extra, dict) and extra.get(key) is not None:
        return extra[key]
    value = getattr(params, attr, None)
    return default if value is None else value


def _prepare_reference_audio(wav_list, sample_rate: int, target_sample_rate: int):
    """Match upstream ``M5-TTS/inference.py::prepare_prompt`` before encoding.

    Upstream does not hand the raw reference clip to the codec: it mixes to mono,
    resamples to the codec rate, peak-normalises, cuts at gaps of >=150 ms and
    pads each speech segment by 50 ms. Feeding the raw clip produces reference
    codes from a different distribution than the model was trained on, which
    degrades clone similarity without failing loudly.
    """
    import numpy as np
    import torch
    import torchaudio

    from .reference_audio import validate_reference_audio

    admission_error = validate_reference_audio(wav_list, sample_rate, target_sample_rate)
    if admission_error:
        raise ValueError(admission_error)

    audio = np.asarray(wav_list, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    if int(sample_rate) != int(target_sample_rate):
        audio = (
            torchaudio.functional.resample(torch.from_numpy(audio), int(sample_rate), int(target_sample_rate))
            .cpu()
            .numpy()
        )

    audio = audio / (np.abs(audio).max() + 1e-8)
    threshold = 0.02 if len(audio) / target_sample_rate > 10 else 0.015
    speech = np.flatnonzero(np.abs(audio) > threshold)
    if not speech.size:
        raise ValueError("Reference audio contains no speech above the silence threshold")

    gap = int(0.15 * target_sample_rate)
    cuts = np.flatnonzero(np.diff(speech) - 1 >= gap)
    starts = np.r_[speech[0], speech[cuts + 1]]
    final_end = speech[-1] + 1 if len(audio) - speech[-1] - 1 >= gap else len(audio)
    ends = np.r_[speech[cuts] + 1, final_end]
    padding = int(0.05 * target_sample_rate)

    processed = np.concatenate(
        [audio[max(0, start - padding) : min(len(audio), end + padding)] for start, end in zip(starts, ends)]
    )
    return np.ascontiguousarray(processed, dtype=np.float32)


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
    except ImportError:
        logger.warning_once("M5-TTS: WeTextProcessing unavailable; skipping text normalisation")
        return text
    try:
        return normalizer.normalize(text)
    except (ValueError, RuntimeError):
        logger.warning_once("M5-TTS: text normalisation failed; using raw text")
        return text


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

    ``ASLP-lab/M5-TTS-Audio-Tokenizer`` was exported from the reference
    implementation, whose module tree is one level shallower than the one
    ``transformers``' ``MimiModel`` wrapper builds, so without the remap the
    entire conv encoder loads as freshly-initialised weights. Decoding still
    works (the decoder keys line up), which means the breakage stays invisible
    until voice cloning emits noise from garbage reference codes. Verified
    against the released checkpoint: 125 of 496 tensors are affected and the
    remap leaves 0 missing / 0 unexpected.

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
    convs audibly degrades the waveform. A ``TypeError`` from the first call
    means a pre-5 transformers, whose kwarg was spelled ``torch_dtype``.

    ``codec.device`` is reassigned because the wrapper moves request tensors to
    that attribute, not to ``model.device``; leaving it at the load-time default
    raises a device mismatch on the first encode or decode.
    """
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    try:
        codec = Qwen3TTSTokenizer.from_pretrained(codec_path, dtype=torch.float32)
    except TypeError:
        codec = Qwen3TTSTokenizer.from_pretrained(codec_path, torch_dtype=torch.float32)
    repaired = _repair_codec_encoder(codec, codec_path)
    if repaired:
        logger.info("M5-TTS: re-keyed %d codec encoder tensors", repaired)
    codec.model.to(device=device).eval()
    codec.device = device
    for param in codec.model.parameters():
        param.requires_grad_(False)
    return codec


@dataclass
class _M5StreamState:
    """Everything one in-flight request owns.

    Codes are kept as one row per frame (not per-frame blocks) so the codec's
    left-context window can slice across the reference/generated boundary
    without reassembling tensors. ``n_context`` counts the head rows that are
    reference audio and must never be emitted; ``decoded_frames`` is the absolute
    index of the next row the codec has not decoded yet.
    """

    backbone_cache: Any
    code_rows: list[torch.Tensor] = field(default_factory=list)
    n_context: int = 0
    n_generated: int = 0
    decoded_frames: int = 0
    truncated: bool = False
    pending_tail: torch.Tensor | None = None


class M5TTSForGeneration(nn.Module):
    """Stage-0 model: text -> 16-codebook frames -> 24 kHz waveform.

    The depth-decoder loop is replayed from captured CUDA graphs when the
    device supports it, which removes most of the per-frame Python dispatch.
    Capture is best-effort: a failure logs a warning and keeps the eager path
    rather than failing the deployment.
    """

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
        self._codec_graph = self._build_codec_graph(device)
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
            except Exception:
                logger.warning(
                    "M5-TTS: CUDA graph capture failed; falling back to the eager depth decoder",
                    exc_info=True,
                )

        self._stream_gens: dict[str, Any] = {}
        self._ar_last_chunk_flags: list[bool] = []
        self._truncated_requests: dict[str, bool] = {}

    def load_weights(self, weights) -> set[str]:
        for _ in weights:
            pass
        return {name for name, _ in self.named_parameters()}

    def get_dummy_runtime_additional_information(self, num_reqs: int) -> list[dict]:
        return [{"text": "hello", "_is_dummy": True}] * num_reqs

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
        """Encode the reference waveform into ``[R, 16]`` codec ids.

        The codec wrapper returns ``[frames, codebooks]`` while upstream's codec
        path transposes to ``[codebooks, frames]``. Orientation is decided by the
        codebook dimension: comparing the two sizes is ambiguous for clips
        shorter than 16 frames and silently produced a transposed prompt.
        """
        raw = info.get("ref_audio_array")
        if raw is None:
            return None
        wav_list, sr = self._unwrap_ref_audio(raw)
        import numpy as np

        audio = _prepare_reference_audio(wav_list, sample_rate=sr, target_sample_rate=self._sample_rate)
        encoded = self.codec.encode(audio, sr=self._sample_rate)
        codes = encoded.audio_codes[0]
        if isinstance(codes, torch.Tensor):
            codes = codes.detach().cpu().numpy()
        codes = np.asarray(codes)
        if codes.ndim != 2:
            raise ValueError(f"Unexpected reference code shape {codes.shape}")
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
        drops the trailing EOS frame that upstream appends; custom-voice mode is
        text frames only.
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
        frames = torch.cat([frames, audio_frames], dim=0)[:-1]
        mask = torch.cat([mask, audio_mask], dim=0)[:-1]
        return frames, mask, n_text, ref_codes

    def _build_codec_graph(self, device: torch.device):
        """Capture the codec decoder with the shared wrapper, or ``None``.

        The codec is the same Qwen3-TTS 12 Hz tokenizer that every other TTS
        model in this repo serves through ``CUDAGraphDecoderWrapper``; M5 called
        ``codec.decode()`` directly, which pays the decoder's kernel-launch cost
        on every chunk and returns numpy (so a naive capture deadlocks on the
        host sync). ``M5_TTS_CODEC_GRAPH=0`` disables it.
        """
        if os.environ.get("M5_TTS_CODEC_GRAPH", "1") == "0":
            return None
        try:
            from vllm_omni.model_executor.models.qwen3_tts.cuda_graph_decoder_wrapper import (
                CUDAGraphDecoderWrapper,
            )

            max_window = _DEFAULT_CODEC_CHUNK_FRAMES + _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES
            wrapper = CUDAGraphDecoderWrapper(
                self.codec.model.decoder,
                capture_sizes=list(range(1, max_window + 1)),
                num_quantizers=int(self.config.audio_num_codebooks),
                enabled=True,
            )
            wrapper.warmup(device)
            logger.info("M5-TTS: codec decoder CUDA graphs captured (%d shapes)", len(wrapper.graphs))
            return wrapper
        except Exception:
            logger.warning("M5-TTS: codec CUDA graph capture failed; decoding eagerly", exc_info=True)
            return None

    def _decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """``[T, 16]`` codec ids -> 1-D float32 waveform."""
        if self._codec_graph is not None:
            batched = codes.transpose(0, 1).unsqueeze(0)
            wav = self._codec_graph.decode(batched)
            return wav.reshape(-1).to(torch.float32)
        wavs, _sr = self.codec.decode({"audio_codes": [codes]})
        wav = torch.as_tensor(wavs[0], dtype=torch.float32, device=self._device).reshape(-1)
        return wav

    def _drain_audio(self, state: _M5StreamState, *, final: bool, chunk_frames: int, left_ctx: int):
        """Return newly decoded samples, holding back the trailing 0.1 s.

        Each chunk re-decodes a bounded left window so the decoder's causal
        convs and sliding attention see the same context they would in a full
        pass, while cost stays linear in the number of frames.
        """
        available = len(state.code_rows) - state.decoded_frames
        ready = available if final else (available if available >= chunk_frames else 0)
        if ready <= 0:
            return None

        start = state.decoded_frames
        end = start + ready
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

    def _create_stream_gen(self, info: dict[str, Any]):
        """Yield ``(audio_chunk, is_last)`` deltas for one request.

        Clone mode keeps the reference codes at the head of the codec window so
        the decoder has timbre context, but starts emission after them: prompt
        audio primes the codec and is never sent to the client.
        """
        text = str(_pick(info, "text", "") or "")
        if not text.strip():
            logger.warning("M5-TTS received empty text; yielding silence.")
            yield torch.zeros((self._sample_rate // 10,), dtype=torch.float32), True
            return

        lang = _pick(info, "lang", None)
        accent = _pick(info, "accent", None)
        text = normalize_text(text, lang=lang, accent=accent)

        temperature = float(_sampling_param(info, "temperature", "temperature", _DEFAULT_TEMPERATURE))
        raw_top_k = int(_sampling_param(info, "top_k", "top_k", _DEFAULT_TOP_K))
        top_k = raw_top_k if raw_top_k > 0 else _DEFAULT_TOP_K
        max_new_frames = int(_pick(info, "max_new_frames", _DEFAULT_MAX_NEW_FRAMES))
        chunk_frames = int(_pick(info, "codec_chunk_frames", _DEFAULT_CODEC_CHUNK_FRAMES))
        left_ctx = int(_pick(info, "codec_left_context_frames", _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive and finite, got {temperature}")
        if not 1 <= top_k <= self.config.audio_vocab_size:
            raise ValueError(f"top_k must be in [1, {self.config.audio_vocab_size}], got {top_k}")

        seed_raw = _sampling_param(info, "seed", "seed", None)
        seed = None if seed_raw is None else int(seed_raw)
        rng = None
        if seed is not None:
            rng = torch.Generator(device=self._device)
            rng.manual_seed(int(seed))

        frames, mask, _n_text, ref_codes = self._build_prompt(info, text)

        max_seq = self.config.max_sequence_length
        if frames.shape[0] >= max_seq:
            raise ValueError(
                f"M5-TTS prompt is {frames.shape[0]} frames, exceeding max_sequence_length={max_seq}; "
                "shorten the input or the reference transcript"
            )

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

            state = _M5StreamState(backbone_cache=cache)
            if ref_codes is not None:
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
                    state.truncated = True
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
            if state.n_generated >= max_new_frames:
                state.truncated = True

            self._truncated_requests[_request_key(info)] = bool(state.truncated)
            audio = self._drain_audio(state, final=True, chunk_frames=chunk_frames, left_ctx=left_ctx)
            if audio is not None and audio.numel():
                yield audio.float().cpu(), True
                return
            yield torch.zeros((0,), dtype=torch.float32), True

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
                    "audio_truncated": [False] * len(infos),
                },
            )

        outputs: list[torch.Tensor] = []
        srs: list[torch.Tensor] = []
        last_chunk_flags: list[bool] = []
        truncated_flags: list[bool] = []

        for info in infos:
            if not info or info.get("_is_dummy"):
                outputs.append(empty)
                srs.append(sr_tensor)
                last_chunk_flags.append(True)
                truncated_flags.append(False)
                continue

            request_key = _request_key(info)
            if request_key not in self._stream_gens:
                self._stream_gens[request_key] = self._create_stream_gen(info)

            generator = self._stream_gens[request_key]
            try:
                chunk, is_last = next(generator)
            except StopIteration:
                self._stream_gens.pop(request_key, None)
                outputs.append(empty)
                last_chunk_flags.append(True)
                truncated_flags.append(self._truncated_requests.pop(request_key, False))
            else:
                if is_last:
                    self._stream_gens.pop(request_key, None)
                outputs.append(chunk)
                last_chunk_flags.append(bool(is_last))
                truncated_flags.append(self._truncated_requests.pop(request_key, False) if is_last else False)
            srs.append(sr_tensor)

        self._ar_last_chunk_flags = last_chunk_flags
        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={"model_outputs": outputs, "sr": srs, "audio_truncated": truncated_flags},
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
