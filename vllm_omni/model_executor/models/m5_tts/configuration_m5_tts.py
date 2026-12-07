# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration for M5-TTS (ASLP-lab).

M5-TTS is a Sesame/CSM-style TTS LM: a *temporal backbone* reads one frame per
step and predicts codebook 0, then a *local multi-token-prediction (MTP)
decoder* expands that frame into codebooks 1..N-1 autoregressively. Both
stacks are LLaMA-shaped (RMSNorm + SwiGLU + GQA + Llama-3 RoPE scaling); only
their depth/width changes per release.

Two parameter-count conventions float around the upstream project; keep them
apart when reading configs:

* "50M LM" (the advertised number) = ``backbone + decoder`` only.
* the released ``model.safetensors`` is ~150M because the text embedding table
  (a 129,992-row Llama-3 BPE vocabulary) and the audio embedding/output tables
  are counted as well.

The speech codec is a **separate** checkpoint and is byte-compatible with the
Qwen3-TTS 12 Hz tokenizer (``model_type = "qwen3_tts_tokenizer_12hz"``), which
is why this integration reuses ``qwen3_tts.tokenizer_12hz`` for encode/decode
instead of vendoring a second codec.
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import PretrainedConfig

#: Audio vocabulary per codebook. Codec ids are 0..2047; the model reserves 0
#: for end-of-speech and stores ``codec_id + 1``, so the table is 2051 wide.
AUDIO_VOCAB_SIZE = 2048 + 3

#: Codebooks per frame (RVQ depth) for every released M5 checkpoint.
AUDIO_NUM_CODEBOOKS = 16

#: Codec frame rate. The 12 Hz tokenizer's encoder downsample is 1920 samples
#: at 24 kHz, i.e. exactly 12.5 frames per second (80 ms per frame).
FRAME_RATE = 12.5

#: Waveform samples produced per codec frame (24000 / 12.5).
SAMPLES_PER_FRAME = 1920

DEFAULT_SAMPLE_RATE = 24000

#: Text vocabulary of the released tokenizer bundle: a 129,984-entry Llama-3
#: BPE base plus eight appended conditioning markers, padded to 129,992.
DEFAULT_TEXT_VOCAB_SIZE = 129992


@dataclass(frozen=True)
class M5StackSpec:
    """Geometry of one LLaMA-shaped stack in M5-TTS."""

    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    rope_theta: float = 500_000.0
    rope_scale_factor: float = 32.0
    rope_high_freq_factor: float = 4.0
    rope_low_freq_factor: float = 1.0
    rope_original_max_position: int = 2048
    rms_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


#: Upstream ``m5/model/flavors.py``. The names are the *stack* parameter
#: counts, not LLaMA family sizes: ``llama-30M`` is an 8x512 stack of ~30.4M
#: params. Shaped here so a checkpoint resolves without trusting remote code.
FLAVORS: dict[str, M5StackSpec] = {
    "llama-20M": M5StackSpec(5, 512, 8, 2, 2048),
    "llama-30M": M5StackSpec(8, 512, 8, 2, 2048),
    "llama-60M": M5StackSpec(4, 1024, 8, 2, 4096),
    "llama-100M": M5StackSpec(4, 1024, 8, 2, 8192),
    "llama-250M": M5StackSpec(6, 1536, 12, 3, 8192),
    "llama-500M": M5StackSpec(8, 2048, 16, 4, 8192),
    "llama-1B": M5StackSpec(16, 2048, 32, 8, 8192),
}

DEFAULT_BACKBONE_FLAVOR = "llama-30M"
DEFAULT_DECODER_FLAVOR = "llama-20M"


class M5TTSConfig(PretrainedConfig):
    """HF config for M5-TTS.

    Upstream ships a five-field ``config.json`` with no ``model_type``. Point
    ``model`` at a directory whose ``config.json`` carries
    ``"model_type": "m5_tts"`` (``tools/convert_m5_tts_checkpoint.py`` writes
    one) or override the geometry through the deploy YAML's ``hf_overrides``.
    """

    model_type = "m5_tts"

    def __init__(
        self,
        backbone_flavor: str = DEFAULT_BACKBONE_FLAVOR,
        decoder_flavor: str = DEFAULT_DECODER_FLAVOR,
        text_vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
        audio_vocab_size: int = AUDIO_VOCAB_SIZE,
        audio_num_codebooks: int = AUDIO_NUM_CODEBOOKS,
        use_codebooks: int | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_rate: float = FRAME_RATE,
        codec_model_path: str | None = None,
        tokenizer_subdir: str = "tokenizer",
        max_sequence_length: int = 2048,
        stop_token_id: int = 0,
        use_cuda_graph: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if backbone_flavor not in FLAVORS:
            raise ValueError(f"Unknown M5-TTS backbone_flavor {backbone_flavor!r}; expected one of {sorted(FLAVORS)}")
        if decoder_flavor not in FLAVORS:
            raise ValueError(f"Unknown M5-TTS decoder_flavor {decoder_flavor!r}; expected one of {sorted(FLAVORS)}")
        self.backbone_flavor = backbone_flavor
        self.decoder_flavor = decoder_flavor
        self.text_vocab_size = int(text_vocab_size)
        self.audio_vocab_size = int(audio_vocab_size)
        self.audio_num_codebooks = int(audio_num_codebooks)
        self.use_codebooks = int(use_codebooks or audio_num_codebooks)
        self.sample_rate = int(sample_rate)
        self.frame_rate = float(frame_rate)
        self.codec_model_path = codec_model_path
        self.tokenizer_subdir = tokenizer_subdir
        self.max_sequence_length = int(max_sequence_length)
        self.stop_token_id = int(stop_token_id)
        #: Replay the depth-decoder frame loop from captured CUDA graphs.
        #: Set false (or export M5_TTS_DISABLE_CUDA_GRAPH=1) to force the eager
        #: path, e.g. on backends without CUDA graph support.
        self.use_cuda_graph = bool(use_cuda_graph)
        # vLLM's runner reads these straight off the HF config for buffer
        # sizing and the dummy-forward path.
        self.hidden_size = self.backbone_spec.hidden_size
        self.vocab_size = self.text_vocab_size

    # -- geometry helpers -------------------------------------------------
    # NOTE: these are deliberately *not* named ``backbone``/``decoder``.
    # ``PreTrainedConfig.get_text_config()`` scans the config for sub-config-like
    # attributes and will happily return a frozen dataclass it finds there; a
    # property called ``backbone`` returning ``M5StackSpec`` made vLLM's
    # ``patch_rope_parameters`` try to write ``rope_theta`` onto that frozen
    # dataclass and abort engine startup with
    # ``FrozenInstanceError: cannot assign to field 'rope_theta'``.
    @property
    def backbone_spec(self) -> M5StackSpec:
        return FLAVORS[self.backbone_flavor]

    @property
    def decoder_spec(self) -> M5StackSpec:
        return FLAVORS[self.decoder_flavor]

    @property
    def samples_per_frame(self) -> int:
        return int(round(self.sample_rate / self.frame_rate))

    @property
    def num_codebooks(self) -> int:
        return self.audio_num_codebooks

    @property
    def decoder_steps(self) -> int:
        """Autoregressive steps the depth decoder runs per frame."""
        return max(0, self.use_codebooks - 1)

    def get_text_config(self, *args, **kwargs):
        """M5 has a single text/config space; never let the base class guess.

        See the note on ``backbone_spec``: the default heuristic can pick a
        non-config attribute and hand back a frozen object, which breaks
        vLLM's RoPE patching.
        """
        return self

    def codec_path(self) -> str:
        """Checkpoint path/id for the speech codec.

        Falls back to the released repository when the LM bundle does not pin
        one.
        """
        return self.codec_model_path or "ASLP-lab/M5-TTS-Audio-Tokenizer"


__all__ = [
    "AUDIO_NUM_CODEBOOKS",
    "AUDIO_VOCAB_SIZE",
    "DEFAULT_BACKBONE_FLAVOR",
    "DEFAULT_DECODER_FLAVOR",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_TEXT_VOCAB_SIZE",
    "FLAVORS",
    "FRAME_RATE",
    "M5StackSpec",
    "M5TTSConfig",
    "SAMPLES_PER_FRAME",
]
