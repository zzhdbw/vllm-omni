# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline inference example for M5-TTS via vLLM-Omni.

Single-stage pipeline: the 50M-parameter backbone + local MTP depth decoder
and the 170M Qwen3-TTS 12 Hz speech codec all run inside one generation
stage. Output is 24 kHz mono WAV.

Upstream ``inference.py`` supports two modes, matched here:

* **custom voice** (default): text plus a trained ``--speaker-id``.
  Needs the ``M5-TTS-50M-CustomVoice`` checkpoint.
* **voice clone**: ``--ref-audio`` + its ``--ref-text`` transcript.
  Needs the ``M5-TTS-50M-VoiceClone`` checkpoint.

Convert a checkpoint into a loadable bundle first (adds ``model_type`` and
flattens the tokenizer):

  python tools/convert_m5_tts_checkpoint.py \\
      --src ASLP-lab/M5-TTS-50M-CustomVoice --dst ./M5-TTS-50M-CustomVoice

Usage:
  # Custom voice (preset speaker baked into the checkpoint).
  python end2end.py --model ./M5-TTS-50M-CustomVoice \\
      --text "你好，这是 M5-TTS 的语音合成示例。" --lang Chinese --speaker-id 1

  # Zero-shot voice cloning.
  python end2end.py --model ./M5-TTS-50M-VoiceClone \\
      --text "你好，这是克隆出来的声音。" --lang Chinese \\
      --ref-audio /path/to/ref.wav --ref-text "参考音频的转录文本。"
"""

from __future__ import annotations

import os
from pathlib import Path

import soundfile as sf
import torch
from vllm import SamplingParams

from vllm_omni.utils.tracking_parser import TrackingArgumentParser

# Prevent multiprocessing from re-importing CUDA in the wrong context.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from vllm_omni import Omni  # noqa: E402

#: Converted custom-voice bundle; override with --model.
MODEL = "M5-TTS-50M-CustomVoice"


def build_request(
    text: str,
    *,
    lang: str | None = None,
    accent: str | None = None,
    caption: str | None = None,
    speaker_id: int | None = None,
    ref_audio: str | None = None,
    ref_text: str | None = None,
    max_new_frames: int = 500,
    seed: int | None = None,
    temperature: float = 0.9,
    top_k: int = 10,
    codec_chunk_frames: int = 8,
) -> dict:
    """Build an Omni request payload for M5-TTS.

    ``ref_audio`` switches the model into cloning mode, which requires
    ``ref_text``; ``speaker_id`` is only meaningful without a reference clip.
    """
    additional: dict = {
        "text": [text],
        "temperature": [temperature],
        "top_k": [top_k],
        "max_new_frames": [max_new_frames],
        "codec_chunk_frames": [codec_chunk_frames],
    }
    if lang:
        additional["lang"] = [lang]
    if accent:
        additional["accent"] = [accent]
    if caption:
        additional["caption"] = [caption]
    if ref_audio is not None:
        if not ref_text or not ref_text.strip():
            raise ValueError("M5-TTS voice cloning requires --ref-text")
        wav, sr = sf.read(ref_audio, dtype="float32", always_2d=True)
        additional["ref_audio_array"] = (wav.mean(axis=1).tolist(), int(sr))
        additional["ref_text"] = [ref_text]
    elif speaker_id is not None:
        additional["speaker"] = [speaker_id]
    if seed is not None:
        additional["seed"] = [seed]

    return {
        # Placeholder: the stage tokenizes and assembles the real 17-wide
        # frames itself, this only sizes scheduler bookkeeping.
        "prompt": "<|begin_of_text|>",
        "additional_information": additional,
    }


def save_audio(waveform: torch.Tensor, path: str, sample_rate: int = 24000) -> None:
    audio_np = waveform.detach().float().cpu().reshape(-1).numpy()
    sf.write(path, audio_np, sample_rate)
    print(f"  Saved {path} ({audio_np.shape[0]} samples, {audio_np.shape[0] / sample_rate:.2f}s @ {sample_rate} Hz)")


def parse_args():
    parser = TrackingArgumentParser(description="M5-TTS offline inference")
    parser.add_argument("--model", default=MODEL, help="Converted M5-TTS bundle directory or repo id.")
    parser.add_argument("--text", default="Hello, this is M5-TTS speaking.", help="Text to synthesize.")
    parser.add_argument("--lang", default=None, help="Conditioning language, e.g. Chinese / English.")
    parser.add_argument("--accent", default=None, help="Conditioning accent/dialect, e.g. chuan / yue.")
    parser.add_argument("--caption", default=None, help="Optional style caption.")
    parser.add_argument("--speaker-id", type=int, default=1, help="Preset speaker id (custom-voice checkpoints).")
    parser.add_argument("--ref-audio", default=None, help="Reference clip for zero-shot cloning.")
    parser.add_argument("--ref-text", default=None, help="Transcript of --ref-audio (required when cloning).")
    parser.add_argument("--max-new-frames", type=int, default=500, help="Max 80 ms frames (~40 s).")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--codec-chunk-frames", type=int, default=8, help="Frames decoded per streaming chunk.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
            "m5_tts_output",
        ),
        help="Directory for WAV outputs (default: ~/.cache/m5_tts_output).",
    )
    parser.add_argument(
        "--deploy-config",
        default=None,
        help="Path to a deploy YAML; leave unset to auto-load vllm_omni/deploy/m5_tts.yaml.",
    )
    parser.add_argument("--stage-init-timeout", type=int, default=300)
    return parser.parse_args()


def main(args) -> None:
    omni = Omni(
        model=args.model,
        deploy_config=args.deploy_config,
        stage_init_timeout=args.stage_init_timeout,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=1.0,
        top_k=args.top_k,
        max_tokens=2048,
        seed=args.seed if args.seed is not None else 42,
        detokenize=False,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cloning = args.ref_audio is not None
    print(f"Synthesizing: {args.text!r} ({'voice clone' if cloning else 'custom voice'})")
    inputs = build_request(
        args.text,
        lang=args.lang,
        accent=args.accent,
        caption=args.caption,
        speaker_id=None if cloning else args.speaker_id,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        max_new_frames=args.max_new_frames,
        seed=args.seed,
        temperature=args.temperature,
        top_k=args.top_k,
        codec_chunk_frames=args.codec_chunk_frames,
    )

    for i, req_output in enumerate(omni.generate(inputs, sampling_params)):
        for j, out in enumerate(req_output.outputs):
            mm = out.multimodal_output
            if mm is None:
                print(f"  [req {i}] No audio output.")
                continue
            # Invariant I2: never use truthiness on tensors.
            audio = mm.get("audio")
            if audio is None:
                print(f"  [req {i}] No waveform in multimodal_output.")
                continue
            if isinstance(audio, list):
                audio = torch.cat([chunk.reshape(-1) for chunk in audio], dim=0)
            sr_tensor = mm.get("sr")
            sr = int(sr_tensor.item()) if sr_tensor is not None else 24000
            save_audio(audio, str(output_dir / f"output_{i}_{j}.wav"), sr)

    print("Done.")


if __name__ == "__main__":
    main(parse_args())
