# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Minimal ``/v1/audio/speech`` client for an M5-TTS server.

Custom voice (preset speaker baked into the checkpoint):

    python speech_client.py --text "你好，世界" --voice 1 --out custom.wav

Zero-shot voice cloning (reference clip + its transcript):

    python speech_client.py --text "你好，世界" \
        --ref-audio ref.wav --ref-text "参考音频的转录文本。" --out clone.wav
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="M5-TTS speech client")
    parser.add_argument("--api-base", default="http://localhost:8091")
    parser.add_argument(
        "--model",
        default="m5_tts",
        help="Served model id (see GET /v1/models). With a plain `vllm serve <path> --omni` "
        "this is the checkpoint path, not the model_type.",
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", default=None, help="Preset speaker id (custom-voice checkpoints).")
    parser.add_argument("--language", default=None, help="Conditioning language, e.g. Chinese.")
    parser.add_argument("--ref-audio", default=None, help="Reference clip for zero-shot cloning.")
    parser.add_argument("--ref-text", default=None, help="Transcript of --ref-audio (required when cloning).")
    parser.add_argument("--stream", action="store_true", help="Request a PCM stream instead of a WAV body.")
    parser.add_argument("--out", default="m5_tts.wav")
    args = parser.parse_args()

    payload: dict = {"model": args.model, "input": args.text, "response_format": "wav"}
    if args.voice is not None:
        payload["voice"] = args.voice
    if args.language:
        payload["language"] = args.language
    if args.ref_audio:
        if not args.ref_text:
            raise SystemExit("--ref-text is required with --ref-audio (M5 has no embedding-only clone path)")
        audio_b64 = base64.b64encode(Path(args.ref_audio).read_bytes()).decode("ascii")
        payload["ref_audio"] = f"data:audio/wav;base64,{audio_b64}"
        payload["ref_text"] = args.ref_text

    url = f"{args.api_base}/v1/audio/speech"
    if args.stream:
        payload["stream"] = True
        with requests.post(url, json=payload, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(args.out, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=4096):
                    if chunk:
                        handle.write(chunk)
    else:
        resp = requests.post(url, json=payload, timeout=600)
        resp.raise_for_status()
        Path(args.out).write_bytes(resp.content)

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
