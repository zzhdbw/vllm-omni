#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Convert an upstream M5-TTS bundle into a vLLM-Omni loadable one.

Upstream ``config.json`` carries only the five architecture fields and has no
``model_type``, which transformers' ``AutoConfig`` cannot resolve. vLLM-Omni
resolves M5 through a registered ``M5TTSConfig`` (``model_type = "m5_tts"``),
so the checkpoint directory needs a small rewrite. This tool also flattens the
tokenizer into the bundle root, because the AR stage owns tokenization and the
engine loads ``tokenizer.json`` from the model directory.

Usage:
    python tools/convert_m5_tts_checkpoint.py \
        --src ASLP-lab/M5-TTS-50M-VoiceClone --dst ./M5-TTS-50M-VoiceClone

The output directory is self-contained: ``vllm-omni serve <dst>`` needs no
Hugging Face access and no ``--trust-remote-code``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

#: Files that make up a usable bundle. Upstream stores the LM tokenizer under
#: ``tokenizer/`` plus a ``conditioning.json`` manifest.
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")
_REQUIRED = ("model.safetensors", "config.json")


def _resolve_source(src: str) -> Path:
    path = Path(src).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=src,
            allow_patterns=["*.safetensors", "*.json", "tokenizer/*"],
        )
    )


def _vocab_size(bundle: Path) -> int | None:
    """Text vocab size, preferring the checkpoint's own conditioning manifest.

    The eight conditioning markers are appended at load time and the table is
    padded to a multiple of 8; upstream's released value is 129,992.
    """
    conditioning = bundle / "conditioning.json"
    if conditioning.is_file():
        meta = json.loads(conditioning.read_text(encoding="utf-8"))
        if "vocab_size" in meta:
            return int(meta["vocab_size"])
    tokenizer_json = bundle / "tokenizer" / "tokenizer.json"
    if tokenizer_json.is_file():
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        vocab = data.get("model", {}).get("vocab", {})
        added = data.get("added_tokens", [])
        size = len(vocab) + len(added)
        return size + (-size % 8)
    return None


def convert(src: str, dst: str, *, codec: str | None, force: bool) -> Path:
    """Write a vLLM-Omni-loadable bundle.

    The tokenizer is flattened into the bundle root so both the AR stage (which
    owns tokenization) and ``_load_m5_tokenizer`` find it without relying on a
    subdirectory convention.
    """
    source = _resolve_source(src)
    for name in _REQUIRED:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Source bundle is missing {name}: {source}")

    out = Path(dst).expanduser().resolve()
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"Destination {out} is not empty; pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
    vocab_size = raw.get("text_vocab_size") or _vocab_size(source)
    if vocab_size is None:
        raise ValueError("Cannot determine text_vocab_size: source has neither text_vocab_size nor a tokenizer/ bundle")

    config = {
        "model_type": "m5_tts",
        "architectures": ["M5TTSForGeneration"],
        "backbone_flavor": raw.get("backbone_flavor", "llama-30M"),
        "decoder_flavor": raw.get("decoder_flavor", "llama-20M"),
        "text_vocab_size": int(vocab_size),
        "audio_vocab_size": int(raw.get("audio_vocab_size", 2051)),
        "audio_num_codebooks": int(raw.get("audio_num_codebooks", 16)),
        "use_codebooks": int(raw.get("use_codebooks", raw.get("audio_num_codebooks", 16))),
        "sample_rate": int(raw.get("sample_rate", 24000)),
        "frame_rate": float(raw.get("frame_rate", 12.5)),
        "max_sequence_length": int(raw.get("max_sequence_length", 2048)),
    }
    if codec:
        config["codec_model_path"] = codec
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(source / "model.safetensors", out / "model.safetensors")
    for optional in ("conditioning.json", "generation_config.json"):
        if (source / optional).is_file():
            shutil.copy2(source / optional, out / optional)

    tokenizer_dir = source / "tokenizer"
    if tokenizer_dir.is_dir():
        (out / "tokenizer").mkdir(exist_ok=True)
        for name in _TOKENIZER_FILES:
            candidate = tokenizer_dir / name
            if candidate.is_file():
                shutil.copy2(candidate, out / name)
                shutil.copy2(candidate, out / "tokenizer" / name)

    print(f"Wrote vLLM-Omni M5-TTS bundle to {out}")
    print(json.dumps(config, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="Upstream M5 bundle: HF repo id or local directory")
    parser.add_argument("--dst", required=True, help="Output directory for the converted bundle")
    parser.add_argument(
        "--codec",
        default=None,
        help="Speech codec path/id to record (default: ASLP-lab/M5-TTS-Audio-Tokenizer at load time)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite a non-empty destination")
    args = parser.parse_args()
    convert(args.src, args.dst, codec=args.codec, force=args.force)


if __name__ == "__main__":
    main()
