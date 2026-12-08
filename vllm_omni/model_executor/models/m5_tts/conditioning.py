# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Versioned text-conditioning format for M5-TTS.

Ported from ASLP-lab/M5-TTS ``conditioning.py`` (Apache-2.0); the control-token
order and the post-processor template are reproduced verbatim because the
checkpoint's final eight embedding rows are tied to them. Historic six-marker
vocabularies lack the speaker pair and remain loadable as a legacy prefix.

M5 does not read a bare sentence: every prompt is
``<|caption_begin|>..<|caption_end|><|accent_begin|>..<|accent_end|>
<|speaker_start|>..<|speaker_end|><|lang_begin|>..<|lang_end|>{text}`` with
BOS/EOS added exactly once by the post-processor. The eight control markers
occupy the final eight vocabulary ids in a fixed order, which is why the
embedding table has eight rows beyond the Llama-3 BPE base.

Getting this format wrong is silent: the model still speaks, just in the wrong
accent/language or with a garbled voice. Keep the delimiters byte-identical.
"""

from __future__ import annotations

from typing import Any

CONDITIONING_FORMAT = "m5-caption-accent-speaker-lang-v3"

CONTROL_TOKENS: tuple[str, ...] = (
    "<|caption_begin|>",
    "<|caption_end|>",
    "<|lang_begin|>",
    "<|lang_end|>",
    "<|accent_begin|>",
    "<|accent_end|>",
    "<|speaker_start|>",
    "<|speaker_end|>",
)

LEGACY_CONTROL_TOKENS: tuple[str, ...] = CONTROL_TOKENS[:-2]


def normalize_condition(value: Any, name: str = "condition") -> str:
    """Missing means unspecified, not neutral. Do not stringify containers."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null, got {type(value).__name__}")
    value = value.strip()
    if value.lower() in {"none", "null"}:
        return ""
    if any(marker in value for marker in CONTROL_TOKENS):
        raise ValueError(f"{name} contains a reserved conditioning delimiter")
    return value


def format_conditioned_text(
    text: str,
    speaker: int | str | None = 0,
    accent: str | None = None,
    lang: str | None = None,
    caption: str | None = None,
) -> str:
    """Render the canonical prompt prefix for one utterance."""
    if not isinstance(text, str):
        raise TypeError("Conditioned text requires raw text, not cached legacy token IDs")
    if any(marker in text for marker in CONTROL_TOKENS):
        raise ValueError("Spoken text contains a reserved conditioning delimiter")
    caption = normalize_condition(caption, "caption")
    accent = normalize_condition(accent, "accent")
    lang = normalize_condition(lang, "lang")
    if isinstance(speaker, bool) or not isinstance(speaker, (str, int, type(None))):
        raise TypeError("speaker must be an integer, string, or null")
    speaker_text = normalize_condition(None if speaker is None else str(speaker), "speaker")
    if speaker_text in ("", "0"):
        speaker_text = "None"
    return (
        f"<|caption_begin|>{caption}<|caption_end|>"
        f"<|accent_begin|>{accent}<|accent_end|>"
        f"<|speaker_start|>{speaker_text}<|speaker_end|>"
        f"<|lang_begin|>{lang}<|lang_end|>{text}"
    )


def install_control_tokens(tokenizer: Any) -> Any:
    """Append the eight control markers to a freshly loaded tokenizer.

    Mirrors upstream ``load_conditioning_tokenizer``: validate that the bundle
    already carries a full or absent marker set, append in declared order, and
    force a single-BOS/EOS template so ``encode()`` yields the exact ids the
    checkpoint was trained on.
    """
    from tokenizers import AddedToken
    from tokenizers.processors import TemplateProcessing

    before = tokenizer.get_vocab()
    existing = [token in before for token in CONTROL_TOKENS]
    allowed = (
        [False] * len(CONTROL_TOKENS),
        [True] * len(LEGACY_CONTROL_TOKENS) + [False] * 2,
        [True] * len(CONTROL_TOKENS),
    )
    if existing not in allowed:
        raise ValueError(
            "Partially installed conditioning tokens; use the original tokenizer or a complete saved bundle"
        )

    if not all(existing):
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    AddedToken(t, special=True, normalized=False, lstrip=False, rstrip=False) for t in CONTROL_TOKENS
                ]
            },
            replace_additional_special_tokens=False,
        )

    after = tokenizer.get_vocab()
    if any(after.get(token) != token_id for token, token_id in before.items()):
        raise ValueError("Adding conditioning tokens changed a pre-existing token ID")
    base_size = len(tokenizer) - len(CONTROL_TOKENS)
    if [after[t] for t in CONTROL_TOKENS] != list(range(base_size, len(tokenizer))):
        raise ValueError("Conditioning tokens must occupy the final eight vocabulary IDs in the declared order")

    if tokenizer.bos_token is None or tokenizer.eos_token is None:
        raise ValueError("M5 requires defined BOS and EOS tokens")
    bos, eos = tokenizer.bos_token, tokenizer.eos_token
    tokenizer._tokenizer.post_processor = TemplateProcessing(
        single=f"{bos}:0 $A:0 {eos}:0",
        pair=f"{bos}:0 $A:0 {eos}:0 {bos}:1 $B:1 {eos}:1",
        special_tokens=[(bos, tokenizer.bos_token_id), (eos, tokenizer.eos_token_id)],
    )
    for token in CONTROL_TOKENS:
        if tokenizer.encode(token, add_special_tokens=False) != [after[token]]:
            raise ValueError(f"Conditioning marker is not atomic: {token}")
    return tokenizer


def encode_conditioned_text(
    tokenizer: Any,
    text: str,
    speaker: int | str | None = 0,
    accent: str | None = None,
    lang: str | None = None,
    caption: str | None = None,
) -> list[int]:
    """Format then encode; BOS/EOS applied once by the post-processor."""
    return tokenizer.encode(format_conditioned_text(text, speaker, accent, lang, caption))


__all__ = [
    "CONDITIONING_FORMAT",
    "CONTROL_TOKENS",
    "LEGACY_CONTROL_TOKENS",
    "encode_conditioned_text",
    "format_conditioned_text",
    "install_control_tokens",
    "normalize_condition",
]
