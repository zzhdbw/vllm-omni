# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reference-audio admission checks for M5-TTS.

The serving adapter runs these before the request reaches the engine. Without
them, unusable reference audio raised inside model forward, which the engine
treats as a fatal stage error: one bad request answered 500 and left the stage
dead for every subsequent request. Both the adapter and the model call this
module so the two sides cannot drift.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Codec sample rate the reference is resampled to.
TARGET_SAMPLE_RATE_HZ = 24_000


def validate_reference_audio(
    wav_list: Any,
    sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE_HZ,
) -> str | None:
    """Return an actionable error string for unusable reference audio, else ``None``.

    Checks what makes the reference unusable for cloning: empty, non-finite,
    silent, or carrying no sample above the upstream silence threshold (which
    scales with clip length exactly as ``prepare_prompt`` does).
    """
    try:
        audio = np.asarray(wav_list, dtype=np.float32)
    except (TypeError, ValueError):
        return "Reference audio must be a numeric waveform"

    if audio.size == 0:
        return "Reference audio must be nonempty"
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if not np.isfinite(audio).all():
        return "Reference audio must contain only finite samples"

    peak = float(np.abs(audio).max())
    if peak == 0.0:
        return "Reference audio must be non-silent"

    rate = int(target_sample_rate) or TARGET_SAMPLE_RATE_HZ
    normalized = audio / (peak + 1e-8)
    threshold = 0.02 if len(normalized) / rate > 10 else 0.015
    if not bool(np.any(np.abs(normalized) > threshold)):
        return "Reference audio contains no speech above the silence threshold"

    del sample_rate
    return None


__all__ = ["TARGET_SAMPLE_RATE_HZ", "validate_reference_audio"]
