# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-0 -> stage-1 payload for the two-stage M5-TTS pipeline.

The talker emits one 16-codebook frame per step under ``codes.audio``; the output
processor concatenates those frames along dim 0, so this hands the codec stage the
whole frame history for a request the same way the single-stage model feeds its own
codec.
"""

from __future__ import annotations

from typing import Any

import torch

# Frames are 16 codebooks wide; the codec stage asserts this before decoding.
_NUM_CODEBOOKS = 16


def _accumulated_codes(pooling_output: Any) -> torch.Tensor | None:
    if not isinstance(pooling_output, dict):
        return None
    codes = pooling_output.get("codes.audio")
    if codes is None:
        nested = pooling_output.get("codes")
        if isinstance(nested, dict):
            codes = nested.get("audio")
    if isinstance(codes, torch.Tensor) and codes.numel():
        return codes.reshape(-1, codes.shape[-1])
    return None


def talker2code2wav_full_payload(
    transfer_manager: Any,
    pooling_output: Any,
    request: Any,
    **_: Any,
) -> dict[str, Any]:
    """Producer-side payload: the accumulated frames plus a finish flag."""
    del transfer_manager
    request_id = str(
        getattr(request, "external_req_id", None)
        or getattr(request, "request_id", None)
        or getattr(request, "req_id", "?")
    )
    codes = _accumulated_codes(pooling_output)
    if codes is None:
        return {"codes": {"audio": torch.zeros((0, _NUM_CODEBOOKS), dtype=torch.long)}}
    if int(codes.shape[-1]) != _NUM_CODEBOOKS:
        raise ValueError(
            f"M5-TTS stage-0 payload for req={request_id} has {int(codes.shape[-1])} codebooks, "
            f"expected {_NUM_CODEBOOKS}"
        )
    finished = bool(getattr(request, "finished", False)) or bool(getattr(request, "is_finished", False))
    return {"codes": {"audio": codes.to(torch.long).contiguous()}, "finished": finished}


def talker2code2wav_token_only(
    transfer_manager: Any,
    pooling_output: Any = None,
    request: Any = None,
    **_: Any,
) -> dict[str, Any]:
    """Sync-mode placeholder: the payload itself ships through the connector."""
    del transfer_manager, pooling_output, request
    return {}
