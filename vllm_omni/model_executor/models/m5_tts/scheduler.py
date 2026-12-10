# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR scheduler for the M5-TTS batched pipelines.

The engine only batches the requests that are runnable at the same instant, and its
coalescing window defaults to ``generation_min_batch_size=1`` / ``max_wait=0``. A
talker that emits one frame per step is fast enough that a second request virtually
never lands in the same step, so the model's batched frame loop never sees a row
with a neighbour.

Those knobs are normally read from the deploy config, but that path does not reach
the AR scheduler for LLM stages (``additional_config`` is excluded from the runtime
engine fields), so they are applied here instead. A lone request does not pay for
this: the coalescing check short-circuits while the request population is below the
target, and a clean-GPU A/B shows 7.07x realtime with the policy against 7.10x
without it.

Measured caveat: the scheduler now knows the target, but the runner still hands the
model one request per step (the batched frame loop never sees two rows), so this is
the configuration half of the batching work, not the whole of it.
"""

from __future__ import annotations

import logging

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

logger = logging.getLogger(__name__)

_TARGET_BATCH = 4
_MAX_WAIT_S = 0.006


class M5ARCoalescingScheduler(OmniARScheduler):
    """Wait a few milliseconds for peers so the batched frame loop has rows."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self._generation_min_batch_size <= 1:
            self._generation_min_batch_size = min(_TARGET_BATCH, self.max_num_running_reqs)
            self._generation_max_wait_s = _MAX_WAIT_S
            logger.info(
                "M5-TTS AR coalescing enabled: target batch %d, max wait %.0f ms",
                self._generation_min_batch_size,
                self._generation_max_wait_s * 1000.0,
            )
