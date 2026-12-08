# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA-graph capture of the M5-TTS depth-decoder frame loop.

One M5 frame costs 8 backbone layer-steps plus 15 x 5 depth layer-steps, all at
sequence length 1 on a 512-wide model. At that size the kernels are launch
bound: eager dispatch (one Python ``nn.Module`` call per layer per step)
dominates the frame time. Capturing the depth loop turns a frame into ~15 graph
replays instead of ~90 module calls; measured 3.2x faster on an A800.

Capture strategy
----------------
The loop is unrolled into fixed-shape graphs that share one K/V buffer:

* graph 0 consumes the *two-position* prefix ``[h_t, embed(c0)]`` that upstream
  feeds, so the numerics stay identical to the eager path -- splitting it into
  two single-position calls is mathematically equivalent but changes the
  floating-point order enough to flip near-tie samples.
* graphs 1..N-2 each consume one position and emit the next codebook.

Every graph therefore has a static shape, a static cache write offset and a
static RoPE position, which is what makes capture legal. ``M5KVCache.set_length``
bakes each graph's write cursor at capture time; because all graphs share the
buffer, the K/V written by replay *i* is what replay *i+1* reads.

Sampling is Gumbel-max over a noise buffer refreshed once per frame, because
``torch.multinomial`` reads RNG state and is not graph-safe. Gumbel-max is
distributionally identical to the eager top-k + multinomial path, so the graph
changes *where* the randomness enters, not the sampling distribution.

Top-k is baked into a graph (``torch.topk`` needs a Python int), so graphs are
captured lazily per distinct ``top_k``. Temperature is a tensor, so it can vary
per request without re-capture.
"""

from __future__ import annotations

import torch

_TEMPERATURE_FLOOR = 1e-5
#: Executions of each step before capture, so lazy workspace allocation (SDPA,
#: topk) happens outside the graph instead of invalidating the capture.
_WARMUP_ITERATIONS = 3


def _gumbel_noise(shape: tuple[int, ...], generator: torch.Generator | None, device: torch.device) -> torch.Tensor:
    """``-log(-log(U))`` on ``(0, 1]`` -- the Gumbel(0, 1) trick."""
    u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
    return -torch.log(-torch.log(u.clamp_min(1e-7)))


class M5DepthGraphRunner:
    """Replay the depth-decoder loop for one frame from captured graphs."""

    def __init__(self, network, *, num_steps: int) -> None:
        self.network = network
        self.num_steps = int(num_steps)
        #: ``num_steps - 1`` predictions -> that many graphs (the first one
        #: consumes the two-position prefix).
        self.num_graphs = max(0, self.num_steps - 1)
        self._graphs: dict[int, list[torch.cuda.CUDAGraph]] = {}

        weight = network.decoder.norm.weight
        self.device = weight.device
        self.dtype = weight.dtype
        spec = network.decoder.spec

        #: Two-position prefix for graph 0: ``[h_t, embed(c0)]``.
        self.prefix = torch.zeros(2, spec.hidden_size, device=self.device, dtype=self.dtype)
        #: Single-position input for the remaining graphs; each writes the next
        #: embedding for its successor.
        self.x = torch.zeros(1, spec.hidden_size, device=self.device, dtype=self.dtype)
        #: Sampled ids, ``codec_id + 1`` convention (matching ``sample_top_k``).
        self.codes = torch.zeros(self.num_steps, device=self.device, dtype=torch.long)
        #: Per-prediction Gumbel noise, refreshed once per frame outside the graph.
        self.noise = torch.zeros(self.num_steps, network.config.audio_vocab_size, device=self.device)
        #: Inverse temperature, written outside the graph so it can vary per request.
        self.inv_temp = torch.ones(1, device=self.device)
        self._prefix_positions = torch.tensor([0, 1], device=self.device)
        self._positions = [torch.tensor([i], device=self.device) for i in range(2, self.num_steps + 1)]
        #: Shared K/V storage; each captured graph writes at its own baked offset.
        self.cache = network.decoder.new_cache(self.num_steps + 1)

    # -- one graph body --------------------------------------------------
    def _step(self, graph_index: int, top_k: int) -> None:
        net = self.network
        if graph_index == 0:
            # Positions 0..1: context h_t plus embed(c0); predicts codebook 1.
            hidden = net.decoder(net.projection(self.prefix), self.cache, self._prefix_positions)
            code_index = 1
        else:
            hidden = net.decoder(net.projection(self.x), self.cache, self._positions[graph_index - 1])
            code_index = graph_index + 1

        # Match ``sample_top_k``, which upcasts logits to float32 before any
        # temperature/top-k arithmetic. Staying in bf16 here is enough to flip
        # near-tie argmaxes against the eager path.
        logits = (hidden[-1] @ net.audio_head[code_index - 1]).float()
        logits = logits / self.inv_temp.clamp_min(_TEMPERATURE_FLOOR)
        k = min(int(top_k), logits.numel())
        if k < logits.numel():
            kth = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        code = torch.argmax(logits + self.noise[code_index])
        self.codes[code_index] = code
        self.x.copy_(net.audio_embeddings(code + code_index * net.config.audio_vocab_size))

    def _cache_cursor(self, graph_index: int) -> int:
        """Where this graph writes: 0 for the two-position prefix, else 1 per step."""
        return 0 if graph_index == 0 else graph_index + 1

    # -- capture ---------------------------------------------------------
    def _capture(self, top_k: int) -> list[torch.cuda.CUDAGraph]:
        # Warmup on a side stream: the first execution of each op allocates
        # workspaces that cannot be allocated from the graph's private pool
        # during capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(_WARMUP_ITERATIONS):
                for graph_index in range(self.num_graphs):
                    self.cache.set_length(self._cache_cursor(graph_index))
                    self._step(graph_index, top_k)
        torch.cuda.current_stream().wait_stream(side)
        torch.accelerator.synchronize()

        graphs: list[torch.cuda.CUDAGraph] = []
        for graph_index in range(self.num_graphs):
            self.cache.set_length(self._cache_cursor(graph_index))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._step(graph_index, top_k)
            graphs.append(graph)
        return graphs

    def ensure_captured(self, top_k: int) -> list[torch.cuda.CUDAGraph]:
        graphs = self._graphs.get(top_k)
        if graphs is None:
            graphs = self._capture(top_k)
            self._graphs[top_k] = graphs
        return graphs

    # -- replay ----------------------------------------------------------
    @torch.inference_mode()
    def run(
        self,
        last_h: torch.Tensor,
        c0: torch.Tensor,
        *,
        top_k: int,
        temperature: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """Return all ``num_steps`` ids (``codec_id + 1``) for one frame."""
        graphs = self.ensure_captured(top_k)
        # Every ``copy_`` below writes a *static* buffer that the captured
        # graphs read. This is the one legitimate copy per frame for a captured
        # region -- the alternative (allocating fresh tensors) invalidates the
        # graph. The buffers are a handful of KiB, not activations.
        shot = _gumbel_noise((self.num_steps, self.noise.shape[1]), generator, self.device)
        self.noise.copy_(shot)
        self.inv_temp.copy_(torch.tensor([float(temperature)], device=self.device))

        self.prefix[0].copy_(last_h.reshape(-1))
        self.prefix[1].copy_(self.network.audio_embeddings(c0))
        self.codes[0] = c0
        for graph in graphs:
            graph.replay()
        # 16 int64 ids; cloned because the caller clamps in place and the buffer
        # is overwritten by the next frame.
        return self.codes.clone()


__all__ = ["M5DepthGraphRunner"]
