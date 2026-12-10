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

from . import m5_tts_fused as fused

_TEMPERATURE_FLOOR = 1e-5
_WARMUP_ITERATIONS = 3

_MAX_CACHED_TOP_K = 2


def _gumbel_noise(shape: tuple[int, ...], generator: torch.Generator | None, device: torch.device) -> torch.Tensor:
    """``-log(-log(U))`` on ``(0, 1]`` -- the Gumbel(0, 1) trick."""
    u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
    return -torch.log(-torch.log(u.clamp_min(1e-7)))


class M5DepthGraphRunner:
    """Replay the depth-decoder loop for one frame from captured graphs.

    Buffers, all shared across the captured graphs of one ``top_k``:

    * ``prefix`` -- two-position input for graph 0, ``[h_t, embed(c0)]``.
    * ``x`` -- single-position input for the remaining graphs; each writes the
      embedding its successor consumes.
    * ``codes`` -- sampled ids in the ``codec_id + 1`` convention that matches
      ``sample_top_k``.
    * ``noise`` -- per-prediction Gumbel noise, refreshed once per frame outside
      the graph.
    * ``inv_temp`` -- inverse temperature, written outside the graph so it can
      vary per request without re-capture.
    * ``cache`` -- shared K/V storage; each graph writes at its own baked offset.

    ``num_graphs`` is ``num_steps - 1``: the first graph consumes the two-position
    prefix and the rest consume one position each.
    """

    def __init__(self, network, *, num_steps: int, batch_size: int = 1) -> None:
        self.network = network
        self.num_steps = int(num_steps)
        self.batch_size = int(batch_size)
        self.num_graphs = max(0, self.num_steps - 1)
        self._graphs: dict[int, list[torch.cuda.CUDAGraph]] = {}
        self._graph_order: list[int] = []

        weight = network.decoder.norm.weight
        self.device = weight.device
        self.dtype = weight.dtype
        spec = network.decoder.spec

        b = self.batch_size
        self.prefix = torch.zeros(b, 2, spec.hidden_size, device=self.device, dtype=self.dtype)
        self.x = torch.zeros(b, 1, spec.hidden_size, device=self.device, dtype=self.dtype)
        self.codes = torch.zeros(b, self.num_steps, device=self.device, dtype=torch.long)
        self.noise = torch.zeros(b, self.num_steps, network.config.audio_vocab_size, device=self.device)
        self.inv_temp = torch.ones(b, device=self.device)
        self._prefix_positions = torch.tensor([0, 1], device=self.device)
        self._positions = [torch.tensor([i], device=self.device) for i in range(2, self.num_steps + 1)]
        self.cache = network.decoder.new_cache(self.num_steps + 1, batch_size=b if b > 1 else 0)

    def _step(self, graph_index: int, top_k: int) -> None:
        """Body of one captured graph: decode, sample, re-embed.

        Graph 0 consumes positions 0..1 (context ``h_t`` plus ``embed(c0)``) and
        predicts codebook 1; every later graph consumes one position.
        """
        net = self.network
        prefix = self.prefix if self.batch_size > 1 else self.prefix[0]
        step_in = self.x if self.batch_size > 1 else self.x[0]
        if graph_index == 0:
            hidden = net.decoder(net.projection(prefix), self.cache, self._prefix_positions)
            code_index = 1
        else:
            hidden = net.decoder(net.projection(step_in), self.cache, self._positions[graph_index - 1])
            code_index = graph_index + 1

        row = hidden[-1] if self.batch_size == 1 else hidden[:, -1]
        logits = (row @ net.audio_head[code_index - 1]).float()
        if self.batch_size == 1:
            logits = logits / self.inv_temp.clamp_min(_TEMPERATURE_FLOOR)
            code = fused.sample_top_k_gumbel(logits, self.noise[0, code_index], top_k=top_k)
            self.codes[0, code_index] = code
            self.x[0].copy_(net.audio_embeddings(code + code_index * net.config.audio_vocab_size))
        else:
            logits = logits / self.inv_temp.unsqueeze(1).clamp_min(_TEMPERATURE_FLOOR)
            code = fused.sample_top_k_gumbel_batched(logits, self.noise[:, code_index], top_k=top_k)
            self.codes[:, code_index] = code
            self.x.copy_(net.audio_embeddings(code + code_index * net.config.audio_vocab_size).unsqueeze(1))

    def _cache_cursor(self, graph_index: int) -> int:
        """Where this graph writes: 0 for the two-position prefix, else 1 per step."""
        return 0 if graph_index == 0 else graph_index + 1

    def _capture(self, top_k: int) -> list[torch.cuda.CUDAGraph]:
        """Capture one graph per position, warming up on a side stream first.

        The warmup matters: the first execution of each op allocates workspaces
        that cannot come from the graph's private pool during capture, which
        invalidates the capture.
        """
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
        """Return the graphs for ``top_k``, capturing them on first use.

        The cache is bounded because ``top_k`` is client-controlled: an unbounded
        map would let a caller grow GPU memory by sweeping distinct values. The
        least recently used set is dropped (and freed) beyond
        ``_MAX_CACHED_TOP_K``; dropping a graph is safe because replay is serial.
        """
        graphs = self._graphs.get(top_k)
        if graphs is not None:
            self._graph_order.remove(top_k)
            self._graph_order.append(top_k)
            return graphs

        graphs = self._capture(top_k)
        self._graphs[top_k] = graphs
        self._graph_order.append(top_k)
        while len(self._graph_order) > _MAX_CACHED_TOP_K:
            evicted = self._graph_order.pop(0)
            self._graphs.pop(evicted, None)
        return graphs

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
        """Return all ``num_steps`` ids (``codec_id + 1``) for one frame.

        The copies here fill the static buffers the captured graphs read; they
        are the one legitimate per-frame copy for a captured region, because
        allocating fresh tensors would invalidate the graph. Each buffer is a
        handful of KiB, not an activation.
        """
        graphs = self.ensure_captured(top_k)
        if self.batch_size == 1:
            shot = _gumbel_noise((self.num_steps, self.noise.shape[-1]), generator, self.device)
            self.noise.copy_(shot)
            self.inv_temp.copy_(torch.tensor([float(temperature)], device=self.device))
            self.prefix[0, 0].copy_(last_h.reshape(-1))
            self.prefix[0, 1].copy_(self.network.audio_embeddings(c0))
            self.codes[0, 0] = c0
        else:
            shot = _gumbel_noise((self.batch_size, self.num_steps, self.noise.shape[-1]), generator, self.device)
            self.noise.copy_(shot)
            self.inv_temp.fill_(float(temperature))
            self.prefix[:, 0].copy_(last_h)
            self.prefix[:, 1].copy_(self.network.audio_embeddings(c0))
            self.codes[:, 0] = c0
        for graph in graphs:
            graph.replay()
        return self.codes[0].clone() if self.batch_size == 1 else self.codes.clone()


__all__ = ["M5DepthGraphRunner"]
