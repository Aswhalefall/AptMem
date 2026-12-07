"""Online global latent-prototype association for logical KV compression.

This module intentionally has no camera, flow, epipolar, depth, or world-map
dependency.  It tests a narrower hypothesis: two observations can be
functionally interchangeable for attention even when they are not the same
physical point.

Finalized pre-RoPE K and V tokens are projected to compact descriptors and
matched against every historical prototype with tiled matrix multiplication.
High-confidence matches update descriptor centroids and multiplicities; weak
matches open new nodes.  Attention always receives real observed K/V tokens at
their original RoPE positions rather than synthetic averaged tokens.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

_PROJECTION_CACHE: Dict[
    Tuple[int, int, int, str, int | None, torch.dtype], torch.Tensor
] = {}


def _projection_matrix(
    input_dim: int,
    output_dim: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a shared deterministic Rademacher projection."""
    key = (input_dim, output_dim, seed, device.type, device.index, dtype)
    matrix = _PROJECTION_CACHE.get(key)
    if matrix is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        signs = (
            torch.randint(
                0,
                2,
                (input_dim, output_dim),
                generator=generator,
                dtype=torch.int8,
            )
            .float()
            .mul_(2)
            .sub_(1)
        )
        matrix = signs.mul_(1.0 / math.sqrt(output_dim)).to(device=device, dtype=dtype)
        _PROJECTION_CACHE[key] = matrix
    return matrix


def build_latent_descriptors(
    k_pre: torch.Tensor,
    values: torch.Tensor,
    descriptor_dim: int,
    seed: int,
    k_weight: float = 0.70,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build separate normalized K and V descriptors for ``[1,T,H,D]`` KV."""
    if k_pre.ndim != 4 or values.shape != k_pre.shape or k_pre.shape[0] != 1:
        raise ValueError("latent prototype descriptors require matching [1,T,H,D] K/V")
    if descriptor_dim < 4:
        raise ValueError("latent_tree_descriptor_dim must be at least 4")
    # CUDA half GEMM is substantially cheaper than retaining/searching the
    # full per-head vectors. CPU keeps float32 for broad operator support.
    projection_dtype = torch.float16 if k_pre.device.type == "cuda" else torch.float32
    flat_k = k_pre[0].reshape(k_pre.shape[1], -1).to(projection_dtype)
    flat_v = values[0].reshape(values.shape[1], -1).to(projection_dtype)
    k_dim = max(2, min(descriptor_dim - 2, round(descriptor_dim * k_weight)))
    v_dim = descriptor_dim - k_dim
    k_projection = _projection_matrix(
        flat_k.shape[1],
        k_dim,
        seed,
        k_pre.device,
        projection_dtype,
    )
    v_projection = _projection_matrix(
        flat_v.shape[1],
        v_dim,
        seed + 1,
        values.device,
        projection_dtype,
    )
    # Normalizing the high-dimensional input is redundant: the projected
    # vector is normalized immediately afterward, so any positive input norm
    # cancels algebraically. Avoid two large float32 buffers and four full
    # tensor passes before the projection GEMMs.
    k_descriptor = F.normalize(flat_k @ k_projection, dim=-1, eps=1e-6)
    v_descriptor = F.normalize(flat_v @ v_projection, dim=-1, eps=1e-6)
    return k_descriptor, v_descriptor


def tiled_top2_similarity(
    queries: torch.Tensor,
    nodes: torch.Tensor,
    query_block: int = 512,
    node_block: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact cosine top-2 search without materializing ``queries @ nodes.T``.

    Both inputs must already be normalized.  The returned second score is
    ``-inf`` when the bank has only one node.
    """
    if queries.ndim != 2 or nodes.ndim != 2 or queries.shape[1] != nodes.shape[1]:
        raise ValueError("queries and nodes must be compatible 2-D tensors")
    if query_block < 1 or node_block < 1:
        raise ValueError("search block sizes must be positive")
    count = queries.shape[0]
    if count == 0 or nodes.shape[0] == 0:
        return (
            queries.new_full((count,), -torch.inf, dtype=torch.float32),
            torch.full((count,), -1, dtype=torch.long, device=queries.device),
            queries.new_full((count,), -torch.inf, dtype=torch.float32),
        )
    all_scores = []
    all_indices = []
    all_second = []
    for query_start in range(0, count, query_block):
        query = queries[query_start : query_start + query_block]
        best = torch.full(
            (query.shape[0], 2),
            -torch.inf,
            dtype=torch.float32,
            device=query.device,
        )
        best_indices = torch.full(
            (query.shape[0], 2), -1, dtype=torch.long, device=query.device
        )
        for node_start in range(0, nodes.shape[0], node_block):
            node = nodes[node_start : node_start + node_block]
            similarity = (query @ node.t()).float()
            local_k = min(2, similarity.shape[1])
            local_scores, local_indices = similarity.topk(local_k, dim=1)
            local_indices = local_indices + node_start
            candidates = torch.cat([best, local_scores], dim=1)
            candidate_indices = torch.cat([best_indices, local_indices], dim=1)
            best, order = candidates.topk(2, dim=1)
            best_indices = candidate_indices.gather(1, order)
        all_scores.append(best[:, 0])
        all_indices.append(best_indices[:, 0])
        all_second.append(best[:, 1])
    return (torch.cat(all_scores), torch.cat(all_indices), torch.cat(all_second))


def coarse_rerank_top2(
    queries, nodes, *, coarse_dim=24, candidates=128, query_block=512
):
    """Experimental approximate shortlist; fine scores use original descriptors.

    Evenly spaced coordinates span both K/V components. A large margin in the
    shortlist is not a certificate that the global second neighbor was found.
    """
    if nodes.shape[0] <= candidates or queries.shape[0] == 0:
        return tiled_top2_similarity(queries, nodes, query_block=query_block)
    dimensions = (
        torch.linspace(0, queries.shape[1] - 1, coarse_dim, device=queries.device)
        .round()
        .long()
    )
    coarse_nodes = F.normalize(nodes[:, dimensions], dim=-1, eps=1e-6)
    best, ids, second = [], [], []
    for begin in range(0, queries.shape[0], query_block):
        query = queries[begin : begin + query_block]
        coarse_query = F.normalize(query[:, dimensions], dim=-1, eps=1e-6)
        # One coarse matrix per query block; no repeated per-tile top-128 merges.
        shortlist = (coarse_query @ coarse_nodes.T).topk(candidates, dim=1).indices
        fine = (
            torch.bmm(query[:, None, :], nodes[shortlist].transpose(1, 2))
            .squeeze(1)
            .float()
        )
        scores, order = fine.topk(2, dim=1)
        best.append(scores[:, 0])
        second.append(scores[:, 1])
        ids.append(shortlist.gather(1, order[:, :1]).squeeze(1))
    return torch.cat(best), torch.cat(ids), torch.cat(second)


def stable_fill_subset(candidates, count, seed):
    """Fixed stateless priority; budget changes do not resample bin centers."""
    if count <= 0:
        return candidates[:0]
    if count >= len(candidates):
        return candidates
    # A permutation modulo a large prime: unique priorities for positions
    # below the modulus, with deterministic positional tie breaking beyond it.
    modulus = 2147483647
    priority = (
        (candidates.remainder(modulus) + int(seed) % modulus) * 1103515245
    ).remainder(modulus)
    order = torch.argsort(priority, stable=True)
    return candidates[order[:count]]


def _limit_collisions(
    node_ids: torch.Tensor,
    scores: torch.Tensor,
    accepted: torch.Tensor,
    maximum: int,
) -> torch.Tensor:
    """Keep the highest scoring ``maximum`` observations for each node."""
    if maximum <= 0:
        return accepted
    candidates = torch.nonzero(accepted, as_tuple=False).flatten()
    if len(candidates) == 0:
        return accepted
    by_score = torch.argsort(scores[candidates], descending=True, stable=True)
    candidates = candidates[by_score]
    by_node = torch.argsort(node_ids[candidates], stable=True)
    candidates = candidates[by_node]
    sorted_nodes = node_ids[candidates]
    starts = torch.ones_like(sorted_nodes, dtype=torch.bool)
    starts[1:] = sorted_nodes[1:] != sorted_nodes[:-1]
    positions = torch.arange(len(candidates), device=node_ids.device)
    group_starts = torch.where(starts, positions, torch.zeros_like(positions))
    group_starts = torch.cummax(group_starts, dim=0).values
    rank = positions - group_starts
    keep = candidates[rank < maximum]
    limited = torch.zeros_like(accepted)
    limited[keep] = True
    return limited


def _uniform_subset(candidates: torch.Tensor, count: int) -> torch.Tensor:
    """Select a deterministic, evenly distributed subset from sorted positions."""
    if count <= 0:
        return candidates[:0]
    if count >= len(candidates):
        return candidates
    # Bin centers avoid the strong temporal/spatial suffix bias of candidates[-N:].
    indices = torch.div(
        (2 * torch.arange(count, device=candidates.device) + 1) * len(candidates),
        2 * count,
        rounding_mode="floor",
    )
    return candidates[indices]


def _sorted_membership(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Membership in a sorted 1-D bank, without sorting/uniquing the queries.

    Queries can contain duplicates and -1 representative sentinels. Work and
    scratch depend on the resident bank, never the absolute rollout horizon.
    """
    if positions.numel() == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    slots = torch.searchsorted(positions, values.contiguous())
    return (slots < positions.numel()) & (
        positions[slots.clamp(max=positions.numel() - 1)] == values
    )


def _grouped_observation_sums(k_descriptor, v_descriptor, similarities, inverse, hits):
    """Sum observations in a fixed order instead of racing float CUDA atomics.

    Autocast normalizes descriptors in float32. Even a few accepted observations
    can then produce different last bits with index_add_, eventually perturbing
    threshold decisions. Unique-node counts already partition all input rows,
    so the segment reduction does not need a second device-side validation.
    """
    order = torch.argsort(inverse, stable=True)
    sums = torch.segment_reduce(
        torch.cat(
            [
                k_descriptor.float(),
                v_descriptor.float(),
                (1.0 - similarities.float())[:, None],
            ],
            dim=1,
        ).index_select(0, order),
        "sum",
        lengths=hits,
        unsafe=True,
    )
    return (
        sums[:, : k_descriptor.shape[1]],
        sums[:, k_descriptor.shape[1] : -1],
        sums[:, -1],
    )


@dataclass
class LatentPrototypeSelection:
    indices: torch.Tensor
    log_weights: torch.Tensor
    metadata: Dict[str, object]


class GlobalLatentPrototypeTree:
    """Incremental, position-agnostic prototype bank owned by one attention layer."""

    def __init__(self, config):
        self.config = config
        self.processed_until = 0
        self.k_centroids: torch.Tensor | None = None
        self.v_centroids: torch.Tensor | None = None
        self.counts: torch.Tensor | None = None
        self.dispersion: torch.Tensor | None = None
        self.last_seen: torch.Tensor | None = None
        self.representatives: torch.Tensor | None = None
        self.representative_quality: torch.Tensor | None = None
        self.total_merged = 0
        self.total_opened = 0
        self.total_rejected_margin = 0
        self.total_rejected_k = 0
        self.total_rejected_v = 0
        self.total_rejected_dispersion = 0
        self.total_collision_rejections = 0
        self.search_seconds = 0.0
        self.project_seconds = 0.0
        self.search_dot_products = 0
        self.last_match_queries: torch.Tensor | None = None
        self.last_match_references: torch.Tensor | None = None
        self.last_match_scores: torch.Tensor | None = None
        # Inference owners disable optional per-match diagnostics.
        self.capture_match_records = True
        self._node_storage: Dict[str, torch.Tensor] = {}
        self._node_capacity = 0
        self.capture_recall_assignments = False
        self.recall_node_ids = None
        self.recall_assignment_batches = []

    @property
    def node_count(self) -> int:
        return 0 if self.counts is None else int(self.counts.shape[0])

    def _combined(self, k_descriptor: torch.Tensor, v_descriptor: torch.Tensor):
        k_weight = float(self.config.latent_tree_k_weight)
        return F.normalize(
            torch.cat(
                [
                    k_descriptor * math.sqrt(k_weight),
                    v_descriptor * math.sqrt(1.0 - k_weight),
                ],
                dim=-1,
            ),
            dim=-1,
            eps=1e-6,
        )

    def _random_priority(self, positions: torch.Tensor) -> torch.Tensor:
        """Stateless reservoir priority, deterministic across ranks and runs."""
        seed = int(self.config.latent_tree_projection_seed)
        hashed = (
            positions.to(torch.int64) * 1103515245 + seed * 12345 + 1013904223
        ).bitwise_and(0x7FFFFFFF)
        return hashed.float() / float(0x7FFFFFFF)

    def _append_nodes(
        self,
        k_descriptor: torch.Tensor,
        v_descriptor: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        count = len(positions)
        if count == 0:
            return
        if self.capture_recall_assignments:
            # Birth token position is monotonic and never reused after pruning.
            self.recall_node_ids = (
                positions.clone()
                if self.recall_node_ids is None
                else torch.cat([self.recall_node_ids, positions])
            )
        device = k_descriptor.device
        representatives = int(self.config.latent_tree_representatives)
        new_representatives = torch.full(
            (count, representatives), -1, dtype=torch.long, device=device
        )
        new_representatives[:, 0] = positions
        new_quality = torch.full(
            (count, representatives),
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        if self.config.latent_tree_representative_strategy == "random":
            new_quality[:, 0] = self._random_priority(positions)
        else:
            new_quality[:, 0] = 1.0
        ones = torch.ones(count, dtype=torch.long, device=device)
        zeros = torch.zeros(count, dtype=torch.float32, device=device)
        if device.type == "cuda" and self.node_count + count <= 32768:
            # At small banks launch/host overhead dominates bytes copied.
            # Preserve the native-cat path measured faster at 16K nodes; the
            # larger-bank/CPU path below uses amortized geometric growth.
            if self.k_centroids is None:
                self.k_centroids = k_descriptor.clone()
                self.v_centroids = v_descriptor.clone()
                self.counts = ones
                self.dispersion = zeros
                self.last_seen = positions.clone()
                self.representatives = new_representatives
                self.representative_quality = new_quality
            else:
                self.k_centroids = torch.cat([self.k_centroids, k_descriptor])
                self.v_centroids = torch.cat([self.v_centroids, v_descriptor])
                self.counts = torch.cat([self.counts, ones])
                self.dispersion = torch.cat([self.dispersion, zeros])
                self.last_seen = torch.cat([self.last_seen, positions])
                self.representatives = torch.cat(
                    [self.representatives, new_representatives]
                )
                self.representative_quality = torch.cat(
                    [self.representative_quality, new_quality]
                )
            self._node_storage = {}
            self._node_capacity = 0
            self.total_opened += count
            return
        additions = {
            "k_centroids": k_descriptor,
            "v_centroids": v_descriptor,
            "counts": ones,
            "dispersion": zeros,
            "last_seen": positions,
            "representatives": new_representatives,
            "representative_quality": new_quality,
        }
        begin = self.node_count
        end = begin + count
        # foreach requires a homogeneous dtype for its fused CUDA path.
        # Mixing descriptor halves, float metadata and integer positions
        # silently falls back to seven separate copy kernels.
        groups = (
            ("k_centroids", "v_centroids"),
            ("dispersion", "representative_quality"),
            ("counts", "last_seen", "representatives"),
        )
        if end > self._node_capacity:
            # Geometric growth makes repeated appends amortized O(new nodes),
            # instead of copying the entire bank seven times per micro-batch.
            capacity = max(end, max(1, self._node_capacity) * 2)
            storage = {}
            for name, new in additions.items():
                arena = new.new_empty((capacity, *new.shape[1:]))
                storage[name] = arena
            if begin:
                for names in groups:
                    torch._foreach_copy_(
                        [storage[name][:begin] for name in names],
                        [getattr(self, name) for name in names],
                    )
            self._node_storage = storage
            self._node_capacity = capacity
        for names in groups:
            torch._foreach_copy_(
                [self._node_storage[name][begin:end] for name in names],
                [additions[name] for name in names],
            )
        for name in additions:
            arena = self._node_storage[name]
            setattr(self, name, arena[:end])
        self.total_opened += count

    def _merge_nodes(
        self,
        node_ids: torch.Tensor,
        k_descriptor: torch.Tensor,
        v_descriptor: torch.Tensor,
        positions: torch.Tensor,
        similarities: torch.Tensor,
        k_similarities: torch.Tensor,
        v_similarities: torch.Tensor,
    ) -> None:
        if len(node_ids) == 0:
            return
        unique, inverse, hits = torch.unique(
            node_ids, sorted=True, return_inverse=True, return_counts=True
        )
        if k_descriptor.is_cuda:
            k_sum, v_sum, residual_sum = _grouped_observation_sums(
                k_descriptor,
                v_descriptor,
                similarities,
                inverse,
                hits,
            )
        else:
            k_sum = torch.zeros(
                (len(unique), k_descriptor.shape[1]),
                dtype=torch.float32,
                device=k_descriptor.device,
            )
            v_sum = torch.zeros(
                (len(unique), v_descriptor.shape[1]),
                dtype=torch.float32,
                device=v_descriptor.device,
            )
            k_sum.index_add_(0, inverse, k_descriptor.float())
            v_sum.index_add_(0, inverse, v_descriptor.float())
            residual_sum = torch.zeros(
                len(unique),
                dtype=torch.float32,
                device=node_ids.device,
            )
            residual_sum.index_add_(0, inverse, 1.0 - similarities.float())
        old_counts = self.counts[unique].float()
        new_counts = old_counts + hits.float()
        old_k = self.k_centroids[unique].float()
        old_v = self.v_centroids[unique].float()
        new_k = F.normalize(old_k * old_counts[:, None] + k_sum, dim=-1, eps=1e-6).to(
            self.k_centroids.dtype
        )
        new_v = F.normalize(old_v * old_counts[:, None] + v_sum, dim=-1, eps=1e-6).to(
            self.v_centroids.dtype
        )
        strategy = self.config.latent_tree_representative_strategy
        if strategy not in {"oldest", "latest", "random"}:
            k_centroid_shift = (old_k * new_k.float()).sum(-1).clamp(0.0, 1.0)
            v_centroid_shift = (old_v * new_v.float()).sum(-1).clamp(0.0, 1.0)
            centroid_shift = k_centroid_shift * float(
                self.config.latent_tree_k_weight
            ) + v_centroid_shift * (1.0 - float(self.config.latent_tree_k_weight))
        self.k_centroids[unique] = new_k
        self.v_centroids[unique] = new_v
        self.counts[unique] += hits

        self.dispersion[unique] = (
            self.dispersion[unique] * old_counts + residual_sum
        ) / new_counts
        latest = torch.full(
            (len(unique),), -1, dtype=torch.long, device=node_ids.device
        )
        latest.scatter_reduce_(0, inverse, positions, reduce="amax", include_self=True)
        self.last_seen[unique] = torch.maximum(self.last_seen[unique], latest)

        best_scores = torch.ones(
            len(unique), dtype=torch.float32, device=node_ids.device
        )
        if strategy == "latest":
            self.representatives[unique, 0] = latest
            self.representative_quality[unique, 0] = 1.0
        elif strategy != "oldest":
            if strategy == "random":
                candidate_scores = self._random_priority(positions)
                quality_shift = None
            elif strategy == "k_medoid":
                candidate_scores = k_similarities.float()
                quality_shift = k_centroid_shift
            elif strategy == "v_medoid":
                candidate_scores = v_similarities.float()
                quality_shift = v_centroid_shift
            else:
                candidate_scores = similarities.float()
                quality_shift = centroid_shift
            if quality_shift is not None:
                # The stored observation was scored against the previous centroid.
                self.representative_quality[unique, 0] *= quality_shift
            best_scores = torch.full(
                (len(unique),),
                -torch.inf,
                dtype=torch.float32,
                device=node_ids.device,
            )
            best_scores.scatter_reduce_(
                0, inverse, candidate_scores, reduce="amax", include_self=True
            )
            candidate_mask = candidate_scores == best_scores[inverse]
            candidate_positions = torch.where(
                candidate_mask, positions, torch.full_like(positions, -1)
            )
            best_positions = torch.full_like(latest, -1)
            best_positions.scatter_reduce_(
                0, inverse, candidate_positions, reduce="amax", include_self=True
            )
            replace = best_scores > self.representative_quality[unique, 0]
            replace_nodes = unique[replace]
            self.representatives[replace_nodes, 0] = best_positions[replace]
            self.representative_quality[replace_nodes, 0] = best_scores[replace]

        # An optional second real token follows the newest accepted appearance,
        # preserving two positional/view modes without averaging post-RoPE KV.
        if self.representatives.shape[1] > 1:
            distinct = latest != self.representatives[unique, 0]
            distinct_nodes = unique[distinct]
            self.representatives[distinct_nodes, 1] = latest[distinct]
            self.representative_quality[distinct_nodes, 1] = best_scores[distinct]
        self.total_merged += len(node_ids)

    def _add_batch(
        self,
        k_descriptor: torch.Tensor,
        v_descriptor: torch.Tensor,
        positions: torch.Tensor,
        collision_batch_size: int | None = None,
    ) -> Dict[str, int]:
        if self.node_count == 0:
            self._append_nodes(k_descriptor, v_descriptor, positions)
            if self.capture_recall_assignments:
                self.recall_assignment_batches.append(positions.clone())
            return {"merged": 0, "opened": len(positions), "collisions": 0}
        query = self._combined(k_descriptor, v_descriptor)
        nodes = self._combined(self.k_centroids, self.v_centroids)
        self.search_dot_products += int(query.shape[0] * nodes.shape[0])
        search_started = time.perf_counter()
        if self.config.latent_tree_search_backend == "coarse_rerank":
            best, node_ids, second = coarse_rerank_top2(
                query,
                nodes,
                coarse_dim=self.config.latent_tree_coarse_dim,
                candidates=self.config.latent_tree_coarse_candidates,
                query_block=self.config.latent_tree_search_query_block,
            )
        else:
            best, node_ids, second = tiled_top2_similarity(
                query,
                nodes,
                query_block=int(self.config.latent_tree_search_query_block),
                node_block=int(self.config.latent_tree_search_node_block),
            )
        self.search_seconds += time.perf_counter() - search_started
        k_scores = (k_descriptor.float() * self.k_centroids[node_ids].float()).sum(-1)
        v_scores = (v_descriptor.float() * self.v_centroids[node_ids].float()).sum(-1)
        margin_ok = (best - second) >= float(self.config.latent_tree_min_margin)
        k_ok = k_scores >= float(self.config.latent_tree_min_k_similarity)
        v_ok = v_scores >= float(self.config.latent_tree_min_v_similarity)
        dispersion_ok = self.dispersion[node_ids] <= float(
            self.config.latent_tree_max_dispersion
        )
        accepted = (
            (best >= float(self.config.latent_tree_min_similarity))
            & margin_ok
            & k_ok
            & v_ok
            & dispersion_ok
        )
        before_collision = accepted.sum()
        maximum = int(self.config.latent_tree_max_merges_per_node_per_batch)
        if collision_batch_size is None:
            accepted = _limit_collisions(node_ids, best, accepted, maximum)
        else:
            # Preserve the configured cap for each original 512-token group;
            # do not accidentally impose four merges per entire chunk.
            accepted = torch.cat(
                [
                    _limit_collisions(
                        node_ids[i : i + collision_batch_size],
                        best[i : i + collision_batch_size],
                        accepted[i : i + collision_batch_size],
                        maximum,
                    )
                    for i in range(0, len(positions), collision_batch_size)
                ]
            )
        # Preserve the public integer counters with one device-to-host transfer.
        collision_rejections, rejected_margin, rejected_k, rejected_v, rejected_d = (
            torch.stack(
                [
                    before_collision - accepted.sum(),
                    (~margin_ok).sum(),
                    (~k_ok).sum(),
                    (~v_ok).sum(),
                    (~dispersion_ok).sum(),
                ]
            ).tolist()
        )
        self.total_rejected_margin += rejected_margin
        self.total_rejected_k += rejected_k
        self.total_rejected_v += rejected_v
        self.total_rejected_dispersion += rejected_d
        self.total_collision_rejections += collision_rejections
        matched = torch.nonzero(accepted, as_tuple=False).flatten()
        unmatched = torch.nonzero(~accepted, as_tuple=False).flatten()
        if self.capture_match_records and len(matched):
            references = self.representatives[node_ids[matched], 0].clone()
            queries = positions[matched].clone()
            match_scores = best[matched].clone()
            if self.last_match_queries is None:
                self.last_match_queries = queries
                self.last_match_references = references
                self.last_match_scores = match_scores
            else:
                self.last_match_queries = torch.cat([self.last_match_queries, queries])
                self.last_match_references = torch.cat(
                    [self.last_match_references, references]
                )
                self.last_match_scores = torch.cat(
                    [self.last_match_scores, match_scores]
                )
        if self.capture_recall_assignments:
            assigned = positions.clone()
            assigned[matched] = self.recall_node_ids[node_ids[matched]]
            self.recall_assignment_batches.append(assigned)
        self._merge_nodes(
            node_ids[matched],
            k_descriptor[matched],
            v_descriptor[matched],
            positions[matched],
            best[matched],
            k_scores[matched],
            v_scores[matched],
        )
        self._append_nodes(
            k_descriptor[unmatched], v_descriptor[unmatched], positions[unmatched]
        )
        return {
            "merged": len(matched),
            "opened": len(unmatched),
            "collisions": collision_rejections,
        }

    def update(
        self,
        historical_k_pre: torch.Tensor,
        historical_v: torch.Tensor,
        current_start: int,
    ) -> Dict[str, object]:
        """Commit only the newly finalized interval ``processed_until:current_start``."""
        if current_start < self.processed_until:
            raise ValueError(
                "latent prototype history moved backwards; reset rollout state"
            )
        if historical_k_pre.shape[1] < current_start:
            raise ValueError("historical K/V do not cover current_start")
        begin = self.processed_until
        if begin == current_start:
            return {"new_tokens": 0, "merged": 0, "opened": 0, "collisions": 0}
        return self.update_chunk(
            historical_k_pre[:, begin:current_start],
            historical_v[:, begin:current_start],
            start_position=begin,
        )

    def update_chunk(
        self,
        k_pre: torch.Tensor,
        values: torch.Tensor,
        start_position: int,
        *,
        descriptors=None,
    ) -> Dict[str, object]:
        """Commit one contiguous finalized chunk without retaining dense history."""
        if start_position != self.processed_until:
            raise ValueError(
                "latent prototype chunks must be committed contiguously "
                f"(expected {self.processed_until}, got {start_position})"
            )
        if k_pre.ndim != 4 or values.shape != k_pre.shape:
            raise ValueError("latent prototype chunks require matching [1,T,H,D] K/V")
        self.recall_assignment_batches = []
        begin = start_position
        current_start = begin + k_pre.shape[1]
        self.last_match_queries = None
        self.last_match_references = None
        self.last_match_scores = None
        project_started = time.perf_counter()
        if descriptors is None:
            k_descriptor, v_descriptor = build_latent_descriptors(
                k_pre,
                values,
                int(self.config.latent_tree_descriptor_dim),
                int(self.config.latent_tree_projection_seed),
                float(self.config.latent_tree_k_weight),
            )
        else:
            dim = self.config.latent_tree_descriptor_dim
            kd = max(2, min(dim - 2, round(dim * self.config.latent_tree_k_weight)))
            k_descriptor, v_descriptor = descriptors
            if (
                k_descriptor.shape != (k_pre.shape[1], kd)
                or v_descriptor.shape != (k_pre.shape[1], dim - kd)
                or any(t.device != k_pre.device for t in descriptors)
            ):
                raise ValueError("Invalid precomputed descriptors")
        self.project_seconds += time.perf_counter() - project_started
        positions = torch.arange(
            begin, current_start, dtype=torch.long, device=k_pre.device
        )
        merged = opened = collisions = 0
        batch_size = int(self.config.latent_tree_update_batch)
        snapshot = (
            self.config.latent_tree_update_backend == "chunk_snapshot"
            and self.node_count > 0
        )
        update_size = len(positions) if snapshot else batch_size
        for start in range(0, len(positions), max(1, update_size)):
            result = self._add_batch(
                k_descriptor[start : start + update_size],
                v_descriptor[start : start + update_size],
                positions[start : start + update_size],
                collision_batch_size=batch_size if snapshot else None,
            )
            merged += result["merged"]
            opened += result["opened"]
            collisions += result["collisions"]
        self.processed_until = current_start
        return {
            "new_tokens": current_start - begin,
            "merged": merged,
            "opened": opened,
            "collisions": collisions,
        }

    def prepare_for_physical_selection(
        self,
        recent_start: int,
        selected_positions: torch.Tensor,
        *,
        positions_sorted: bool = False,
    ) -> None:
        """Reconcile representatives with the already selected physical KV.

        Preserve the strategy-selected representative whenever it survived. Only
        nodes with no surviving representative fall back to their selected exact
        recent observation. Running this after selection prevents recent protection
        from silently turning every strategy into ``latest``.
        """
        if self.node_count == 0:
            return
        if not positions_sorted:
            selected_positions = selected_positions.sort().values
        representative_available = _sorted_membership(
            self.representatives, selected_positions
        ).any(dim=1)
        recent_fallback = (
            (~representative_available)
            & (self.last_seen >= recent_start)
            & _sorted_membership(self.last_seen, selected_positions)
        )
        self.representatives[recent_fallback, 0] = self.last_seen[recent_fallback]
        strategy = self.config.latent_tree_representative_strategy
        if strategy == "random":
            fallback_quality = self._random_priority(self.last_seen[recent_fallback])
        elif strategy in {"k_medoid", "v_medoid", "kv_medoid"}:
            # A physical fallback is not yet scored against the descriptor
            # centroid. Give it a neutral lower bound so the next observation
            # can become the online medoid.
            fallback_quality = 0.0
        else:
            fallback_quality = 1.0
        self.representative_quality[recent_fallback, 0] = fallback_quality

    def selection_layout(
        self,
        current_start: int,
        frame_seqlen: int,
        available_count: int | None = None,
        max_history_tokens: int | None = None,
    ) -> Tuple[int, int, int]:
        """Return budget, frame-aligned recent token count, and recent start."""
        target_ratio = float(self.config.latent_tree_history_budget_ratio)
        history_frames = current_start // max(1, frame_seqlen)
        full_frames = int(self.config.latent_tree_full_history_warmup_frames)
        ramp_frames = int(self.config.latent_tree_budget_ramp_frames)
        effective_ratio = target_ratio
        if full_frames > 0 or ramp_frames > 0:
            if history_frames <= full_frames:
                effective_ratio = 1.0
            elif ramp_frames > 0 and history_frames < full_frames + ramp_frames:
                progress = (history_frames - full_frames) / ramp_frames
                raised_cosine = 0.5 - 0.5 * math.cos(math.pi * progress)
                effective_ratio = 1.0 - (1.0 - target_ratio) * raised_cosine
        budget = math.ceil(current_start * effective_ratio)
        maximum = int(self.config.latent_tree_max_history_tokens)
        if maximum > 0:
            budget = min(budget, maximum)
        if max_history_tokens is not None:
            budget = min(budget, max(0, int(max_history_tokens)))
        if available_count is not None:
            budget = min(budget, available_count)
        budget = max(1, min(current_start, budget))
        requested_frames = min(
            int(self.config.latent_tree_recent_frames),
            current_start // frame_seqlen,
        )
        recent_frames = min(requested_frames, budget // frame_seqlen)
        recent_tokens = recent_frames * frame_seqlen
        return budget, recent_tokens, current_start - recent_tokens

    def prune_to_positions(
        self,
        positions: torch.Tensor,
        *,
        positions_sorted: bool = False,
    ) -> None:
        """Discard nodes whose real representatives were physically evicted."""
        if self.node_count == 0:
            return
        if not positions_sorted:
            positions = positions.sort().values
        representative_available = _sorted_membership(self.representatives, positions)
        available = representative_available.any(dim=1)
        if self.capture_recall_assignments and self.recall_node_ids is not None:
            self.recall_node_ids = self.recall_node_ids[available]
        for name in (
            "k_centroids",
            "v_centroids",
            "counts",
            "dispersion",
            "last_seen",
            "representatives",
            "representative_quality",
        ):
            # Boolean indexing already owns its result; no extra clone needed.
            setattr(self, name, getattr(self, name)[available])
        # Release high-watermark storage after physical eviction. The next
        # append grows from the pruned bank, so warmup arenas are not retained.
        self._node_storage = {}
        self._node_capacity = 0
        representative_available = representative_available[available]
        self.representatives[~representative_available] = -1
        self.representative_quality[~representative_available] = -torch.inf
        if self.representatives.shape[1] > 1:
            promote = (self.representatives[:, 0] < 0) & (
                self.representatives[:, 1] >= 0
            )
            self.representatives[promote, 0] = self.representatives[promote, 1]
            self.representative_quality[promote, 0] = self.representative_quality[
                promote, 1
            ]
            self.representatives[promote, 1] = -1
            self.representative_quality[promote, 1] = -torch.inf

    def select(
        self,
        current_start: int,
        frame_seqlen: int,
        available_positions: torch.Tensor | None = None,
        max_history_tokens: int | None = None,
        *,
        positions_sorted: bool = False,
    ) -> LatentPrototypeSelection:
        """Choose real node representatives plus an optional exact recent tail."""
        if self.node_count == 0:
            empty_indices = torch.empty(0, dtype=torch.long)
            return LatentPrototypeSelection(
                empty_indices, empty_indices.float(), self.metrics_snapshot()
            )
        device = self.counts.device
        if available_positions is not None and not positions_sorted:
            available_positions = available_positions.sort().values
        budget, recent_tokens, recent_start = self.selection_layout(
            current_start,
            frame_seqlen,
            available_count=(
                None if available_positions is None else len(available_positions)
            ),
            max_history_tokens=max_history_tokens,
        )
        recent = torch.arange(
            recent_start, current_start, dtype=torch.long, device=device
        )
        available_sorted = available_positions
        if available_positions is not None:
            recent = recent[_sorted_membership(recent, available_sorted)]
            if len(recent) != recent_tokens:
                raise RuntimeError(
                    "packed latent cache lost part of the frame-aligned recent tail"
                )

        reps = self.representatives.reshape(-1)
        rep_nodes = (
            torch.arange(self.node_count, device=device)[:, None]
            .expand_as(self.representatives)
            .reshape(-1)
        )
        valid = (reps >= 0) & (reps < recent_start)
        if available_positions is not None:
            valid &= _sorted_membership(reps, available_sorted)
        reps = reps[valid]
        rep_nodes = rep_nodes[valid]
        remaining = max(0, budget - recent_tokens)
        if len(reps) > remaining:
            age = (current_start - 1 - self.last_seen[rep_nodes]).float()
            recency = 1.0 - age / max(1, current_start)
            priority = (
                torch.log1p(self.counts[rep_nodes].float())
                + float(self.config.latent_tree_recency_weight) * recency
                - float(self.config.latent_tree_dispersion_weight)
                * self.dispersion[rep_nodes]
            )
            chosen = torch.topk(priority, remaining, sorted=False).indices
            reps = reps[chosen]
            rep_nodes = rep_nodes[chosen]

        selected = torch.cat([reps, recent])
        selected_nodes = torch.cat(
            [
                rep_nodes,
                torch.full((len(recent),), -1, dtype=torch.long, device=device),
            ]
        )
        if bool(self.config.latent_tree_fill_budget) and len(selected) < budget:
            if available_positions is None:
                occupied = torch.zeros(current_start, dtype=torch.bool, device=device)
                occupied[selected] = True
                candidates = torch.nonzero(~occupied, as_tuple=False).flatten()
            else:
                candidates = available_positions[
                    ~_sorted_membership(available_positions, selected.sort().values)
                ]
            fill = (
                stable_fill_subset(
                    candidates,
                    budget - len(selected),
                    self.config.latent_tree_projection_seed,
                )
                if self.config.latent_tree_fill_backend == "stable_hash"
                else _uniform_subset(candidates, budget - len(selected))
            )
            selected = torch.cat([selected, fill])
            selected_nodes = torch.cat(
                [
                    selected_nodes,
                    torch.full((len(fill),), -1, dtype=torch.long, device=device),
                ]
            )

        # Pin only existing node representatives, after the unchanged base
        # selection/fill. This is the audited soft-budget union, not a re-ranking.
        pinned_extra = 0
        if getattr(self.config, "latent_tree_pin_first_frame", False):
            if self.config.latent_tree_representative_strategy != "oldest":
                raise ValueError(
                    "first-frame pin requires fixed oldest representatives"
                )
            if (
                max_history_tokens is not None
                or self.config.latent_tree_max_history_tokens > 0
            ):
                raise ValueError(
                    "first-frame pin cannot silently override a physical capacity"
                )
            anchors = self.representatives[:, 0]
            anchor_nodes = torch.nonzero(
                (anchors >= 0) & (anchors < frame_seqlen), as_tuple=False
            ).flatten()
            anchors = anchors[anchor_nodes]
            if available_positions is not None and not bool(
                _sorted_membership(anchors, available_sorted).all()
            ):
                raise RuntimeError(
                    "pinned representative unavailable in physical backing"
                )
            missing = ~_sorted_membership(anchors, selected.sort().values)
            extras = anchors[missing]
            pinned_extra = len(extras)
            selected = torch.cat((selected, extras))
            selected_nodes = torch.cat((selected_nodes, anchor_nodes[missing]))

        order = torch.argsort(selected, stable=True)
        selected = selected[order]
        selected_nodes = selected_nodes[order]
        weights = torch.zeros(len(selected), dtype=torch.float32, device=device)
        node_mask = selected_nodes >= 0
        if float(self.config.latent_tree_count_weight_power) != 0 and len(reps):
            nodes = selected_nodes[node_mask]
            represented = (self.representatives[nodes] >= 0).sum(-1).clamp(min=1)
            multiplicity = self.counts[nodes].float() / represented.float()
            weights[node_mask] = multiplicity.clamp(min=1.0).log() * float(
                self.config.latent_tree_count_weight_power
            )
        metadata = self.metrics_snapshot()
        metadata.update(
            {
                "budget_tokens": budget,
                "target_history_budget_ratio": float(
                    self.config.latent_tree_history_budget_ratio
                ),
                "effective_history_budget_ratio": budget / max(1, current_start),
                "history_latent_frames": current_start // max(1, frame_seqlen),
                "full_history_warmup_frames": int(
                    self.config.latent_tree_full_history_warmup_frames
                ),
                "budget_ramp_frames": int(self.config.latent_tree_budget_ramp_frames),
                "capacity_limited": (
                    max_history_tokens is not None
                    and budget >= max(0, int(max_history_tokens))
                    and budget < current_start
                ),
                "representative_strategy": str(
                    self.config.latent_tree_representative_strategy
                ),
                "representatives_per_node": int(
                    self.config.latent_tree_representatives
                ),
                "requested_recent_frames": int(self.config.latent_tree_recent_frames),
                "effective_recent_frames": recent_tokens // frame_seqlen,
                "recent_start": recent_start,
                "recent_frame_aligned": recent_start % frame_seqlen == 0,
                "fill_policy": self.config.latent_tree_fill_backend,
                "selected_prototypes": len(reps),
                "selected_recent": recent_tokens,
                "selected_fill": len(selected)
                - len(reps)
                - recent_tokens
                - pinned_extra,
                "pinned_extra": pinned_extra,
                "pin_first_frame": bool(
                    getattr(self.config, "latent_tree_pin_first_frame", False)
                ),
            }
        )
        return LatentPrototypeSelection(selected, weights, metadata)

    def metrics_snapshot(self) -> Dict[str, object]:
        observations = self.total_opened + self.total_merged
        return {
            "enabled": True,
            "association_space": "global_latent_no_geometry",
            "processed_tokens": self.processed_until,
            "nodes": self.node_count,
            "opened": self.total_opened,
            "merged": self.total_merged,
            "merge_ratio": self.total_merged / max(1, observations),
            "mean_observations_per_node": observations / max(1, self.node_count),
            "max_observations_per_node": (
                int(self.counts.max().item()) if self.node_count else 0
            ),
            "mean_dispersion": (
                float(self.dispersion.mean().item()) if self.node_count else 0.0
            ),
            "collision_rejections": self.total_collision_rejections,
            "rejected_margin": self.total_rejected_margin,
            "rejected_k": self.total_rejected_k,
            "rejected_v": self.total_rejected_v,
            "rejected_dispersion": self.total_rejected_dispersion,
            "projection_ms_host_total": self.project_seconds * 1000.0,
            "search_ms_host_total": self.search_seconds * 1000.0,
            "search_dot_products": self.search_dot_products,
            "search_flops": (
                2
                * self.search_dot_products
                * int(self.config.latent_tree_descriptor_dim)
            ),
            "descriptor_bytes": (
                0
                if self.node_count == 0
                else self.k_centroids.numel() * self.k_centroids.element_size()
                + self.v_centroids.numel() * self.v_centroids.element_size()
            ),
            "node_storage_capacity": max(self.node_count, self._node_capacity),
            "node_state_allocated_bytes": sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    self._node_storage.values()
                    if self._node_storage
                    else (
                        getattr(self, name)
                        for name in (
                            "k_centroids",
                            "v_centroids",
                            "counts",
                            "dispersion",
                            "last_seen",
                            "representatives",
                            "representative_quality",
                        )
                    )
                )
                if tensor is not None
            ),
        }


def select_global_latent_prototype_history(
    owner,
    historical_k_pre: torch.Tensor,
    historical_v: torch.Tensor,
    current_start: int,
    frame_seqlen: int,
    config,
) -> LatentPrototypeSelection:
    """Stateful adapter used by the common cache-compression interface."""
    state = getattr(owner, "_latent_prototype_tree", None)
    if state is None:
        state = GlobalLatentPrototypeTree(config)
        owner._latent_prototype_tree = state
    update = state.update(historical_k_pre, historical_v, current_start=current_start)
    selection = state.select(current_start, frame_seqlen)
    selection.metadata["last_update"] = update
    return selection
