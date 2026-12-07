"""Four independent prototype banks in shared ragged storage.

Only rank is parallelized. The original streaming update_batch recurrence,
projection GEMM shapes, collision domains and real-token selection are kept.
CUDA kernels preserve the original per-group matrix dimensions and ties.
"""

from contextlib import nullcontext
import torch

FIELDS = (
    "k_centroids",
    "v_centroids",
    "counts",
    "dispersion",
    "last_seen",
    "representatives",
    "representative_quality",
)
COUNTERS = (
    "total_collision_rejections",
    "total_rejected_margin",
    "total_rejected_k",
    "total_rejected_v",
    "total_rejected_dispersion",
)


def _gather_fallback(members, keys, values, indices):
    pairs = []
    for member, key, value, index in zip(members, keys, values, indices):
        all_keys = key if member.old_k is None else torch.cat((member.old_k, key), 1)
        all_values = (
            value if member.old_v is None else torch.cat((member.old_v, value), 1)
        )
        pairs.append(
            (all_keys.index_select(1, index), all_values.index_select(1, index))
        )
    return pairs


class BatchedSelector:

    def __init__(self, trees, *, phases=None, search_backend="exact_shapes"):
        from aptmem.tree import GlobalLatentPrototypeTree

        assert len(trees) == 4
        self.trees = trees
        self.config = trees[0].config
        self.phases = phases
        self.search_backend = search_backend

        def update_policy(config):
            return {
                k: v
                for k, v in vars(config).items()
                if k != "latent_tree_history_budget_ratio"
            }

        if any((update_policy(t.config) != update_policy(self.config) for t in trees)):
            raise ValueError(
                "Batched selector requires equal policies, not equal states"
            )
        c = self.config
        if (
            c.latent_tree_update_backend != "streaming"
            or c.latent_tree_search_backend != "exact"
            or c.latent_tree_representative_strategy != "oldest"
            or (c.latent_tree_representatives != 1)
        ):
            raise ValueError(
                "Only validated streaming/exact/oldest/single-representative policy supported"
            )
        self.arena = GlobalLatentPrototypeTree(c)
        self.arena.capture_match_records = False
        for tree in trees:
            if tree.capture_recall_assignments:
                raise ValueError(
                    "Recall recording is not supported by this inference runtime"
                )
            tree.capture_match_records = False
        self.lengths = []
        self.counter_buffer = None
        self.counter_views = None
        self.bound_fields = None

    def add_counters(self, counters):
        if self.counter_buffer is None:
            values = [[getattr(t, n) for n in COUNTERS] for t in self.trees]
            if all((isinstance(x, int) for row in values for x in row)):
                self.counter_buffer = torch.tensor(
                    values, device=counters.device, dtype=counters.dtype
                )
            else:
                self.counter_buffer = torch.stack(
                    [
                        torch.stack(
                            [
                                torch.as_tensor(
                                    x, device=counters.device, dtype=counters.dtype
                                )
                                for x in row
                            ]
                        )
                        for row in values
                    ]
                )
            self.counter_views = [
                list(row.unbind()) for row in self.counter_buffer.unbind()
            ]
        self.counter_buffer.add_(counters)
        for t, row in zip(self.trees, self.counter_views):
            for name, value in zip(COUNTERS, row):
                setattr(t, name, value)

    def phase(self, name):
        return self.phases(name) if self.phases else nullcontext()

    def node_offsets(self):
        offsets = [0]
        for n in self.lengths:
            offsets.append(offsets[-1] + n)
        return offsets

    def reserve_update(self, room):
        """Storage hook; the established compact runtime does no reservation."""

    def search_descriptors(self, kd, vd):
        return (
            self.arena._combined(kd, vd),
            self.arena._combined(self.arena.k_centroids, self.arena.v_centroids),
        )

    def after_reference_merge(self, ids):
        """Optional descriptor-cache invalidation after the CPU/reference update."""

    def pack(self):
        if self.bound_fields is not None:
            if all(
                (
                    getattr(self.arena, name) is base
                    and all(
                        (getattr(t, name) is view for t, view in zip(self.trees, views))
                    )
                    for name, base, views in self.bound_fields
                )
            ):
                return
        self.lengths = [t.node_count for t in self.trees]
        for name in FIELDS:
            parts = [getattr(t, name) for t in self.trees]
            setattr(self.arena, name, torch.cat(parts))
        self.arena._node_storage = {}
        self.arena._node_capacity = 0
        self.bind()

    def bind(self):
        offset = 0
        for t, n in zip(self.trees, self.lengths):
            for name in FIELDS:
                setattr(t, name, getattr(self.arena, name)[offset : offset + n])
            t._node_storage = {}
            t._node_capacity = 0
            offset += n
        self.bound_fields = [
            (
                name,
                getattr(self.arena, name),
                tuple((getattr(t, name) for t in self.trees)),
            )
            for name in FIELDS
        ]

    @torch.no_grad()
    def update(self, pres, values, start, descriptors=None):
        from aptmem.tree import build_latent_descriptors

        if any((t.processed_until != start for t in self.trees)):
            raise ValueError("Noncontiguous independent selector states")
        if len({x.shape for x in pres + values}) != 1:
            raise ValueError("Expected equal input shapes for independent groups")
        with self.phase("o_projection"):
            ds = (
                descriptors
                if descriptors is not None
                else [
                    build_latent_descriptors(
                        p,
                        v,
                        self.config.latent_tree_descriptor_dim,
                        self.config.latent_tree_projection_seed,
                        self.config.latent_tree_k_weight,
                    )
                    for p, v in zip(pres, values)
                ]
            )
        positions = torch.arange(start, start + pres[0].shape[1], device=pres[0].device)
        for t in self.trees:
            t.last_match_queries = t.last_match_references = t.last_match_scores = None
        if all((t.node_count for t in self.trees)):
            with self.phase("o_pack"):
                self.pack()
            self.reserve_update(len(positions))
        step = self.config.latent_tree_update_batch
        for i in range(0, len(positions), step):
            kd = torch.stack([d[0][i : i + step] for d in ds])
            vd = torch.stack([d[1][i : i + step] for d in ds])
            pos = positions[i : i + step]
            if not all((t.node_count for t in self.trees)):
                for t, k, v in zip(self.trees, kd, vd):
                    t._add_batch(k, v, pos)
                with self.phase("o_pack"):
                    self.pack()
                self.reserve_update(len(positions) - i - len(pos))
            else:
                self.add_batch(kd, vd, pos)
        for t in self.trees:
            t.processed_until = start + len(positions)

    def add_batch(self, kd, vd, pos):
        from aptmem.tree import _limit_collisions, tiled_top2_similarity

        c, arena = (self.config, self.arena)
        count = len(pos)
        offsets = self.node_offsets()
        with self.phase("o_search"):
            query, combined = self.search_descriptors(kd, vd)
            if kd.is_cuda:
                from .top2 import exact_top2

                best, local_ids, second = exact_top2(
                    query,
                    combined,
                    self.lengths,
                    c.latent_tree_search_query_block,
                    c.latent_tree_search_node_block,
                    offsets=offsets,
                    pairwise=True,
                    group_full_tiles=True,
                )
            else:
                results = [
                    tiled_top2_similarity(
                        query[r],
                        combined[offsets[r] : offsets[r] + self.lengths[r]],
                        c.latent_tree_search_query_block,
                        c.latent_tree_search_node_block,
                    )
                    for r in range(4)
                ]
                best, local_ids, second = (
                    torch.stack([x[i] for x in results]) for i in range(3)
                )
        with self.phase("o_accept_collision"):
            ids = (
                local_ids + torch.tensor(offsets[:-1], device=kd.device)[:, None]
            ).flatten()
            kflat, vflat, scores = (kd.flatten(0, 1), vd.flatten(0, 1), best.flatten())
            ks = (kflat.float() * arena.k_centroids[ids].float()).sum(-1)
            vs = (vflat.float() * arena.v_centroids[ids].float()).sum(-1)
            if kd.is_cuda:
                from .collision import accept_and_count

                accepted, counters = accept_and_count(
                    ids, scores, second.flatten(), ks, vs, arena.dispersion, c
                )
            else:
                margin = (best - second).flatten() >= c.latent_tree_min_margin
                kok, vok = (
                    ks >= c.latent_tree_min_k_similarity,
                    vs >= c.latent_tree_min_v_similarity,
                )
                dispersion = arena.dispersion[ids] <= c.latent_tree_max_dispersion
                accepted = (
                    (scores >= c.latent_tree_min_similarity)
                    & margin
                    & kok
                    & vok
                    & dispersion
                )
                before = accepted.reshape(4, count).sum(1)
                if kd.is_cuda:
                    from .collision import limit_collisions

                    accepted = limit_collisions(
                        ids,
                        scores,
                        accepted,
                        c.latent_tree_max_merges_per_node_per_batch,
                    )
                else:
                    accepted = _limit_collisions(
                        ids,
                        scores,
                        accepted,
                        c.latent_tree_max_merges_per_node_per_batch,
                    )
                counters = torch.stack(
                    (
                        before - accepted.reshape(4, count).sum(1),
                        (~margin).reshape(4, count).sum(1),
                        (~kok).reshape(4, count).sum(1),
                        (~vok).reshape(4, count).sum(1),
                        (~dispersion).reshape(4, count).sum(1),
                    ),
                    1,
                )
            if kd.is_cuda:
                from .partition import partition

                matched, unmatched, added = partition(accepted)
            else:
                matched = torch.nonzero(accepted).flatten()
                unmatched = torch.nonzero(~accepted).flatten()
                group = torch.arange(4, device=kd.device).repeat_interleave(count)
                added = torch.bincount(group[unmatched], minlength=4).tolist()
            self.add_counters(counters)
            for r, t in enumerate(self.trees):
                t.total_merged += count - added[r]
                t.total_opened += added[r]
                t.search_dot_products += count * self.lengths[r]
        with self.phase("o_merge_append"):
            positions = pos.repeat(4)
            if kd.is_cuda:
                from .merge import merge_nodes

                merge_nodes(
                    arena,
                    ids,
                    scores,
                    accepted,
                    kflat,
                    vflat,
                    pos,
                    len(matched),
                    combined_cache=getattr(self, "combined_cache", None),
                )
            else:
                arena._merge_nodes(
                    ids[matched],
                    kflat[matched],
                    vflat[matched],
                    positions[matched],
                    scores[matched],
                    ks[matched],
                    vs[matched],
                )
                self.after_reference_merge(ids[matched])
            if getattr(self, "slab_active", False):
                self.append_reserved(added, kflat, vflat, pos, unmatched)
            elif kd.is_cuda:
                from .append import append_grouped

                append_grouped(arena, self.lengths, added, kflat, vflat, pos, unmatched)
            else:
                arena._append_nodes(
                    kflat[unmatched], vflat[unmatched], positions[unmatched]
                )
                group = torch.arange(4, device=kd.device).repeat_interleave(count)
                old_group = torch.repeat_interleave(
                    torch.arange(4, device=kd.device),
                    torch.tensor(self.lengths, device=kd.device),
                    output_size=offsets[-1],
                )
                order = torch.argsort(
                    torch.cat((old_group, group[unmatched])), stable=True
                )
                for name in FIELDS:
                    setattr(arena, name, getattr(arena, name).index_select(0, order))
            arena._node_storage = {}
            arena._node_capacity = 0
            self.lengths = [n + a for n, a in zip(self.lengths, added)]
            self.bind()

    def commit(
        self,
        members,
        pres,
        keys,
        values,
        frame_tokens,
        *,
        storage_keys=None,
        storage_values=None,
        descriptors=None,
    ):
        self.update(pres, values, self.trees[0].processed_until, descriptors)
        keys = keys if storage_keys is None else storage_keys
        values = values if storage_values is None else storage_values
        physical_layout = all(
            (
                m.tree.selection_layout(
                    m.total,
                    frame_tokens,
                    available_count=len(m.old_pos) + k.shape[1] + m.recent_k.shape[1],
                )[1]
                == m.recent_k.shape[1]
                for m, k in zip(members, keys)
            )
        )
        if physical_layout:
            positions = []
            recent = []
            for m, post in zip(members, keys):
                begin = m.tree.processed_until - post.shape[1]
                positions.append(
                    torch.cat(
                        (
                            m.old_pos,
                            torch.arange(
                                begin, m.tree.processed_until, device=post.device
                            ),
                        )
                    )
                )
                recent.append(
                    torch.arange(
                        m.total - m.recent_k.shape[1], m.total, device=post.device
                    )
                )
            with self.phase("o_physical_selection"):
                selected = self.select_positions(
                    members, positions, recent, frame_tokens
                )
            with self.phase("o_gather"):
                indices = [
                    torch.searchsorted(p, s) for p, s in zip(positions, selected)
                ]
                pairs = list(zip(keys, values)) + [
                    (m.old_k, m.old_v) for m in members if m.old_k is not None
                ]
                can_fuse = all(
                    (
                        k.is_cuda
                        and k.shape[0] == 1
                        and (k.shape[2:] == (10, 128))
                        and (k.shape == v.shape)
                        and (k.stride() == v.stride())
                        for k, v in pairs
                    )
                )
                if can_fuse:
                    from .gather import gather_pairs

                    args = (
                        [m.old_k for m in members],
                        [m.old_v for m in members],
                        keys,
                        values,
                        indices,
                    )
                    kv = gather_pairs(
                        *args, rank_major=getattr(self, "rank_major_old", False)
                    )
                else:
                    kv = _gather_fallback(members, keys, values, indices)
                for m, s, (k, v) in zip(members, selected, kv):
                    m.old_pos = s
                    m.old_k = k
                    m.old_v = v
            return
        with self.phase("o_select_gather_prune"):
            for m, post, v in zip(members, keys, values):
                begin = m.tree.processed_until - post.shape[1]
                new = torch.arange(begin, m.tree.processed_until, device=post.device)
                positions = torch.cat((m.old_pos, new))
                k = post if m.old_k is None else torch.cat((m.old_k, post), 1)
                val = v if m.old_v is None else torch.cat((m.old_v, v), 1)
                recent = torch.arange(
                    m.total - m.recent_k.shape[1], m.total, device=post.device
                )
                available = torch.cat((positions, recent))
                selected = m.tree.select(
                    m.total,
                    frame_tokens,
                    available_positions=available,
                    positions_sorted=True,
                ).indices
                selected = selected[selected < m.total - m.recent_k.shape[1]]
                index = torch.searchsorted(positions, selected)
                m.old_pos = selected
                m.old_k, m.old_v = (
                    k.index_select(1, index),
                    val.index_select(1, index),
                )
                m.tree.prune_to_positions(
                    torch.cat((selected, recent)), positions_sorted=True
                )

    def selection_field(self, name):
        return getattr(self.arena, name)

    def prune_rows(self, keep, lengths):
        for name in FIELDS:
            setattr(self.arena, name, getattr(self.arena, name)[keep])
        self.lengths = lengths
        self.bind()

    def select_positions(self, members, positions, recent, frame_tokens):
        """Fuse ragged membership/fill/pin/prune with group-encoded positions.

        Per-group topk retains PyTorch's original shape/tie behavior. All other
        operations use one flat arena; position encoding prevents cross-group
        matches. No approximate search or changed budget is involved.
        """
        from aptmem.tree import _sorted_membership

        c = self.config
        device = positions[0].device
        total = members[0].total
        if not (
            c.latent_tree_representative_strategy == "oldest"
            and c.latent_tree_representatives == 1
            and (c.latent_tree_fill_backend == "uniform")
            and (c.latent_tree_count_weight_power == 0)
        ):
            raise ValueError("Unsupported physical selection policy")
        stride = total + 1
        ns = self.lengths
        group = torch.repeat_interleave(
            torch.arange(4, device=device),
            torch.tensor(ns, device=device),
            output_size=sum(ns),
        )
        reps = self.selection_field("representatives")[:, 0]
        kept = []
        chosen_counts = []
        budgets = []
        recent_starts = []
        for r, m in enumerate(members):
            budget, nt, start = m.tree.selection_layout(
                total, frame_tokens, available_count=len(positions[r]) + len(recent[r])
            )
            if nt != len(recent[r]):
                raise ValueError("Recent window differs from supported physical owner")
            budgets.append(budget)
            recent_starts.append(start)
        age = (total - 1 - self.selection_field("last_seen")).float()
        priority = (
            torch.log1p(self.selection_field("counts").float())
            + c.latent_tree_recency_weight * (1.0 - age / max(1, total))
            - c.latent_tree_dispersion_weight * self.selection_field("dispersion")
        )
        offset = 0
        for r, n in enumerate(ns):
            remaining = max(0, budgets[r] - len(recent[r]))
            rr = reps[offset : offset + n]
            pp = priority[offset : offset + n] if priority is not None else None
            if self.trees[r].processed_until > recent_starts[r]:
                valid = (rr >= 0) & (rr < recent_starts[r])
                rr = rr[valid]
                if pp is not None:
                    pp = pp[valid]
            if len(rr) > remaining:
                rr = rr[torch.topk(pp, remaining, sorted=False).indices]
            kept.append(rr + r * stride)
            chosen_counts.append(len(rr))
            offset += n
        available = torch.cat(
            [
                torch.cat((p, tail)) + r * stride
                for r, (p, tail) in enumerate(zip(positions, recent))
            ]
        )
        selected = (
            torch.cat(kept + [tail + r * stride for r, tail in enumerate(recent)])
            .sort()
            .values
        )
        if c.latent_tree_fill_budget:
            candidates = available[~_sorted_membership(available, selected)]
            candidate_groups = torch.div(candidates, stride, rounding_mode="floor")
            sizes = torch.bincount(candidate_groups, minlength=4)
            offsets = sizes.cumsum(0) - sizes
            fill_counts = [
                max(0, b - n - len(tail))
                for b, n, tail in zip(budgets, chosen_counts, recent)
            ]
            ids = []
            for r, count in enumerate(fill_counts):
                if count:
                    j = torch.arange(count, device=device)
                    ids.append(
                        offsets[r]
                        + torch.div(
                            (2 * j + 1) * sizes[r], 2 * count, rounding_mode="floor"
                        )
                    )
            if ids:
                selected = (
                    torch.cat((selected, candidates[torch.cat(ids)])).sort().values
                )
        encoded = reps + group * stride
        if c.latent_tree_pin_first_frame:
            anchors = encoded[
                reps < getattr(self, "protected_prefix_frames", 1) * frame_tokens
            ]
            extras = anchors[~_sorted_membership(anchors, selected)]
            selected = torch.cat((selected, extras)).sort().values
        keep = _sorted_membership(encoded, selected)
        new_lengths = torch.bincount(group[keep], minlength=4)
        selected_groups = torch.div(selected, stride, rounding_mode="floor")
        selected_positions = selected.remainder(stride)
        starts = torch.tensor(recent_starts, device=device)
        oldmask = selected_positions < starts[selected_groups]
        old = selected_positions[oldmask]
        old_lengths = torch.bincount(selected_groups[oldmask], minlength=4)
        counts = torch.stack((new_lengths, old_lengths)).tolist()
        self.prune_rows(keep, counts[0])
        return list(old.split(counts[1]))
