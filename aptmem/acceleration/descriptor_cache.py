"""Opt-in exact derived-descriptor cache on the four independent node slabs.

Only changed centroids are re-normalized after each original 512-token update.
Search dimensions, dtype, tile order and all prototype state remain unchanged.
The cache is invalidated on physical compaction/prune or external rebinding.
"""

import triton
import triton.language as tl
from .node_storage import SlabSelector


@triton.jit(
    do_not_specialize=[
        "O0",
        "O1",
        "O2",
        "O3",
        "L0",
        "L1",
        "L2",
        "L3",
        "A0",
        "A1",
        "A2",
        "A3",
    ]
)
def _append_combined(
    CACHE,
    QUERY,
    IDS,
    O0,
    O1,
    O2,
    O3,
    L0,
    L1,
    L2,
    L3,
    A0,
    A1,
    A2,
    A3,
    D: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    g = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    f = tl.arange(0, B)
    if g == 0:
        offset = O0
        n = L0
        a = A0
        start = 0
    elif g == 1:
        offset = O1
        n = L1
        a = A1
        start = A0
    elif g == 2:
        offset = O2
        n = L2
        a = A2
        start = A0 + A1
    else:
        offset = O3
        n = L3
        a = A3
        start = A0 + A1 + A2
    src = tl.load(IDS + start + r, r < a, other=0)
    value = tl.load(
        QUERY + src[:, None] * D + f[None, :],
        (r[:, None] < a) & (f[None, :] < D),
        other=0,
    )
    tl.store(
        CACHE + (offset + n + r[:, None]) * D + f[None, :],
        value,
        (r[:, None] < a) & (f[None, :] < D),
    )


class CachedSlabSelector(SlabSelector):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.combined_cache = None
        self.query_cache = None
        self.storage_stats.update(
            descriptor_full_builds=0,
            descriptor_full_rows=0,
            descriptor_reused_rows=0,
            descriptor_cache_bytes=0,
        )

    def invalidate_descriptors(self):
        self.combined_cache = None
        self.query_cache = None
        self.storage_stats["descriptor_cache_bytes"] = 0

    def pack(self):
        if not self.bound():
            self.invalidate_descriptors()
        super().pack()

    def reserve_update(self, room):
        before = self.arena.k_centroids
        was_active = self.slab_active
        super().reserve_update(room)
        if not was_active or self.arena.k_centroids is not before:
            self.invalidate_descriptors()

    def search_descriptors(self, kd, vd):
        if not self.slab_active:
            raise RuntimeError("Reserve node slabs before cached search")
        self.query_cache = self.arena._combined(kd, vd)
        if self.combined_cache is None:
            self.combined_cache = self.arena._combined(
                self.arena.k_centroids, self.arena.v_centroids
            )
            self.storage_stats["descriptor_full_builds"] += 1
            self.storage_stats["descriptor_full_rows"] += len(self.combined_cache)
            self.storage_stats["descriptor_cache_bytes"] = (
                self.combined_cache.numel() * self.combined_cache.element_size()
            )
        else:
            self.storage_stats["descriptor_reused_rows"] += sum(self.lengths)
        return (self.query_cache, self.combined_cache)

    def after_reference_merge(self, ids):
        if self.combined_cache is None or not len(ids):
            return
        unique = ids.unique()
        values = self.arena._combined(
            self.arena.k_centroids[unique], self.arena.v_centroids[unique]
        )
        self.combined_cache.index_copy_(0, unique, values)

    def append_reserved(self, added, kd, vd, pos, unmatched):
        super().append_reserved(added, kd, vd, pos, unmatched)
        if self.combined_cache is None or not sum(added):
            return
        query = self.query_cache.flatten(0, 1)
        if kd.is_cuda:
            _append_combined[4, triton.cdiv(max(added), 16)](
                self.combined_cache,
                query,
                unmatched,
                *self.node_offsets()[:4],
                *self.lengths,
                *added,
                query.shape[1],
                triton.next_power_of_2(query.shape[1]),
                16,
                num_warps=4,
            )
        else:
            cursor = 0
            for offset, n, a in zip(self.node_offsets(), self.lengths, added):
                self.combined_cache[offset + n : offset + n + a] = query[
                    unmatched[cursor : cursor + a]
                ]
                cursor += a

    def compact(self):
        self.invalidate_descriptors()
        super().compact()
