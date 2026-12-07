"""Four capacity slices: append new nodes without relocating existing groups.

Only physical addresses differ. Search still uses each group's original
matrix dimensions; compact node order is restored before ranking/pruning.
"""

import torch
import triton
import triton.language as tl
from .batched_selector import BatchedSelector, FIELDS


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
def _append_only(
    K,
    V,
    C,
    D,
    T,
    P,
    W,
    NK,
    NV,
    POS,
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
    DK: tl.constexpr,
    DV: tl.constexpr,
    Q: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    g = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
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
    valid = r < a
    src = tl.load(IDS + start + r, valid, other=0)
    dst = offset + n + r
    f = tl.arange(0, B)
    k = tl.load(
        NK + src[:, None] * DK + f[None, :], valid[:, None] & (f[None, :] < DK), other=0
    )
    v = tl.load(
        NV + src[:, None] * DV + f[None, :], valid[:, None] & (f[None, :] < DV), other=0
    )
    tl.store(K + dst[:, None] * DK + f[None, :], k, valid[:, None] & (f[None, :] < DK))
    tl.store(V + dst[:, None] * DV + f[None, :], v, valid[:, None] & (f[None, :] < DV))
    pos = tl.load(POS + src % Q, valid, other=0)
    tl.store(C + dst, 1, valid)
    tl.store(D + dst, 0.0, valid)
    tl.store(T + dst, pos, valid)
    tl.store(P + dst, pos, valid)
    tl.store(W + dst, 1.0, valid)


class SlabSelector(BatchedSelector):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.search_backend != "exact_shapes":
            raise ValueError("Keep original GEMM shapes")
        self.slab_active = False
        self.pool = {}
        self.capacities = [0] * 4
        self.storage_stats = dict(
            allocations=0,
            restore_bytes=0,
            compact_bytes=0,
            append_bytes=0,
            avoided_append_copy_bytes=0,
            reserved_bytes=0,
        )

    def node_offsets(self):
        if not self.slab_active:
            return super().node_offsets()
        offsets = [0]
        for n in self.capacities:
            offsets.append(offsets[-1] + n)
        return offsets

    def bound(self):
        return self.bound_fields is not None and all(
            (
                getattr(self.arena, n) is base
                and all((getattr(t, n) is v for t, v in zip(self.trees, views)))
                for n, base, views in self.bound_fields
            )
        )

    def pack(self):
        if self.bound():
            return
        self.slab_active = False
        super().pack()

    def bind(self):
        if not self.slab_active:
            return super().bind()
        for t, n, offset in zip(self.trees, self.lengths, self.node_offsets()):
            for name in FIELDS:
                setattr(t, name, getattr(self.arena, name)[offset : offset + n])
            t._node_storage = {}
            t._node_capacity = 0
        self.bound_fields = [
            (
                name,
                getattr(self.arena, name),
                tuple((getattr(t, name) for t in self.trees)),
            )
            for name in FIELDS
        ]

    def reserve_update(self, room):
        if not room:
            return
        capacities = [
            max(c, triton.cdiv(n + room, 4096) * 4096)
            for c, n in zip(self.capacities, self.lengths)
        ]
        if self.slab_active and capacities == self.capacities:
            return
        parts = {name: [getattr(t, name) for t in self.trees] for name in FIELDS}
        if capacities != self.capacities or not self.pool:
            self.pool = {
                name: parts[name][0].new_zeros(
                    (sum(capacities), *parts[name][0].shape[1:])
                )
                for name in FIELDS
            }
            self.capacities = capacities
            self.storage_stats["allocations"] += 1
        self.slab_active = True
        offsets = self.node_offsets()
        for name in FIELDS:
            for src, n, offset in zip(parts[name], self.lengths, offsets):
                self.pool[name][offset : offset + n].copy_(src)
                self.storage_stats["restore_bytes"] += src.numel() * src.element_size()
            setattr(self.arena, name, self.pool[name])
        self.storage_stats["reserved_bytes"] = sum(
            (t.numel() * t.element_size() for t in self.pool.values())
        )
        self.bind()

    def append_reserved(self, added, kd, vd, pos, unmatched):
        assert all(
            (n + a <= c for n, a, c in zip(self.lengths, added, self.capacities))
        )
        if not sum(added):
            return
        offsets = self.node_offsets()
        if kd.is_cuda:
            _append_only[4, triton.cdiv(max(added), 16)](
                *(getattr(self.arena, n) for n in FIELDS),
                kd,
                vd,
                pos,
                unmatched,
                *offsets[:4],
                *self.lengths,
                *added,
                kd.shape[1],
                vd.shape[1],
                len(pos),
                triton.next_power_of_2(max(kd.shape[1], vd.shape[1])),
                16,
                num_warps=4,
            )
        else:
            cursor = 0
            for offset, n, a in zip(offsets, self.lengths, added):
                ids = unmatched[cursor : cursor + a]
                cursor += a
                dst = slice(offset + n, offset + n + a)
                self.arena.k_centroids[dst] = kd[ids]
                self.arena.v_centroids[dst] = vd[ids]
                self.arena.counts[dst] = 1
                self.arena.dispersion[dst] = 0
                self.arena.last_seen[dst] = pos[ids % len(pos)]
                self.arena.representatives[dst, 0] = pos[ids % len(pos)]
                self.arena.representative_quality[dst, 0] = 1
        row_bytes = sum((t[0].numel() * t.element_size() for t in self.pool.values()))
        self.storage_stats["append_bytes"] += sum(added) * row_bytes
        self.storage_stats["avoided_append_copy_bytes"] += sum(self.lengths) * row_bytes
        self.arena.total_opened += sum(added)

    def compact(self):
        if not self.slab_active:
            return
        for name in FIELDS:
            value = torch.cat([getattr(t, name) for t in self.trees])
            self.storage_stats["compact_bytes"] += value.numel() * value.element_size()
            setattr(self.arena, name, value)
        self.slab_active = False
        super().bind()

    def select_positions(self, *args, **kwargs):
        self.compact()
        return super().select_positions(*args, **kwargs)
