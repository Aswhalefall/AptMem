"""Stable accepted/rejected compaction with a single small host readback.

Replaces two dynamic nonzero allocations plus a group-count readback. Token
order is unchanged; matched/unmatched views own their full backing buffers.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _partition(A, MATCH, OPEN, COUNTS, N: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, B)
    valid = i < 4 * N
    accepted = tl.load(A + i, valid, other=0)
    matched = accepted & valid
    opened = ~accepted & valid
    mi = tl.cumsum(matched.to(tl.int32), 0) - 1
    oi = tl.cumsum(opened.to(tl.int32), 0) - 1
    tl.store(MATCH + mi, i, matched)
    tl.store(OPEN + oi, i, opened)
    for g in tl.static_range(4):
        count = tl.sum((opened & (i // N == g)).to(tl.int32), 0)
        tl.store(COUNTS + g, count)


def partition(accepted):
    if not accepted.is_contiguous() or accepted.numel() % 4:
        raise ValueError("Expected contiguous four-group mask")
    n = accepted.numel() // 4
    if not 0 < n <= 512:
        raise ValueError("Keep original <=512-query recurrence")
    matched = torch.empty(4 * n, device=accepted.device, dtype=torch.long)
    unmatched = torch.empty_like(matched)
    counts = torch.empty(4, device=accepted.device, dtype=torch.int32)
    _partition[1,](
        accepted,
        matched,
        unmatched,
        counts,
        n,
        triton.next_power_of_2(4 * n),
        num_warps=4,
    )
    added = counts.tolist()
    total = sum(added)
    return (matched[: 4 * n - total], unmatched[:total], added)
