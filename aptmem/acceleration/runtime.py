"""Optional storage and batched execution for logical H10 memory groups."""

import torch

from aptmem.memory import Memory
from aptmem.tree import build_latent_descriptors
from .descriptor_cache import CachedSlabSelector
from .readout import read


def project(tree, pre, value):
    c = tree.config
    return build_latent_descriptors(
        pre,
        value,
        c.latent_tree_descriptor_dim,
        c.latent_tree_projection_seed,
        c.latent_tree_k_weight,
    )


def eager_project(tree, pre, value, ft, first):
    """Preserve each row's GEMM position in its future four-frame expiry packet."""
    if pre.shape[1] != 4 * ft:
        raise ValueError("Compact descriptors require four-latent-frame chunks")
    k = torch.cat((pre[:, ft:], pre[:, :ft]), 1)
    v = torch.cat((value[:, ft:], value[:, :ft]), 1)
    descriptors = project(tree, k, v)
    head = (
        project(tree, pre[:, :ft], value[:, :ft])
        if first
        else tuple(x[3 * ft :] for x in descriptors)
    )
    return tuple(torch.cat((h, x[: 3 * ft]), 0) for h, x in zip(head, descriptors))


def split_expiry(previous, incoming, prefix, axis):
    head, tail = incoming.detach().split((prefix, incoming.shape[axis] - prefix), axis)
    expired = (
        head.clone(memory_format=torch.contiguous_format)
        if previous is None
        else torch.cat((previous, head), axis)
    )
    return expired, tail.clone(memory_format=torch.contiguous_format)


class CompactMemory(Memory):
    """Keep only recent descriptors, exact post-RoPE KV and role-specific banks."""

    read = staticmethod(read)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recent_descriptors = None
        self.expiry = None
        self.batch_expiry = False
        self._indices = {}

    def head_indices(self, ids, device):
        key = (tuple(ids), device)
        if key not in self._indices:
            self._indices[key] = torch.tensor(ids, device=device)
        return self._indices[key]

    def select(self, x, ids):
        if x is None:
            return None
        ids = tuple(ids)
        if ids == tuple(range(ids[0], ids[0] + len(ids))):
            return x.narrow(2, ids[0], len(ids))
        return x.index_select(2, self.head_indices(ids, x.device))

    def _oldest_update(self, pre, post, value, ft, *, descriptors=None):
        if self.batch_expiry:
            self.expiry = (post, value, descriptors)
        else:
            super()._oldest_update(post, post, value, ft, descriptors=descriptors)

    def _expire_history(self, pre, post, value, ft):
        if (
            ft <= 0
            or pre.shape != post.shape
            or pre.shape != value.shape
            or post.shape[1:3] != (4 * ft, 10)
            or self.recent_frames != 3
        ):
            raise ValueError(
                "Accelerated commits require four frames and ten logical heads"
            )
        expired_descriptors = None
        if self.has_oldest:
            descriptors = eager_project(
                self.tree, pre.detach(), value.detach(), ft, self.total == 0
            )
            previous = self.recent_descriptors or (None, None)
            parts = [
                split_expiry(old, new, ft, 0) for old, new in zip(previous, descriptors)
            ]
            expired_descriptors, self.recent_descriptors = map(tuple, zip(*parts))
        ek, self.recent_k = split_expiry(self.recent_k, post, ft, 1)
        ev, self.recent_v = split_expiry(self.recent_v, value, ft, 1)
        return None, ek, ev, expired_descriptors


class BatchedExecution:
    """Batch colocated groups without changing their logical update order."""

    def __init__(self, groups, workspace):
        self.groups = groups
        self.selector = (
            CachedSlabSelector([m.tree for m in groups])
            if len(groups) == 4 and all(m.has_oldest for m in groups)
            else None
        )
        self.reader = None
        if len(groups) == 4 and all(
            m.layout.groups[1] == tuple(range(10)) for m in groups
        ):
            from .anchor_parallel import AnchorRaggedO

            self.reader = AnchorRaggedO(groups)
            self.selector.rank_major_old = True
        elif len(groups) == 4 and all(
            m.layout.groups[2] == tuple(range(10)) for m in groups
        ):
            from .anchor_packed import AnchorPackedP

            self.reader = AnchorPackedP(groups, workspace)

    @torch.no_grad()
    def commit(self):
        if self.selector is None or self.groups[0].total == 0:
            return False
        ft = self.groups[0].pending_clean[-1]
        try:
            for m in self.groups:
                m.batch_expiry = True
                m.finalize_clean()
            keys, values, descriptors = map(list, zip(*(m.expiry for m in self.groups)))
            self.selector.protected_prefix_frames = self.groups[0].spec["o_prefix"]
            with torch.autocast(device_type=keys[0].device.type, enabled=False):
                self.selector.commit(
                    self.groups,
                    keys,
                    keys,
                    values,
                    ft,
                    descriptors=descriptors,
                    storage_keys=[
                        m.select(k, m.layout.old_heads)
                        for k, m in zip(keys, self.groups)
                    ],
                    storage_values=[
                        m.select(v, m.layout.old_heads)
                        for v, m in zip(values, self.groups)
                    ],
                )
        finally:
            for m in self.groups:
                m.batch_expiry = False
                m.expiry = None
        return True
