"""Pure P readout on the qualified WBench grid. Four H10 partitions share
one exact-KV workspace per pipeline on the synchronous inference stream.
"""

import math
import torch
import triton
from flash_attn.flash_attn_interface import _flash_attn_forward
from aptmem.readout import ReadStats
from .packed_reader import PackedPReader
from .packing import pack_history, _current
from .readout_fused import combine, flash_raw


def biased_bank_lse(z, log_mass, alpha):
    bias = z.new_tensor([b + math.log(alpha) for b in log_mass])[:, None, None]
    return z + bias


class AnchorPackedP(PackedPReader):

    def __init__(self, members, workspace):
        super().__init__(members)
        self.workspace = workspace

    def supports(self, q):
        return self.members[0].recent_k is not None and super().supports(q)

    def packed_banks(self):
        if self.snapshot is None:
            banks = [m.windows[2].banks() for m in self.members]
            if len({len(b) for b in banks}) != 1:
                raise ValueError("Independent bank clocks differ")
            keys, values, log_mass = ([], [], [])
            for group in zip(*banks):
                if len({(k.shape, n) for k, v, n in group}) != 1:
                    raise ValueError("Independent bank lengths or masses differ")
                keys.append(torch.cat([k for k, v, n in group], 2))
                values.append(torch.cat([v for k, v, n in group], 2))
                k, v, n = group[0]
                log_mass.append(math.log(n / k.shape[1]))
            self.snapshot = (
                torch.cat(keys) if keys else None,
                torch.cat(values) if values else None,
                log_mass,
            )
        return self.snapshot

    @torch.no_grad()
    def __call__(self, q, post, value, alpha):
        members = self.members
        first = members[0]
        old = first.anchor[0].shape[1] if first.anchor[0] is not None else 0
        recent = first.recent_k.shape[1]
        length = old + recent + q.shape[1]
        shape = (1, length, 40, 128)
        if self.workspace.get("shape") != shape:
            self.workspace.clear()
            self.workspace.update(
                shape=shape, k=q.new_empty(shape), v=q.new_empty(shape)
            )
        k, v = (self.workspace["k"], self.workspace["v"])
        fields = [
            m.anchor[i] if m.anchor[i] is not None else m.recent_k
            for i in (0, 1)
            for m in members
        ]
        fields += [
            getattr(m, name) for name in ("recent_k", "recent_v") for m in members
        ]
        pack_history(fields, k, v, old, recent)
        _current[triton.cdiv(q.shape[1] * 5120, 1024),](
            post,
            value,
            k,
            v,
            q.shape[1],
            old + recent,
            post.stride(1),
            post.stride(2),
            value.stride(1),
            value.stride(2),
            1024,
        )
        local = flash_raw(q, k, v)
        bk, bv, log_mass = self.packed_banks()
        parts = []
        if alpha and bk is not None:
            count = len(log_mass)
            ys, z, _, _ = _flash_attn_forward(
                q.expand(count, -1, -1, -1),
                bk,
                bv,
                0.0,
                q.shape[-1] ** (-0.5),
                False,
                -1,
                -1,
                0.0,
                None,
                False,
            )
            z = biased_bank_lse(z, log_mass, alpha)
            parts = [ReadStats(ys[i : i + 1], z[i : i + 1]) for i in range(count)]
        return combine(2, parts, local)
