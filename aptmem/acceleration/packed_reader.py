"""Independent P heads/banks batched without changing native bank arithmetic.

Only four all-P logical ranks with active=none are supported. Mixed layers
retain native readout. Writers, prefix ownership and clocks remain native.
"""

import torch


class PackedPReader:

    def __init__(self, members):
        assert len(members) == 4
        assert all((m.layout.groups[2] == tuple(range(10)) for m in members))
        self.members = members
        self.snapshot = None

    def invalidate(self):
        self.snapshot = None

    @staticmethod
    def supports(q):
        return (
            q.is_cuda
            and tuple(q.shape) == (1, 6032, 40, 128)
            and (q.dtype == torch.bfloat16)
        )
