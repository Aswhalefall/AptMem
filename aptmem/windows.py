"""Causal overlapping windows. Coverage is immutable at a token's arrival.
A future-started window NEVER replays an earlier token. First-anchor commits
advance the native clock with zero eligible mass. No full KV history is stored.
"""

import math
import torch


class Windows:
    def __init__(self, model, width, stride):
        assert 1 <= stride <= width and width % stride == 0
        self.model = model
        self.width = width
        self.stride = stride
        self.clock = 0
        self.windows = []
        self.ledger = []
        self.unique = 0

    @torch.no_grad()
    def append(self, k=None, v=None):
        j = self.clock
        n = 0 if k is None else k.shape[1]
        if j % self.stride == 0:
            self.windows.append(
                dict(
                    id=j,
                    start=j,
                    end=j + self.width,
                    state=None,
                    k=None,
                    v=None,
                    mass=0.0,
                    raw=0,
                    sealed=False,
                )
            )
        active = [
            w for w in self.windows if not w["sealed"] and w["start"] <= j < w["end"]
        ]
        assert active
        ids = [w["id"] for w in active]
        coverage = len(ids) if n else 0
        for w in active:
            if n:
                state = (
                    self.model.start().detach() if w["state"] is None else w["state"]
                )
                with torch.autocast(device_type=k.device.type, enabled=False):
                    w["state"] = self.model.update(state, k, v).detach()
                    w["k"], w["v"] = self.model.decode(w["state"], k.dtype)
                w["raw"] += n
                w["mass"] += n / coverage
            if j + 1 == w["end"]:
                w["sealed"] = True
                w["state"] = None
        self.windows = [w for w in self.windows if not (w["sealed"] and w["raw"] == 0)]
        self.ledger.append(
            dict(
                commit=j,
                tokens=n,
                coverage=coverage,
                window_ids=ids if n else [],
                mass_per_window=n / coverage if n else 0.0,
            )
        )
        self.unique += n
        self.clock += 1
        self.validate()

    def validate(self):
        assert math.isclose(
            sum(w["mass"] for w in self.windows),
            self.unique,
            rel_tol=1e-12,
            abs_tol=1e-6,
        )
        assert (
            len([w for w in self.windows if not w["sealed"]])
            <= self.width // self.stride
        )
        assert all(w["state"] is None for w in self.windows if w["sealed"])
        assert all(w["raw"] > 0 or w["k"] is None for w in self.windows)

    def banks(self):
        return [(w["k"], w["v"], w["mass"]) for w in self.windows if w["raw"]]

    def summary(self):
        return dict(
            width=self.width,
            stride=self.stride,
            clock=self.clock,
            unique_tokens=self.unique,
            raw_tokens_across_windows=sum(w["raw"] for w in self.windows),
            effective_mass=sum(w["mass"] for w in self.windows),
            slots=sum(w["k"].shape[1] for w in self.windows if w["raw"]),
            active=sum(not w["sealed"] for w in self.windows),
            sealed=sum(w["sealed"] for w in self.windows),
            last_commit=self.ledger[-1] if self.ledger else None,
        )

    def state_dict(self):
        return dict(
            width=self.width,
            stride=self.stride,
            clock=self.clock,
            windows=self.windows,
            ledger=self.ledger,
            unique=self.unique,
        )

    def load_state_dict(self, s):
        assert (s["width"], s["stride"]) == (self.width, self.stride)
        self.clock = s["clock"]
        self.windows = s["windows"]
        self.ledger = s["ledger"]
        self.unique = s["unique"]
        self.validate()


def append(windows, anchor, k, v, begin, ft, spec):
    n = k.shape[1]
    take = max(0, min(n, spec["prefix_frames"] * ft - begin))
    if take:
        a, b = k[:, :take].clone(), v[:, :take].clone()
        anchor = (
            (a, b)
            if anchor[0] is None
            else (torch.cat((anchor[0], a), 1), torch.cat((anchor[1], b), 1))
        )
    if take < n:
        windows.append(k[:, take:], v[:, take:])
    else:
        windows.append()
    return anchor
