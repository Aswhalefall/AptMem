"""One logical H10 memory group, shared by single- and multi-GPU inference."""

import time
import torch
from .config import OldestConfig
from .tree import GlobalLatentPrototypeTree
from .routing import Layout, select
from .selection import install, validate, protected_select
from .windows import Windows, append
from .readout import read


class Memory:
    content_spec = dict(o_prefix=13, p_prefix=13)

    def __init__(
        self,
        head_modes,
        models,
        mode,
        heads,
        *,
        layer,
        rank=0,
        recent_frames=3,
        device="cpu",
        **unused,
    ):
        if heads != 10 or len(head_modes) != heads:
            raise ValueError("Each memory group must contain ten logical heads")
        self.heads, self.layer, self.rank = heads, layer, rank
        self.recent_frames = recent_frames
        self.layout = Layout(head_modes)
        self.models = models
        if set(models) != {m for m in (2, 3) if self.layout.groups[m]}:
            raise ValueError("Missing or unexpected role-specific codecs")
        self.has_oldest = bool(self.layout.old_heads)
        self.tree = (
            GlobalLatentPrototypeTree(
                OldestConfig(latent_tree_recent_frames=recent_frames)
            )
            if self.has_oldest
            else None
        )
        self.old_pos = (
            torch.empty(0, dtype=torch.long, device=device) if self.has_oldest else None
        )
        self.old_k = self.old_v = None
        self.recent_pre = self.recent_k = self.recent_v = None
        self.total = self.expired = 0
        self.pending_clean = None
        self.defer_clean = False
        self.stats = dict(calls=0, commits=0, tokens=0, update_s=0.0)
        self.windows = {m: Windows(model, 4, 4) for m, model in models.items()}
        self.spec = dict(self.content_spec)
        self.anchors = {m: (None, None) for m in self.models}
        self.frame_tokens = None
        if self.tree is not None:
            self.tree.capture_match_records = False
            validate(self.tree.config)
            install(self.tree)
            native = self.tree.select

            def choose(start, ft, *args, **kwargs):
                return protected_select(
                    self.tree, native, self.spec["o_prefix"], start, ft, *args, **kwargs
                )

            self.tree.select = choose

    select = staticmethod(select)
    read = staticmethod(read)

    def head_indices(self, ids, device):
        return torch.tensor(ids, device=device)

    def stage_clean(self, q, pre, post, v, start, frame_tokens):
        if self.pending_clean is not None or start != self.total:
            raise ValueError("duplicate or noncontiguous clean KV commit")
        self.pending_clean = (
            q.detach(),
            pre.detach(),
            post.detach(),
            v.detach(),
            frame_tokens,
        )

    def finalize_clean(self):
        if self.pending_clean is None:
            raise ValueError("missing clean KV commit")
        args, self.pending_clean = self.pending_clean, None
        self.commit(*args)

    def _expire_history(self, pre, post, v, frame_tokens):
        """Append clean KV and return the packet leaving the exact recent window."""
        if self.has_oldest:
            self.recent_pre = (
                pre.detach().clone()
                if self.recent_pre is None
                else torch.cat((self.recent_pre, pre.detach()), 1)
            )
        self.recent_k = (
            post.detach().clone()
            if self.recent_k is None
            else torch.cat((self.recent_k, post.detach()), 1)
        )
        self.recent_v = (
            v.detach().clone()
            if self.recent_v is None
            else torch.cat((self.recent_v, v.detach()), 1)
        )
        keep = self.recent_frames * frame_tokens
        expire = max(0, self.recent_k.shape[1] - keep)
        if expire:
            exp_k, exp_v = self.recent_k[:, :expire], self.recent_v[:, :expire]
            if self.has_oldest:
                exp_pre = self.recent_pre[:, :expire]
                self.recent_pre = self.recent_pre[:, expire:].contiguous()
            self.recent_k = self.recent_k[:, expire:].contiguous()
            self.recent_v = self.recent_v[:, expire:].contiguous()
            return exp_pre if self.has_oldest else None, exp_k, exp_v, None
        return None

    def _oldest_update(self, pre, post, v, frame_tokens, *, descriptors=None):
        # Match using all ten heads; retain exact KV only for exemplar roles.
        self.tree._dense_first_tokens = frame_tokens
        begin = self.tree.processed_until
        self.tree.update_chunk(pre, v, begin, descriptors=descriptors)
        new_pos = torch.arange(begin, begin + post.shape[1], device=post.device)
        positions = torch.cat((self.old_pos, new_pos))
        k = select(post, self.layout.old_heads)
        val = select(v, self.layout.old_heads)
        k_all = k if self.old_k is None else torch.cat((self.old_k, k), 1)
        v_all = val if self.old_v is None else torch.cat((self.old_v, val), 1)
        available = torch.cat(
            (
                positions,
                torch.arange(
                    self.total - self.recent_k.shape[1], self.total, device=post.device
                ),
            )
        )
        selected = self.tree.select(
            self.total,
            frame_tokens,
            available_positions=available,
            positions_sorted=True,
        ).indices
        selected = selected[selected < self.total - self.recent_k.shape[1]]
        indices = torch.searchsorted(positions, selected)
        self.old_pos = selected
        self.old_k = k_all.index_select(1, indices).contiguous()
        self.old_v = v_all.index_select(1, indices).contiguous()
        self.tree.prune_to_positions(
            torch.cat((selected, available[positions.shape[0] :])),
            positions_sorted=True,
        )

    def _plrm_update(self, k, v):
        for mode, w in self.windows.items():
            ids = self.layout.groups[mode]
            self.anchors[mode] = append(
                w,
                self.anchors[mode],
                select(k, ids),
                select(v, ids),
                self.expired,
                self.frame_tokens,
                dict(prefix_frames=self.spec["p_prefix"]),
            )
        self.expired += k.shape[1]

    def commit(self, q, pre, post, v, frame_tokens):
        begin = time.perf_counter()
        self.frame_tokens = frame_tokens
        with torch.autocast(device_type=pre.device.type, enabled=False):
            packet = self._expire_history(pre, post, v, frame_tokens)
            self.total += post.shape[1]
            if packet is not None:
                exp_pre, exp_k, exp_v, descriptors = packet
                if self.has_oldest:
                    self._oldest_update(
                        exp_pre, exp_k, exp_v, frame_tokens, descriptors=descriptors
                    )
                if self.windows:
                    self._plrm_update(exp_k, exp_v)
        # Views must not keep the expired prefix's backing allocation alive.
        for key in ("recent_k", "recent_v", "recent_pre"):
            t = getattr(self, key)
            if (
                t is not None
                and t.untyped_storage().nbytes() > t.numel() * t.element_size()
            ):
                setattr(self, key, t.clone())
        for role, window in self.windows.items():
            anchor = self.anchors[role][0]
            n = 0 if anchor is None else anchor.shape[1]
            assert n == min(self.expired, self.spec["p_prefix"] * frame_tokens)
            assert window.unique + n == self.expired
        self.stats["commits"] += 1
        self.stats["tokens"] = self.total
        self.stats["update_s"] += time.perf_counter() - begin

    @property
    def anchor(self):
        """Exact prefix for a homogeneous summary-only reader."""
        return self.anchors.get(2, (None, None))

    def forward(self, q, pre, post, v, start, ft, clean=False):
        alpha = 1.0 if clean else self.mass_schedule[self.phase]
        select = self.select
        read = self.read
        assert start == self.total
        outs = []
        for mode, ids in self.layout.groups.items():
            if not ids:
                continue
            recent = tuple(
                select(x, ids) if x is not None else select(post, ids)[:, :0]
                for x in (self.recent_k, self.recent_v)
            )
            anchor = tuple(
                x if x is not None else select(post, ids)[:, :0]
                for x in self.anchors.get(mode, (None, None))
            )
            banks = self.windows[mode].banks() if mode in self.windows else []
            if mode in (1, 3) and self.old_k is not None:
                old = tuple(
                    select(t, self.layout.old_local[mode])
                    for t in (self.old_k, self.old_v)
                )
                if mode == 3:
                    old = tuple(
                        t[:, self.old_pos >= self.spec["p_prefix"] * ft] for t in old
                    )
            else:
                old = tuple(select(t, ids)[:, :0] for t in (post, v))
            outs.append(
                read(
                    select(q, ids),
                    tuple(select(t, ids) for t in (post, v)),
                    recent,
                    old,
                    banks,
                    anchor,
                    mode,
                    False,
                    alpha if mode == 2 else 1.0,
                )
            )
        out = torch.cat(outs, 2)
        if self.layout.inverse != tuple(range(len(self.layout.modes))):
            out = out.index_select(2, self.head_indices(self.layout.inverse, q.device))
        self.stats["calls"] += 1
        if clean:
            self.stage_clean(q, pre, post, v, start, ft)
            if not self.defer_clean:
                self.finalize_clean()
        return out
