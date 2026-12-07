"""Inference-only ports of WorldKV, Relaxed KV, Deep Sink and Participative Compression.

All permanent K/V writes occur in finalize_clean. Q/K/V layout [1,T,H_local,D].
"""
from dataclasses import dataclass
import torch
from .config import Config
from .kernels import (HeadCollective, temporal_rebase, world_compress_indices,
                      pose_retrieve, relax_select, participative_scores, sink_top_recent, sdpa)
from .metrics import Metrics, storage_bytes
from .relax_storage import FrameBank


@dataclass
class Tokens:
    k: torch.Tensor
    v: torch.Tensor
    ids: torch.Tensor  # true absolute token ids, including spatial index
    pre: torch.Tensor | None = None  # Relax per-frame pre-RoPE mean over tokens/heads

    def select(self, index):
        return Tokens(self.k[:, index].clone(), self.v[:, index].clone(), self.ids[index].clone(),
                      None if self.pre is None else self.pre[:,
                          torch.div(index, self.ids.numel()//self.pre.shape[1], rounding_mode="floor").unique_consecutive()].clone())

    def tensors(self):
        return (self.k, self.v, self.ids, self.pre)

    def to(self, device):
        return Tokens(self.k.to(device), self.v.to(device), self.ids.to(device),
                      None if self.pre is None else self.pre.to(device))


def join(a, b):
    if a is None:
        return b
    return Tokens(torch.cat((a.k, b.k), 1), torch.cat((a.v, b.v), 1), torch.cat((a.ids, b.ids)),
                  None if a.pre is None else torch.cat((a.pre, b.pre), 1))


class SelectionCoordinator:
    """One run/rank's layer-zero decision. Keeps only the current chunk."""
    def __init__(self):
        self.start = None
        self.indices = None
        self.frame_indices_cpu = None

    def publish(self, start, indices):
        self.start, self.indices = start, indices.detach().clone()
        self.frame_indices_cpu = tuple(indices.detach().cpu().tolist())

    def read(self, start):
        if self.start != start or self.indices is None:
            raise RuntimeError('Relax requires layer 0 before subsequent layers, in the same rollout')
        return self.indices

    def reset(self):
        self.start = self.indices = None
        self.frame_indices_cpu = None


class Memory:
    def __init__(self, config: Config, heads, *, layer=0, rank=0, freqs=None,
                 poses=None, chunk_frames=3, collective=None, coordinator=None,
                 attention=sdpa, callback=None):
        self.config, self.heads = config, heads
        self.layer, self.rank = layer, rank
        self.freqs, self.poses, self.chunk_frames = freqs, poses, chunk_frames
        self.collective = collective or HeadCollective()
        self.coordinator = coordinator or SelectionCoordinator()
        self.attention = attention
        self.defer_clean = True
        self.total = 0
        self.frame_tokens = None
        self.history = None
        self.bank = []
        self.win_q = None
        self.pc_top_tokens = 0
        self._scratch_q = None
        self._indices = None
        self._relax_frame_indices = None
        self._active_history = None
        self._pending = None
        self._started = False
        self._world_selection = self._world_retrieved = None
        self._last_transfer_bytes = 0
        self.metrics = Metrics(config.profile, callback, method=config.method,
                               layer=layer, rank=rank, deep_rope=config.deep_rope)
        if heads < 1 or chunk_frames < 1:
            raise ValueError('positive heads and chunk size required')
        if config.method in ('fifo', 'attention_sink', 'deep_sink', 'deep_forcing'):
            sink = 0 if config.method == 'fifo' else config.sink_frames
            if sink + chunk_frames > config.window_frames:
                raise ValueError('window must preserve sink and entire current chunk')
        if config.method == 'deep_forcing' and config.pc_recent_frames < chunk_frames:
            raise ValueError('PC recent must preserve the entire current chunk')
        if config.method == 'relax' and config.bank_frames < config.sink_frames+config.recent_frames+chunk_frames+1:
            raise ValueError('Relax bank cannot hold sink/history/tail/current')
        if config.method == 'worldkv':
            if poses is None or poses.ndim != 3 or poses.shape[-2:] != (4, 4):
                raise ValueError('WorldKV needs absolute mean c2w pose per chunk [chunks,4,4]')
            if not torch.isfinite(poses).all():
                raise ValueError('nonfinite camera poses')
            if config.retrieval_frames % chunk_frames:
                raise ValueError('retrieval_frames must be a multiple of chunk_frames')

    def _validate(self, q, pre, post, v, start, ft):
        if any(x.requires_grad for x in (q, pre, post, v)):
            raise ValueError('baseline memory is inference-only')
        if start != self.total:
            raise ValueError(f'noncontiguous or duplicate chunk: {start} != {self.total}')
        if self._pending is not None:
            raise RuntimeError('finalize_clean or abort_chunk before another forward')
        if type(ft) is not int or ft < 1 or start % ft:
            raise ValueError('invalid frame geometry')
        if q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != self.heads:
            raise ValueError('expected [1,T,local_heads,D]')
        if any(x.shape != q.shape or x.dtype != q.dtype or x.device != q.device for x in (pre, post, v)):
            raise ValueError('Q/K/V shapes, dtype and device must agree')
        if q.shape[1] != ft*self.chunk_frames:
            raise ValueError('current chunk must contain configured number of complete latent frames')
        if self.frame_tokens is not None and ft != self.frame_tokens:
            raise ValueError('frame geometry changed inside rollout')
        history_k = (self.history.prototype if isinstance(self.history, FrameBank) else self.history.k) if self.history is not None else None
        if history_k is not None and (history_k.dtype != q.dtype or history_k.device != q.device
                                     or history_k.shape[2:] != q.shape[2:]):
            raise ValueError('cache dtype/device/head geometry changed')
        self.frame_tokens = ft

    def _sink_recent(self, tokens, sink, recent):
        """Unique union, including short warmup where intervals overlap."""
        n = tokens.k.shape[1]
        a = torch.arange(min(sink, n), device=tokens.k.device)
        b = torch.arange(max(min(sink, n), n-recent), n, device=tokens.k.device)
        return tokens.select(torch.cat((a, b)))

    def _start_chunk(self, q, post, v, start, ft):
        cfg = self.config
        h = self.history
        if cfg.method == 'relax' and h is not None:
            capacity = cfg.bank_frames-self.chunk_frames
            if len(h.frames) > capacity:
                keep = tuple(range(cfg.sink_frames)) + tuple(range(len(h.frames)-(capacity-cfg.sink_frames),len(h.frames)))
                h = h.retain(keep)
        self._active_history = h
        if cfg.method == 'deep_forcing' and h is not None and h.k.shape[1]+q.shape[1] > cfg.window_frames*ft:
            aug = join(h, Tokens(post, v, torch.arange(start, start+q.shape[1], device=q.device)))
            prior = self.win_q
            queries = q if prior is None else torch.cat((prior, q), 1)
            queries = queries[:, -cfg.pc_recent_frames*ft:]
            # Score actual read-space keys before pruning. Canonical keys remain unchanged.
            score_k = self._deep_rebase(aug, ft, top_tokens=self.pc_top_tokens)
            scores = participative_scores(queries, score_k, self.collective)
            self._indices = sink_top_recent(scores, aug.k.shape[1], cfg.sink_frames*ft,
                                            cfg.pc_recent_frames*ft, cfg.pc_budget_frames*ft)
        self._scratch_q = self.win_q
        self._started = True

    def _deep_rebase(self, tokens, ft, top_tokens=None):
        cfg = self.config
        ids = tokens.ids
        src = ids // ft
        dst = src.clone()
        sink_n = min(cfg.sink_frames*ft, ids.numel())
        if top_tokens is None:
            top_tokens = ((cfg.pc_budget_frames-cfg.sink_frames-cfg.pc_recent_frames)*ft
                          if cfg.method == 'deep_forcing' and self._indices is not None
                          else self.pc_top_tokens)
        tail_start = sink_n+top_tokens
        if ids.numel() <= tail_start:
            return tokens.k
        top_frames = (top_tokens+ft-1)//ft
        tail_frame = src[tail_start]
        if top_tokens:
            dst[sink_n:tail_start] = tail_frame-top_frames + torch.arange(top_tokens, device=ids.device)//ft
        dst[:sink_n] = tail_frame-top_frames-cfg.sink_frames + torch.arange(sink_n, device=ids.device)//ft
        if self.total + self.chunk_frames*ft <= cfg.window_frames*ft:
            return tokens.k
        return temporal_rebase(tokens.k, src, dst, self.freqs)

    def _relax_read(self, aug, start, ft):
        cfg = self.config
        nh = aug.num_tokens-self.chunk_frames*ft
        if nh <= (cfg.sink_frames+1+cfg.recent_frames)*ft:
            return aug.read(range(len(aug.frames)))
        if self._indices is None:
            if self.layer == 0:
                frames = relax_select(aug.pre[:, :nh//ft], 1, cfg.sink_frames, cfg.recent_frames,
                                      cfg.history_frames, cfg.candidates, cfg.redundancy, self.collective)
                self.coordinator.publish(start, frames)
            else:
                frames = self.coordinator.read(start).to(aug.prototype.device)
            sink = torch.arange(cfg.sink_frames*ft, device=aug.prototype.device)
            hist = (frames[:, None]*ft + torch.arange(ft, device=aug.prototype.device)).flatten()
            tail = torch.arange(nh-cfg.recent_frames*ft, aug.num_tokens, device=aug.prototype.device)
            self._indices = torch.cat((sink, hist, tail))
            self._relax_frame_indices = (tuple(range(cfg.sink_frames)) + self.coordinator.frame_indices_cpu
                                         + tuple(range(nh//ft-cfg.recent_frames,len(aug.frames))))
        read = aug.read(self._relax_frame_indices)
        src = read.ids//ft
        dst = src.clone()
        before_tail = read.k.shape[1]-(cfg.recent_frames+self.chunk_frames)*ft
        dst[:before_tail] = (start//ft-cfg.recent_frames-before_tail//ft
                             + torch.arange(before_tail, device=src.device)//ft)
        read.k = temporal_rebase(read.k, src, dst, self.freqs)
        return read

    def _world_read(self, current, start, ft):
        cfg = self.config
        cid = start//(ft*self.chunk_frames)
        if cid >= self.poses.shape[0]:
            raise ValueError('camera trajectory exhausted')
        if self._world_selection is None:
            sink_chunks = (cfg.sink_frames+self.chunk_frames-1)//self.chunk_frames
            recent_chunks = max(1, (cfg.recent_frames+self.chunk_frames-1)//self.chunk_frames)
            candidates = list(range(sink_chunks, max(sink_chunks, cid-recent_chunks)))
            self._world_selection = pose_retrieve(self.poses, candidates, cid, cfg.retrieval_frames//self.chunk_frames)
            retrieved = None
            with self.metrics.phase('retrieve_transfer', current.k.device):
                for order, idx in enumerate(self._world_selection):
                    stored = self.bank[idx]
                    if stored.k.device != current.k.device:
                        self._last_transfer_bytes += sum(t.numel()*t.element_size() for t in stored.tensors() if t is not None)
                    b = stored.to(current.k.device)
                    if cfg.retrieval_rope:
                        target_start = max(cfg.sink_frames, start//ft-cfg.recent_frames) - (len(self._world_selection)-order)*self.chunk_frames
                        src = b.ids//ft
                        b.k = temporal_rebase(b.k, src, src + target_start-idx*self.chunk_frames, self.freqs)
                    retrieved = join(retrieved, b)
            self._world_retrieved = retrieved
        exact = join(self._active_history, current)
        sink_mask = exact.ids < cfg.sink_frames*ft
        sink = exact.select(sink_mask.nonzero().flatten())
        tail = exact.select((~sink_mask).nonzero().flatten())
        read = sink if sink.ids.numel() else None
        if self._world_retrieved is not None:
            read = join(read, self._world_retrieved)
        read = join(read, tail)
        return read, self._world_selection

    @torch.no_grad()
    def forward(self, q, pre, post, v, start, frame_tokens, clean=False):
        self._validate(q, pre, post, v, start, frame_tokens)
        ft, cfg = frame_tokens, self.config
        self.metrics.last = {}
        self._last_transfer_bytes = 0
        with self.metrics.phase('select_and_gather', q.device), torch.autocast(device_type=q.device.type, enabled=False):
            if not self._started:
                self._start_chunk(q, post, v, start, ft)
            current = Tokens(post, v, torch.arange(start, start+q.shape[1], device=q.device),
                             pre.float().reshape(1, self.chunk_frames, ft, self.heads, pre.shape[-1]).mean(2).mean(2).unsqueeze(2)
                             if cfg.method == 'relax' else None)
            if cfg.method == 'relax':
                aug = FrameBank.from_tokens(current, ft) if self._active_history is None else self._active_history.append(current)
            else:
                aug = join(self._active_history, current)
            selected = []
            if cfg.method == 'worldkv':
                read, selected = self._world_read(current, start, ft)
            elif cfg.method == 'relax':
                read = self._relax_read(aug, start, ft)
            elif cfg.method in ('fifo', 'attention_sink', 'deep_sink'):
                sink = 0 if cfg.method == 'fifo' else cfg.sink_frames*ft
                read = self._sink_recent(aug, sink, cfg.window_frames*ft-sink)
                if cfg.method == 'deep_sink':
                    read.k = self._deep_rebase(read, ft)
            elif cfg.method == 'deep_forcing':
                read = aug if self._indices is None else aug.select(self._indices)
                read.k = self._deep_rebase(read, ft)
            else:
                read = aug
            if cfg.method == 'deep_forcing':
                # Upstream updates observation queries on EVERY diffusion/clean call.
                self._scratch_q = q.detach().clone() if self._scratch_q is None else torch.cat((self._scratch_q, q), 1)
                self._scratch_q = self._scratch_q[:, -cfg.pc_recent_frames*ft:].clone()
        with self.metrics.phase('attention', q.device):
            out = self.attention(q, read.k, read.v)
        self.metrics.calls += 1
        flops = 4*q.shape[0]*q.shape[2]*q.shape[1]*read.k.shape[1]*q.shape[3]
        self.metrics.attention_flops += flops
        data = dict(start=start, clean=bool(clean), query_tokens=q.shape[1], read_tokens=read.k.shape[1],
                    kv_read_bytes=read.k.numel()*read.k.element_size()+read.v.numel()*read.v.element_size(),
                    qk_av_flops=flops, selection_flops=None, retrieved_chunks=selected, transfer_payload_bytes=self._last_transfer_bytes,
                    timing_mode='synchronized' if cfg.profile else 'disabled')
        if cfg.trace_indices:
            data['read_token_ids'] = read.ids.cpu().tolist()
        self.metrics.emit('read', **data)
        if clean:
            # Save CANONICAL keys, never re-rotated read tensors.
            self._pending = (current.select(torch.arange(current.ids.numel(), device=q.device)),
                             None if self._indices is None else self._indices.clone())
            if not self.defer_clean:
                self.finalize_clean()
        return out

    @torch.no_grad()
    def finalize_clean(self):
        if self._pending is None:
            raise RuntimeError('no staged clean forward')
        cur, index = self._pending
        cfg, ft = self.config, self.frame_tokens
        store_transfer_bytes = 0
        with self.metrics.phase('commit', cur.k.device):
            if cfg.method == 'relax':
                history = FrameBank.from_tokens(cur, ft) if self._active_history is None else self._active_history.append(cur)
            else:
                history = join(self._active_history, cur)
            if cfg.method == 'worldkv':
                with torch.autocast(device_type=cur.k.device.type, enabled=False):
                    keep = world_compress_indices(cur.k, self.chunk_frames, ft, cfg.keep_ratio, cfg.pooled, self.collective)
                bank = cur.select(keep).to('cpu' if cfg.bank_device == 'cpu' else cur.k.device)
                if bank.k.device != cur.k.device:
                    store_transfer_bytes = sum(t.numel()*t.element_size() for t in bank.tensors() if t is not None)
                self.bank.append(bank)
                history = self._sink_recent(history, cfg.sink_frames*ft, cfg.recent_frames*ft)
            elif cfg.method in ('fifo', 'attention_sink', 'deep_sink'):
                sink = 0 if cfg.method == 'fifo' else cfg.sink_frames*ft
                history = self._sink_recent(history, sink, cfg.window_frames*ft-sink)
            elif cfg.method == 'deep_forcing' and index is not None:
                history = history.select(index)
                self.pc_top_tokens = (cfg.pc_budget_frames-cfg.sink_frames-cfg.pc_recent_frames)*ft
            elif cfg.method == 'relax' and history.num_tokens > cfg.bank_frames*ft:
                raise RuntimeError('Relax bank overflow')
            self.history = history
            if cfg.method == 'deep_forcing':
                self.win_q = self._scratch_q
            self.total += cur.k.shape[1]
            self._pending = self._indices = self._active_history = self._scratch_q = None
            self._started = False
            self._relax_frame_indices = None
            self._world_selection = self._world_retrieved = None
            self.metrics.commits += 1
        self.metrics.emit('commit', total_tokens=self.total, owned_bytes=self.owned_bytes(),
                          bank_store_transfer_payload_bytes=store_transfer_bytes,
                          bank_chunks=len(self.bank), physical_history_tokens=self.history.num_tokens if isinstance(self.history, FrameBank) else self.history.ids.numel(),
                          calls=self.metrics.calls, commits=self.metrics.commits,
                          qk_av_flops_total=self.metrics.attention_flops,
                          phase_seconds_total=dict(self.metrics.seconds))

    def abort_chunk(self):
        self._pending = self._indices = self._active_history = self._scratch_q = None
        self._started = False
        self._relax_frame_indices = None
        self._world_selection = self._world_retrieved = None
        if self.layer == 0:
            self.coordinator.reset()

    def owned_bytes(self):
        tensors = [self.win_q, self._scratch_q, self._indices]
        for obj in [self.history, self._active_history, self._world_retrieved, *self.bank]:
            if obj is not None:
                tensors.extend(obj.tensors())
        if self._pending is not None:
            tensors.extend(self._pending[0].tensors())
            tensors.append(self._pending[1])
        return storage_bytes(tensors)

    @property
    def stats(self):
        return dict(calls=self.metrics.calls, commits=self.metrics.commits,
                    qk_av_flops=self.metrics.attention_flops, phase_seconds=dict(self.metrics.seconds),
                    owned_bytes=self.owned_bytes(), total_tokens=self.total)
