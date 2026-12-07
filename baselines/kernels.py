"""Small auditable selectors; float32 scoring, no random sampling or global patches."""
import math
import torch
import torch.nn.functional as F


class HeadCollective:
    """Explicit head-shard group. Never implicitly reduce over a DP/world group."""
    def __init__(self, group=None):
        self.group = group
        self.size = 1 if group is None else torch.distributed.get_world_size(group)

    def sum(self, x):
        if self.size > 1:
            torch.distributed.all_reduce(x, group=self.group)
        return x


def temporal_rebase(post, source_frames, target_frames, freqs):
    """Rebase time channels only; canonical post-RoPE keys stay immutable.

    freqs is the actual backbone frequency table, not a guessed theta.
    No silent clamping for out-of-range offsets (present in upstream).
    """
    if post.shape[-1] % 2:
        raise ValueError('RoPE head dimension must be even')
    if source_frames.shape != target_frames.shape or source_frames.numel() != post.shape[1]:
        raise ValueError('one temporal index required per key token')
    delta = target_frames.to(post.device) - source_frames.to(post.device)
    if delta.numel() == 0 or torch.equal(source_frames, target_frames):
        return post
    if freqs is None:
        raise ValueError('RoPE rebasing requires the actual backbone freqs')
    c = post.shape[-1] // 2
    tc = c - 2 * (c // 3)
    if freqs.shape[1] != c:
        raise ValueError('frequency table does not match head dimension')
    # Bounds are validated before indexing; never silently saturate a phase.
    if int(delta.abs().max()) >= freqs.shape[0]:
        raise ValueError('temporal offset outside backbone frequency table')
    factor = freqs.to(post.device)[delta.abs(), :tc]
    factor = torch.where((delta < 0)[:, None], factor.conj(), factor)
    out = post.clone()
    z = torch.view_as_complex(post[..., :2*tc].double().reshape(*post.shape[:-1], tc, 2))
    out[..., :2*tc] = torch.view_as_real(z * factor[None, :, None]).flatten(-2).to(post.dtype)
    return out


def world_compress_indices(k, frames, frame_tokens, ratio, pooled, collective):
    """Released WorldKV fixed first-anchor / store-time selector, B=1."""
    if k.shape[0] != 1 or k.shape[1] != frames * frame_tokens:
        raise ValueError('WorldKV compression requires one complete chunk')
    keep = min(frame_tokens, max(1, math.ceil(ratio * frame_tokens)))
    if frames == 1 or keep == frame_tokens:
        return torch.arange(k.shape[1], device=k.device)
    x = k[0].float().reshape(frames, frame_tokens, *k.shape[2:])
    centroid = x[0].mean(0)
    cen_sq = collective.sum(centroid.square().sum())
    other = x[1:]
    dot = collective.sum((other * centroid).sum((-2, -1)))
    tok_sq = collective.sum(other.square().sum((-2, -1)))
    sim = dot / (tok_sq.sqrt() * cen_sq.sqrt() + 1e-8)
    anchor = torch.arange(frame_tokens, device=k.device)
    if pooled:
        chosen = sim.flatten().topk((frames-1)*keep, largest=False).indices.sort().values + frame_tokens
    else:
        chosen = sim.topk(keep, dim=-1, largest=False).indices.sort(-1).values
        chosen = (chosen + torch.arange(1, frames, device=k.device)[:, None]*frame_tokens).flatten()
    return torch.cat((anchor, chosen))


def pose_retrieve(poses, candidates, current, count):
    """Official squared-translation + mean-rotation heuristic (not SE(3) averaging)."""
    if not candidates or count == 0:
        return []
    cand = poses[candidates].float()
    cur = poses[current].float()
    trans = (cand[:, :3, 3] - cur[:3, 3]).square().sum(-1)
    rel = cand[:, :3, :3].transpose(-1, -2) @ cur[:3, :3]
    rot = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1).acos()
    score = .5 * trans / trans.max().clamp_min(1e-30) + .5 * rot / rot.max().clamp_min(1e-30)
    chosen = score.topk(min(count, len(candidates)), largest=False).indices.tolist()
    return [candidates[i] for i in chosen]  # similarity order, intentionally not chronological


def relax_select(pre, frame_tokens, sink_frames, tail_frames, history_frames,
                 candidates, redundancy, collective):
    """Exact released second-half candidate sampling (including omitted last endpoint)."""
    nframes = pre.shape[1] // frame_tokens
    middle = nframes - sink_frames - tail_frames
    if history_frames == 0:
        return torch.empty(0, dtype=torch.long, device=pre.device)
    if middle <= 1:
        return torch.arange(max(0, middle), device=pre.device) + sink_frames
    half = middle // 2
    count = min(candidates, middle-half)
    if count == 1:
        return torch.tensor([sink_frames+half], device=pre.device)
    indices = torch.linspace(half, middle-1, count+1, device=pre.device).long().unique()[:-1]

    def proto(tokens):
        # Global head mean BEFORE normalization. Local-head normalization is wrong.
        mean = tokens.mean(1).sum(1).float()
        mean = collective.sum(mean) / (pre.shape[2] * collective.size)
        return F.normalize(mean, dim=-1)

    protos = torch.stack([proto(pre[:, (sink_frames+int(i))*frame_tokens:(sink_frames+int(i)+1)*frame_tokens])
                         for i in indices], 1)
    scores = torch.zeros(protos.shape[:2], device=pre.device)
    if sink_frames:
        scores += (protos * proto(pre[:, :sink_frames*frame_tokens])[:, None]).sum(-1)
    if tail_frames:
        scores -= redundancy * (protos * proto(pre[:, -tail_frames*frame_tokens:])[:, None]).sum(-1)
    chosen = scores[0].topk(min(history_frames, indices.numel())).indices
    return indices[chosen].sort().values + sink_frames


def participative_scores(q, k, collective):
    """Eq.7 / upstream fusion=sum: raw dot products, NOT softmax probabilities."""
    scores = torch.einsum('bhd,bthd->bt', q.float().sum(1), k.float())
    return collective.sum(scores) / (math.sqrt(k.shape[-1]) * k.shape[2] * collective.size)


def sink_top_recent(scores, total, sink, recent, budget):
    if sink + recent > budget or budget > total:
        raise ValueError('invalid disjoint PC budget')
    dev = scores.device
    old_end = total-recent
    count = min(budget-sink-recent, old_end-sink)
    top = scores[0, sink:old_end].topk(count).indices + sink
    return torch.cat((torch.arange(sink, device=dev), top.sort().values,
                      torch.arange(old_end, total, device=dev)))


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2), dropout_p=0).transpose(1, 2)
