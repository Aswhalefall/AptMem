import torch


def add_batch(tree, native, frame_tokens, k, v, positions, collision_batch_size=None):
    if frame_tokens <= 0:
        raise ValueError("Frame token boundary must be known before tree update")
    # Absolute positions, never batch-local indices. No behavior change past f0.
    # update_chunk does not advance processed_until inside its microbatch loop.
    # This scalar synchronization occurs only while initializing the first frame.
    n = int((positions < frame_tokens).sum())
    if n == 0:
        return native(k, v, positions, collision_batch_size=collision_batch_size)
    tree._append_nodes(k[:n], v[:n], positions[:n])
    if tree.capture_recall_assignments:
        tree.recall_assignment_batches.append(positions[:n].clone())
    result = {"merged": 0, "opened": n, "collisions": 0}
    if n < len(positions):
        # Production expiry commits end exactly on latent-frame boundaries.
        # Preserve collision groups for a generic batch straddling the boundary.
        size = collision_batch_size or len(positions)
        begin = n
        while begin < len(positions):
            end = min(len(positions), ((begin // size) + 1) * size)
            tail = native(k[begin:end], v[begin:end], positions[begin:end])
            for name in result:
                result[name] += tail[name]
            begin = end
    return result


def install(tree):
    native = tree._add_batch

    def wrapped(k, v, positions, collision_batch_size=None):
        # No per-batch synchronization after the first frame has been committed.
        if tree.processed_until >= tree._dense_first_tokens:
            return native(k, v, positions, collision_batch_size=collision_batch_size)
        return add_batch(
            tree,
            native,
            tree._dense_first_tokens,
            k,
            v,
            positions,
            collision_batch_size,
        )

    tree._add_batch = wrapped


def validate(config):
    if (
        config.latent_tree_representative_strategy != "oldest"
        or config.latent_tree_representatives != 1
    ):
        raise ValueError("Requires one fixed oldest real representative per node")
    if (
        not config.latent_tree_pin_first_frame
        or config.latent_tree_count_weight_power != 0
    ):
        raise ValueError("Requires native pin1 and unweighted attention")
    if config.latent_tree_max_history_tokens > 0:
        raise ValueError(
            "Cannot combine permanent first-frame union with hard capacity"
        )


def protected_select(
    tree,
    native,
    frames,
    current_start,
    frame_seqlen,
    available_positions=None,
    max_history_tokens=None,
    *,
    positions_sorted=False,
):
    if frames == 1:
        return native(
            current_start,
            frame_seqlen,
            available_positions,
            max_history_tokens,
            positions_sorted=positions_sorted,
        )
    if frames != 13:
        raise ValueError("First version admits only pin1 or pin13")
    cfg = tree.config
    if (
        cfg.latent_tree_representative_strategy != "oldest"
        or cfg.latent_tree_representatives != 1
    ):
        raise ValueError(
            "Permanent prefix protection requires one fixed oldest representative"
        )
    if not cfg.latent_tree_pin_first_frame:
        raise ValueError("Requires native pin1 base")
    if cfg.latent_tree_count_weight_power != 0:
        raise ValueError("No attention mass changes permitted")
    if max_history_tokens is not None or cfg.latent_tree_max_history_tokens > 0:
        raise ValueError("Soft pin13 cannot override a physical capacity")
    base = native(
        current_start,
        frame_seqlen,
        available_positions,
        max_history_tokens,
        positions_sorted=positions_sorted,
    )
    if tree.node_count == 0:
        return base

    def membership(q, s):
        if s.numel() == 0:
            return torch.zeros_like(q, dtype=torch.bool)
        i = torch.searchsorted(s, q)
        return (i < s.numel()) & (s[i.clamp(max=s.numel() - 1)] == q)

    reps = tree.representatives[:, 0]
    anchors = reps[(reps >= 0) & (reps < frames * frame_seqlen)]
    available = (
        available_positions
        if positions_sorted or available_positions is None
        else available_positions.sort().values
    )
    if available is not None and not bool(membership(anchors, available).all()):
        raise RuntimeError(
            "Protected prefix representative missing from physical backing"
        )
    extra = anchors[~membership(anchors, base.indices)]
    idx = torch.cat((base.indices, extra))
    weights = torch.cat((base.log_weights, base.log_weights.new_zeros(len(extra))))
    order = idx.argsort(stable=True)
    idx = idx[order]
    weights = weights[order]
    if idx.numel() > 1 and not bool((idx[1:] > idx[:-1]).all()):
        raise RuntimeError("Duplicate physical KV selection")
    meta = dict(
        base.metadata,
        o_pin_frames=frames,
        base_selected_tokens=len(base.indices),
        o_prefix_rep_count=len(anchors),
        o_prefix_added=len(extra),
        selected_tokens_after_pin=len(idx),
    )
    return type(base)(idx, weights, meta)
