"""Common runtime options shared by AptMem and all baseline methods."""

from contextlib import contextmanager

RUNTIME_CHOICES = ("reference", "accelerated", "accelerated-sync")
_RUNTIME_ALIASES = {"b200": "accelerated", "b200-sync": "accelerated-sync"}


def normalize_runtime(value):
    """Use topology-neutral names while accepting historical launch scripts."""
    value = _RUNTIME_ALIASES.get(value, value)
    if value not in RUNTIME_CHOICES:
        raise ValueError(f"Unknown AptMem runtime: {value}")
    return value


@contextmanager
def common_runtime(pipeline, *, rope="native", cache_camera=False):
    if rope not in ("native", "fused_fp64"):
        raise ValueError("Unknown RoPE runtime")
    if pipeline.sp_size != 1 and (rope != "native" or cache_camera):
        raise ValueError("Common acceleration is qualified for single-device inference")
    missing = object()
    previous = getattr(pipeline, "cache_chunk_camera", missing)
    attributes = []
    try:
        pipeline.cache_chunk_camera = cache_camera
        if rope == "fused_fp64":
            from wan.modules.model_fast import causal_rope_apply
            from .acceleration.rope import CachedRoPE

            rotate = CachedRoPE(causal_rope_apply)
            for block in pipeline.model.blocks:
                attention = block.self_attn
                attributes.append(
                    (attention, getattr(attention, "rope_runtime", missing))
                )
                attention.rope_runtime = rotate
        yield
    finally:
        for attention, value in attributes:
            if value is missing:
                del attention.rope_runtime
            else:
                attention.rope_runtime = value
        if previous is missing:
            del pipeline.cache_chunk_camera
        else:
            pipeline.cache_chunk_camera = previous
