"""Scoped attachment; each logical 10-head selector retains its original semantics."""

from contextlib import contextmanager
import torch
from .memory import Memory
from .runtime import normalize_runtime


class LayerMemory:
    """Execute the same memory lifecycle over the groups local to this process."""

    def __init__(self, groups, *, execution=None, lane=None):
        if not groups:
            raise ValueError("A layer must own at least one logical head group")
        self.groups = groups
        self.layer = groups[0].layer
        self.execution = execution
        self.reader = None if execution is None else execution.reader
        self.selector = None if execution is None else execution.selector
        self.lane = lane
        self.early_staged = False
        self.defer_clean = True
        for memory in groups:
            memory.defer_clean = True

    @property
    def phase(self):
        return self.groups[0].phase

    @phase.setter
    def phase(self, value):
        for memory in self.groups:
            memory.phase = value

    @torch.no_grad()
    def forward(self, q, pre, post, v, start, ft, clean=False):
        if self.lane is not None:
            self.lane.join(self.layer)
        if any(m.total != start or m.pending_clean is not None for m in self.groups):
            raise ValueError("Noncontiguous read or unconsumed clean commit")
        if q.shape[2] != 10 * len(self.groups):
            raise ValueError("Query heads do not match the local memory groups")
        if self.reader is not None and self.reader.supports(q):
            alpha = 1.0 if clean else self.groups[0].mass_schedule[self.phase]
            out = self.reader(q, post, v, alpha)
            for i, memory in enumerate(self.groups):
                memory.stats["calls"] += 1
                if clean:
                    sl = slice(10 * i, 10 * (i + 1))
                    memory.stage_clean(
                        *(x[:, :, sl] for x in (q, pre, post, v)), start, ft
                    )
        else:
            outputs = []
            for i, memory in enumerate(self.groups):
                tensors = [x[:, :, i * 10 : (i + 1) * 10] for x in (q, pre, post, v)]
                outputs.append(memory.forward(*tensors, start, ft, clean))
            out = torch.cat(outputs, 2) if len(outputs) > 1 else outputs[0]
        if clean and self.lane is not None:
            self.early_staged = True
            self.lane.submit(self, self.commit_now)
        return out

    def finalize_clean(self):
        if self.early_staged:
            self.early_staged = False
        else:
            self.commit_now()

    @torch.no_grad()
    def commit_now(self):
        if self.reader is not None:
            self.reader.invalidate()
        if self.execution is not None and self.execution.commit():
            return
        for memory in self.groups:
            memory.finalize_clean()


@contextmanager
def attached(pipeline, config, codecs, *, runtime="reference"):
    if pipeline.infer_mode != "causal_fast":
        raise ValueError("AptMem requires causal_fast")
    if getattr(pipeline, "kv_memory_options", None) is not None:
        raise ValueError("Memory already attached")
    world = pipeline.sp_size
    if world not in (1, 4):
        raise ValueError("Supported topologies: one GPU or four-way SP")
    logical = range(4) if world == 1 else [pipeline.rank]
    if len(pipeline.model.blocks) != 40:
        raise ValueError("Released codecs require the 40-layer 14B backbone")

    runtime = normalize_runtime(runtime)
    lane = None
    workspace = {}
    memory_class = Memory
    if runtime != "reference":
        if torch.cuda.get_device_capability(pipeline.device) != (10, 0):
            raise ValueError(
                "Accelerated memory has not been qualified for this GPU architecture; "
                "use --runtime reference. See docs/INFERENCE.md."
            )
        from .acceleration.top2 import qualify_current_device
        from .acceleration.runtime import CompactMemory, BatchedExecution

        qualify_current_device()
        memory_class = CompactMemory
        if runtime == "accelerated":
            from .acceleration.async_commit import CommitLane

            lane = CommitLane()

    def factory(mode, heads, *, layer, **kwargs):
        if heads != 40 // world:
            raise ValueError("Unexpected SP head topology")
        groups = []
        for r in logical:
            memory = memory_class(
                config["mask"][r][layer],
                codecs[r, layer],
                mode,
                10,
                layer=layer,
                **dict(kwargs, rank=r),
            )
            memory.mass_schedule = config["mass_schedule"]
            memory.phase = 0
            groups.append(memory)
        execution = (
            None if runtime == "reference" else BatchedExecution(groups, workspace)
        )
        return LayerMemory(groups, execution=execution, lane=lane)

    missing = object()
    previous = {
        k: getattr(pipeline, k, missing) for k in ("kv_memory_options", "self_kv_cache")
    }
    pipeline.kv_memory_options = dict(
        mode="oldest",
        factory=factory,
        layers=list(range(40)),
        recent_frames=3,
        flush=None if lane is None else lane.close,
    )
    try:
        yield
    finally:
        try:
            if lane is not None:
                lane.close()
        finally:
            workspace.clear()
            for k, v in previous.items():
                if v is missing:
                    if hasattr(pipeline, k):
                        delattr(pipeline, k)
                else:
                    setattr(pipeline, k, v)
