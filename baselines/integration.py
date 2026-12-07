"""Scoped attachment to the EXISTING LingBot causal-fast memory factory."""
from contextlib import contextmanager
import weakref
import numpy as np
import torch
from .kernels import HeadCollective
from .memory import Memory, SelectionCoordinator


def camera_chunk_poses(action_path, frame_num, chunk_frames):
    """Repeat LingBot's exact absolute-pose interpolation before relative conversion.

    A stride-4 slice is NOT equivalent: LingBot uses linspace after chunk truncation.
    """
    from pathlib import Path
    from .cpu_native import camera_interpolator
    interpolate_camera_poses = camera_interpolator()
    poses = np.load(Path(action_path)/'poses.npy', allow_pickle=False)
    n = min(((len(poses)-1)//4)*4+1, ((frame_num-1)//4)*4+1)
    poses = poses[:n]
    latent = (n-1)//4+1
    latent -= latent % chunk_frames
    if latent < chunk_frames:
        raise ValueError('camera sequence shorter than one complete chunk')
    absolute = interpolate_camera_poses(
        src_indices=np.linspace(0, n-1, n), src_rot_mat=poses[:, :3, :3],
        src_trans_vec=poses[:, :3, 3], tgt_indices=np.linspace(0, n-1, latent))
    return absolute.reshape(-1, chunk_frames, 4, 4).mean(1).cpu()


class Factory:
    """Construct once per rollout. Objects and shared selections never cross prompts."""
    def __init__(self, config, *, freqs, chunk_frames, poses=None, group=None, attention=None, callback=None):
        self.config = config
        self.kwargs = dict(freqs=freqs, chunk_frames=chunk_frames, poses=poses,
                           collective=HeadCollective(group), coordinator=SelectionCoordinator(), callback=self._record)
        if attention is not None:
            self.kwargs['attention'] = attention
        self.memories = weakref.WeakValueDictionary()
        self.created = set()
        self.summaries = {}
        self.callback = callback

    def _record(self, row):
        if row['event'] == 'commit':
            self.summaries[(row['rank'], row['layer'])] = row
        if self.callback is not None:
            self.callback(row)

    def __call__(self, mode, heads, *, layer, rank=0, checkpoint=None, **unused):
        if mode != 'oldest' or checkpoint is not None:
            raise ValueError('use the scoped oldest dispatch alias and no PLRM checkpoint')
        key = (rank, layer)
        if key in self.created:
            raise RuntimeError('factory reused across rollouts; create a fresh attached context')
        memory = Memory(self.config, heads, layer=layer, rank=rank, **self.kwargs)
        self.created.add(key)
        self.memories[key] = memory
        return memory


@contextmanager
def attached(pipeline, config, *, chunk_frames=3, poses=None, layers=None, callback=None, attention_backend=None):
    """Install options on ONE idle pipeline, restore its attributes even on failure.

    Does not monkeypatch classes, forward methods, global attention, or model weights.
    Native generate() still owns clean-forward scheduling and compact-cache allocation.
    """
    if getattr(pipeline, 'infer_mode', None) != 'causal_fast':
        raise ValueError('only causal-fast inference supports the existing memory hook')
    if getattr(pipeline, 'kv_memory_options', None) is not None:
        raise ValueError('another memory scheme is already attached; use a separate run')
    model = pipeline.model
    count = len(model.blocks)
    layers = list(range(count)) if layers is None else list(layers)
    if not layers or len(set(layers)) != len(layers) or any(i < 0 or i >= count for i in layers):
        raise ValueError('invalid layer selection')
    if config.method == 'relax' and 0 not in layers:
        raise ValueError('Relax shares layer-0 history decisions; layer 0 must be included')
    group = None
    if getattr(pipeline, 'sp_size', 1) > 1:
        if not torch.distributed.is_initialized():
            raise ValueError('sequence parallelism requires initialized distributed group')
        # This repository uses the WORLD group for its Ulysses all-to-all.
        group = torch.distributed.group.WORLD
        if torch.distributed.get_world_size(group) != pipeline.sp_size:
            raise ValueError('mixed DP/SP topology unsupported by native all-to-all')
    if attention_backend is None:
        from wan.modules.attention import attention
        attention_backend = attention
    factory = Factory(config, freqs=model.freqs.to(pipeline.device), chunk_frames=chunk_frames,
                      poses=poses, group=group, attention=attention_backend, callback=callback)
    sentinel = object()
    previous = {name: getattr(pipeline, name, sentinel) for name in ('kv_memory_options', 'self_kv_cache')}
    pipeline.kv_memory_options = dict(mode='oldest', factory=factory, layers=layers,
                                     recent_frames=config.recent_frames, checkpoint=None,
                                     online_lr=0., online_queries=0)
    try:
        yield factory
    finally:
        for name, value in previous.items():
            if value is sentinel:
                if hasattr(pipeline, name):
                    delattr(pipeline, name)
            else:
                setattr(pipeline, name, value)
