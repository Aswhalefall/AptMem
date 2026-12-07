from dataclasses import dataclass

METHODS = ('full', 'fifo', 'attention_sink', 'worldkv', 'relax', 'deep_sink', 'deep_forcing')


@dataclass(frozen=True)
class Config:
    method: str
    # All units are latent frames, not decoded video frames.
    window_frames: int = 21
    sink_frames: int = 1
    recent_frames: int = 3  # exact historical frames, excludes current chunk
    history_frames: int = 1
    candidates: int = 4
    redundancy: float = 2.0
    bank_frames: int = 120  # Relax physical cache INCLUDING current chunk
    retrieval_frames: int = 6
    keep_ratio: float = 0.5  # fraction of NON-anchor tokens
    pooled: bool = True
    retrieval_rope: bool = False
    bank_device: str = 'cpu'  # WorldKV archive only; Relax candidates remain on GPU
    pc_budget_frames: int = 16
    pc_recent_frames: int = 4  # includes current chunk
    # Explicit migration variant, not byte-identical upstream reproduction.
    deep_rope: str = 'contiguous_roles'
    profile: bool = False
    trace_indices: bool = False

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f'unknown method: {self.method}')
        for name in ('window_frames', 'bank_frames', 'candidates', 'pc_budget_frames', 'pc_recent_frames'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('sink_frames', 'recent_frames', 'history_frames', 'retrieval_frames'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not 0 < self.keep_ratio <= 1 or not 0 <= self.redundancy < float('inf'):
            raise ValueError('invalid compression/selection parameters')
        if self.bank_device not in ('cpu', 'same'):
            raise ValueError('bank_device must be cpu or same')
        if self.deep_rope != 'contiguous_roles':
            raise ValueError('only documented contiguous_roles migration is implemented')
        if self.method in ('attention_sink', 'deep_sink', 'deep_forcing') and self.sink_frames >= self.window_frames:
            raise ValueError('sink must leave room for current frames')
        if self.method == 'relax' and (self.sink_frames + self.recent_frames + max(1, self.history_frames) >= self.bank_frames):
            raise ValueError('Relax bank too small')
        if self.method == 'deep_forcing' and not (self.sink_frames + self.pc_recent_frames <= self.pc_budget_frames <= self.window_frames):
            raise ValueError('require sink + PC recent <= PC budget <= window')


def preset(method, **overrides):
    values = dict(method=method)
    if method == 'relax':
        values.update(sink_frames=2, recent_frames=1)
    if method in ('deep_sink', 'deep_forcing'):
        values.update(sink_frames=10)
    values.update(overrides)
    return Config(**values)
