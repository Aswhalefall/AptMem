"""Removable per-DiT-forward hooks. CUDA events resolved only after inference."""
import time
import torch


class ForwardTrace:
    def __init__(self, model, device):
        self.model, self.device = model, torch.device(device)
        self.pending = None
        self.rows = []
        self.handles = []

    def __enter__(self):
        self.handles = [self.model.register_forward_pre_hook(self._before, with_kwargs=True),
                        self.model.register_forward_hook(self._after, with_kwargs=True)]
        return self

    def _before(self, module, args, kwargs):
        if self.pending is not None:
            raise RuntimeError('nested DiT forward unsupported')
        start = torch.cuda.Event(enable_timing=True) if self.device.type == 'cuda' else None
        end = torch.cuda.Event(enable_timing=True) if start is not None else None
        if start is not None:
            start.record(torch.cuda.current_stream(self.device))
        caches = kwargs.get('kv_cache') or []
        self.pending = dict(cpu_start=time.perf_counter(), start_event=start, end_event=end,
                            current_start=int(kwargs.get('current_start', 0)),
                            clean=bool(caches and caches[0].get('clean', False)))

    def _after(self, module, args, kwargs, output):
        row = self.pending
        self.pending = None
        row['host_forward_s'] = time.perf_counter()-row.pop('cpu_start')
        if row['end_event'] is not None:
            row['end_event'].record(torch.cuda.current_stream(self.device))
        self.rows.append(row)

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.pending = None

    def resolve(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        result = []
        for row in self.rows:
            row = dict(row)
            start, end = row.pop('start_event'), row.pop('end_event')
            row['cuda_forward_ms'] = start.elapsed_time(end) if start is not None else None
            result.append(row)
        return result
