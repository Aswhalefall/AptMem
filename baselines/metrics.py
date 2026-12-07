"""Opt-in synchronized timings and streaming records; no hidden GPU synchronization."""
import json
import time
from contextlib import contextmanager
from pathlib import Path
import torch


def storage_bytes(tensors):
    """Physical owned storage, deduplicated by device+pointer (views count backing storage)."""
    seen = set()
    result = {'cpu': 0, 'cuda': 0}
    for t in tensors:
        if t is None or t.numel() == 0:
            continue
        s = t.untyped_storage()
        key = (str(t.device), s.data_ptr())
        if key not in seen:
            seen.add(key)
            result[t.device.type] = result.get(t.device.type, 0) + s.nbytes()
    return result


class JSONL:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('x')  # never silently append unrelated runs

    def __call__(self, row):
        self.file.write(json.dumps(row, allow_nan=False) + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


class Metrics:
    def __init__(self, enabled=False, callback=None, **tags):
        self.enabled, self.callback, self.tags = enabled, callback, tags
        self.calls = self.commits = self.attention_flops = 0
        self.seconds = {}
        self.last = {}

    @contextmanager
    def phase(self, name, device):
        if not self.enabled:
            yield
            return
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        with torch.profiler.record_function('baseline/' + name):
            yield
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        duration = time.perf_counter()-t
        self.last[name] = duration
        self.seconds[name] = self.seconds.get(name, 0.) + duration

    def emit(self, event, **data):
        if self.callback is not None:
            self.callback(dict(schema='lingbot_baseline_event_v1', **self.tags,
                               event=event, timings_s=dict(self.last), **data))
