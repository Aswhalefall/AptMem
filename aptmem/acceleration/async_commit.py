"""One scoped commit lane, with per-layer CUDA producer/consumer dependencies."""

from concurrent.futures import ThreadPoolExecutor
import time
import torch


def record(value, stream):
    if torch.is_tensor(value):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for x in value.values():
            record(x, stream)
    elif isinstance(value, (tuple, list)):
        for x in value:
            record(x, stream)


def record_memory(memory, stream):
    for m in memory.groups:
        record(vars(m), stream)
        if m.tree is not None:
            record(vars(m.tree), stream)
        for w in m.windows.values():
            record(w.state_dict(), stream)
    if memory.reader is not None:
        record(memory.reader.snapshot, stream)
    if memory.selector is not None:
        record(vars(memory.selector), stream)
        record(vars(memory.selector.arena), stream)


class CommitLane:

    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="aptmem-commit"
        )
        self.pending = {}
        self.closed = False
        self.commits = 0
        self.host_wait_seconds = 0.0

    def submit(self, memory, commit):
        assert not self.closed and memory.layer not in self.pending
        producer = torch.cuda.Event()
        producer.record()
        record_memory(memory, self.stream)

        def work():
            with (
                torch.cuda.device(self.stream.device),
                torch.cuda.stream(self.stream),
                torch.no_grad(),
                torch.autocast("cuda", enabled=False),
            ):
                self.stream.wait_event(producer)
                commit()
                done = torch.cuda.Event()
                done.record()
                return done

        self.pending[memory.layer] = (memory, self.pool.submit(work))
        self.commits += 1

    def join(self, layer):
        pair = self.pending.pop(layer, None)
        if pair is None:
            return
        memory, future = pair
        start = time.monotonic()
        done = future.result()
        self.host_wait_seconds += time.monotonic() - start
        parent = torch.cuda.current_stream()
        parent.wait_event(done)
        record_memory(memory, parent)

    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        try:
            for layer in list(self.pending):
                try:
                    self.join(layer)
                except BaseException as e:
                    errors.append(e)
        finally:
            self.pool.shutdown(wait=True)
        if errors:
            raise errors[0]
