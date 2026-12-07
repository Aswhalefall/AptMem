"""Segmented canonical KV; rollout reads never concatenate the whole bank."""
from dataclasses import dataclass
import torch


@dataclass
class FrameBank:
    frames: tuple
    frame_tokens: int

    @classmethod
    def from_tokens(cls, tokens, frame_tokens):
        from .memory import Tokens
        assert tokens.ids.numel() % frame_tokens == 0
        frames = tuple(Tokens(tokens.k[:, i:i+frame_tokens], tokens.v[:, i:i+frame_tokens],
                              tokens.ids[i:i+frame_tokens],
                              None if tokens.pre is None else tokens.pre[:, i//frame_tokens:i//frame_tokens+1])
                       for i in range(0, tokens.ids.numel(), frame_tokens))
        return cls(frames, frame_tokens)

    @property
    def num_tokens(self):
        return len(self.frames) * self.frame_tokens

    @property
    def prototype(self):
        return self.frames[0].k

    @property
    def ids(self):
        return torch.cat([f.ids for f in self.frames])

    @property
    def pre(self):
        return torch.cat([f.pre for f in self.frames], 1)

    @property
    def k(self):
        """Dense diagnostic view; not used in the production read/commit path."""
        return torch.cat([f.k for f in self.frames], 1)

    @property
    def v(self):
        return torch.cat([f.v for f in self.frames], 1)

    def tensors(self):
        return [t for frame in self.frames for t in frame.tensors()]

    def append(self, current):
        tail = self.from_tokens(current, self.frame_tokens)
        return FrameBank(self.frames + tail.frames, self.frame_tokens)

    def read(self, indices):
        """Gather complete frames in the exact Sink/History/Tail/Current order."""
        from .memory import Tokens
        chosen = [self.frames[i] for i in indices]
        return Tokens(torch.cat([f.k for f in chosen], 1), torch.cat([f.v for f in chosen], 1),
                      torch.cat([f.ids for f in chosen]), torch.cat([f.pre for f in chosen], 1))

    def retain(self, indices):
        """Compact only partially retained chunk storage; leave old bank immutable."""
        from .memory import Tokens
        selected = [self.frames[i] for i in indices]
        groups = {}
        for frame in selected:
            key = (frame.k.untyped_storage().data_ptr(), frame.v.untyped_storage().data_ptr())
            groups.setdefault(key, []).append(frame)
        compacted = []
        for group in groups.values():
            retained_bytes = sum(f.k.numel()*f.k.element_size() for f in group)
            if retained_bytes < group[0].k.untyped_storage().nbytes():
                tokens = Tokens(torch.cat([f.k for f in group], 1), torch.cat([f.v for f in group], 1),
                                torch.cat([f.ids for f in group]), torch.cat([f.pre for f in group], 1))
                compacted.extend(self.from_tokens(tokens, self.frame_tokens).frames)
            else:
                compacted.extend(group)
        return FrameBank(tuple(compacted), self.frame_tokens)
