import torch


def select(x, ids):
    if x is None:
        return None
    ids = tuple(ids)
    assert ids
    if ids == tuple(range(ids[0], ids[0] + len(ids))):
        return x.narrow(2, ids[0], len(ids))
    return x.index_select(2, torch.tensor(ids, device=x.device))


class Layout:
    def __init__(self, modes):
        assert modes and all(m in (1, 2, 3) for m in modes)
        self.modes = tuple(modes)
        self.groups = {
            m: tuple(i for i, x in enumerate(modes) if x == m) for m in (1, 2, 3)
        }
        self.old_heads = self.groups[1] + self.groups[3]
        self.old_local = {
            m: tuple(self.old_heads.index(i) for i in self.groups[m]) for m in (1, 3)
        }
        order = sum((list(self.groups[m]) for m in (1, 2, 3)), [])
        self.inverse = tuple(order.index(i) for i in range(len(modes)))


class View(torch.nn.Module):
    def __init__(self, model, ids):
        super().__init__()
        self.model = model
        self.ids = tuple(ids)

    def start(self):
        return self.model.initial[list(self.ids)]

    def update(self, *args):
        return self.model.update(*args)

    def decode(self, *args):
        return self.model.decode(*args)
