"""Inference-only safetensors; legacy optimizer/RNG payloads never enter runtime."""

import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from .codec import PLRM
from .routing import Layout, View


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_config(path=None):
    path = Path(path) if path else Path(__file__).parent / "configs/ngsafe_step900.json"
    c = json.loads(path.read_text())
    if c["schema"] != "aptmem-inference-v1":
        raise ValueError("Unknown configuration schema")
    mask = c["mask"]
    if len(mask) != 4 or any(
        len(r) != 40
        or any(len(g) != 10 or any(x not in (1, 2, 3) for x in g) for g in r)
        for r in mask
    ):
        raise ValueError("Expected four logical groups, 40 layers, 10 heads")
    if c["mass_schedule"] != [0.25, 1.0, 1.0, 1.0] or c["content"] != dict(
        o_prefix=13, p_prefix=13, clean_mass=1.0
    ):
        raise ValueError(
            "This release exposes the validated ngsafe deployment contract only"
        )
    return c


def load_codecs(directory, config, logical_ranks, device):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema"] != "aptmem-codecs-v1":
        raise ValueError("Unknown codec format")
    result = {}
    for r in logical_ranks:
        name = f"r{r}.safetensors"
        if sha256(directory / name) != manifest["files"][name]:
            raise ValueError("Codec checksum mismatch")
        if manifest["sources"][f"r{r}.pt"] != config["checkpoint_sha256"][f"r{r}.pt"]:
            raise ValueError("Codec source is not the configured step900 endpoint")
        state = load_file(str(directory / name), device="cpu")
        for layer, modes in enumerate(config["mask"][r]):
            groups = Layout(modes).groups
            selected = {}
            for role in (2, 3):
                if not groups[role]:
                    continue
                model = PLRM(10, config["slots"], config["dim"])
                prefix = f"{layer}.{role}."
                model.load_state_dict(
                    {
                        k[len(prefix) :]: v
                        for k, v in state.items()
                        if k.startswith(prefix)
                    },
                    strict=True,
                )
                model.requires_grad_(False).eval().to(device)
                selected[role] = View(model, groups[role])
            result[r, layer] = selected
    return result


def main():
    import argparse

    a = argparse.ArgumentParser(
        description="Export trusted local research checkpoints to tensor-only inference files"
    )
    a.add_argument("--source", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--config")
    a.add_argument("--trust-local-checkpoint", action="store_true")
    args = a.parse_args()
    if not args.trust_local_checkpoint:
        a.error(
            "Legacy checkpoints contain pickle; explicitly confirm trusted local source"
        )
    c = load_config(args.config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    sources = {}
    files = {}
    for r in range(4):
        path = Path(args.source) / f"r{r}.pt"
        digest = sha256(path)
        if digest != c["checkpoint_sha256"][path.name]:
            raise ValueError(f"Unexpected source: {path.name}")
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        tensors = {
            f"{layer}.{key}": v.detach().cpu().contiguous()
            for layer, state in payload["models"].items()
            for key, v in state.items()
        }
        target = out / f"r{r}.safetensors"
        save_file(tensors, str(target))
        files[target.name] = sha256(target)
        sources[path.name] = digest
        del payload, tensors
    (out / "manifest.json").write_text(
        json.dumps(
            dict(schema="aptmem-codecs-v1", files=files, sources=sources), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
