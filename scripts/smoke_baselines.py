"""Optional real 14B GPU smoke. Run from the repository root via torchrun."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from PIL import Image
from aptmem.generate import make_pipeline
from baselines.config import preset
from baselines.integration import attached, camera_chunk_poses

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", required=True)
p.add_argument("--assets-dir", required=True)
p.add_argument("--output", required=True)
p.add_argument("--fsdp", action="store_true")
p.add_argument(
    "--methods",
    nargs="+",
    default=[
        "native_full",
        "full",
        "fifo",
        "attention_sink",
        "deep_sink",
        "deep_forcing",
        "relax",
        "worldkv",
    ],
)
a = p.parse_args()
rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(local)
torch.set_num_threads(4)
dist.init_process_group("nccl", device_id=torch.device("cuda", local))
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
try:
    pipe = make_pipeline(a, rank, local, world)
    root = Path("examples/00")
    results = []
    reference = None
    poses = camera_chunk_poses(root, 45, 4)
    calls = []

    def check(module, args, result):
        if not all(torch.isfinite(x).all() for x in result):
            raise ValueError("Nonfinite DiT prediction")
        calls.append(1)

    hook = pipe.model.register_forward_hook(check)
    for name in a.methods:
        start = time.monotonic()
        calls.clear()
        context = (
            nullcontext()
            if name == "native_full"
            else attached(pipe, preset(name), chunk_frames=4, poses=poses)
        )
        with torch.no_grad(), context:
            video = pipe.generate(
                (root / "prompt.txt").read_text().strip(),
                Image.open(root / "image.jpg").convert("RGB"),
                action_path=str(root),
                chunk_size=4,
                frame_num=45,
                max_area=32768,
                seed=42,
                shift=5.0,
                timesteps_index=[0, 250, 500, 750],
                offload_model=False,
            )
        assert len(calls) == 15
        row = dict(
            method=name,
            seconds=time.monotonic() - start,
            model_calls=len(calls),
            finite_predictions=True,
        )
        if rank == 0:
            assert video.shape[1] == 45 and torch.isfinite(video).all()
            if name == "native_full":
                reference = video.cpu()
            if name == "full" and reference is not None:
                delta = (video.cpu().float() - reference.float()).abs()
                row["native_full_rgb_max_abs"] = float(delta.max())
                torch.testing.assert_close(video.cpu(), reference, rtol=1e-4, atol=1e-4)
            results.append(row)
            (out / "RESULTS.json").write_text(json.dumps(results, indent=2) + "\n")
            print(row, flush=True)
        dist.barrier()
    hook.remove()
finally:
    dist.destroy_process_group()
