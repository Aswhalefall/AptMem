"""Compare complete generated trajectories using one resident model."""

import argparse
import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from PIL import Image
from aptmem.checkpoint import load_config, load_codecs
from aptmem.generate import make_pipeline
from aptmem.integration import attached
from aptmem.runtime import common_runtime


def digest(tensor):
    return hashlib.sha256(
        tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "assets-dir", "codecs", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--frames", type=int, default=125)
    p.add_argument("--max-area", type=int, default=30720)
    p.add_argument("--image", default="examples/00/image.jpg")
    p.add_argument("--prompt-file", default="examples/00/prompt.txt")
    p.add_argument("--action-path", default="examples/00")
    a = p.parse_args()
    torch.set_num_threads(4)
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 4):
        p.error("Supported topologies: one GPU or four-way sequence parallelism")
    torch.cuda.set_device(local)
    if world > 1:
        print(f"rank={rank} initializing process group", flush=True)
        dist.init_process_group(
            "nccl", timeout=timedelta(minutes=2), device_id=torch.device("cuda", local)
        )
        print(f"rank={rank} process group ready", flush=True)
    out = Path(a.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    cfg = load_config()
    codecs = load_codecs(
        a.codecs, cfg, range(4) if world == 1 else [rank], torch.device("cuda", local)
    )
    pipe = make_pipeline(
        SimpleNamespace(
            checkpoint=a.checkpoint, assets_dir=a.assets_dir, fsdp=world > 1
        ),
        rank,
        local,
        world,
    )
    print(f"rank={rank} model ready", flush=True)
    rows = []
    for name, runtime, rope, camera in [
        ("reference", "reference", "native", False),
        (
            "accelerated",
            "accelerated",
            "fused_fp64" if world == 1 else "native",
            world == 1,
        ),
    ]:
        calls = []

        def record(mod, args, output):
            calls.append([digest(x) for x in output])

        hook = pipe.model.register_forward_hook(record)
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            with (
                torch.no_grad(),
                common_runtime(pipe, rope=rope, cache_camera=camera),
                attached(pipe, cfg, codecs, runtime=runtime),
            ):
                video = pipe.generate(
                    Path(a.prompt_file).read_text().strip(),
                    Image.open(a.image).convert("RGB"),
                    action_path=a.action_path,
                    chunk_size=4,
                    max_area=a.max_area,
                    frame_num=a.frames,
                    timesteps_index=[0, 250, 500, 750],
                    shift=5.0,
                    seed=42,
                    offload_model=False,
                )
            torch.cuda.synchronize()
            row = dict(
                runtime=name,
                seconds=time.monotonic() - start,
                shape=None if video is None else list(video.shape),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                video_sha256=None if video is None else digest(video),
                forwards=calls,
            )
            rows.append(row)
            (out / f"{name}.rank{rank}.json").write_text(
                json.dumps(row, indent=2) + "\n"
            )
            print(
                json.dumps({k: v for k, v in row.items() if k != "forwards"}),
                flush=True,
            )
            del video
        finally:
            hook.remove()
    assert (
        rows[0]["forwards"] == rows[1]["forwards"]
    ), "Denoising or clean outputs differ"
    assert rows[0]["video_sha256"] == rows[1]["video_sha256"], "Decoded pixels differ"
    if world > 1:
        dist.barrier()
    (out / ("PASS.json" if rank == 0 else f"PASS.rank{rank}.json")).write_text(
        json.dumps(
            dict(
                passed=True,
                frames=a.frames,
                world_size=world,
                rank=rank,
                max_area=a.max_area,
                forward_count=len(rows[0]["forwards"]),
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    print(
        f"PASS rank={rank} complete trajectory and decoded pixel identity", flush=True
    )


if __name__ == "__main__":
    main()
