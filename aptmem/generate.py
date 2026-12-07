"""Resident-model generation for AptMem and frozen-backbone baseline ports."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import hashlib
import json
import os
import time

from .runtime import RUNTIME_CHOICES, normalize_runtime


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method",
        choices=[
            "aptmem",
            "native_full",
            "full",
            "fifo",
            "attention_sink",
            "worldkv",
            "relax",
            "deep_sink",
            "deep_forcing",
        ],
        default="aptmem",
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--assets-dir", required=True)
    p.add_argument("--codecs", help="Tensor-only AptMem export directory")
    p.add_argument("--config", help="AptMem config or baseline preset override JSON")
    p.add_argument("--image")
    p.add_argument("--prompt-file")
    p.add_argument("--action-path")
    p.add_argument(
        "--latent-camera",
        help="Optional precomputed absolute OpenCV camera poses [latent_frames,4,4]",
    )
    p.add_argument(
        "--manifest", help="JSON list of cases; one model load for the entire list"
    )
    p.add_argument("--output", required=True)
    p.add_argument("--frames", type=int, default=317)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-area", type=int, default=399360)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument(
        "--fsdp",
        action="store_true",
        help="FULL_SHARD DiT parameters; keep four-way sequence parallelism",
    )
    p.add_argument(
        "--skip-decode",
        action="store_true",
        help="Compute-only smoke; no video, not benchmark-comparable",
    )
    p.add_argument(
        "--runtime",
        type=normalize_runtime,
        choices=RUNTIME_CHOICES,
        default="reference",
        help="Reference path or qualified compact-memory acceleration",
    )
    p.add_argument("--rope", choices=("native", "fused_fp64"), default="native")
    p.add_argument(
        "--cache-camera",
        action="store_true",
        help="Reuse camera conditioning within each chunk (all methods)",
    )
    return p


def make_pipeline(args, rank, local, world):
    import torch
    import torch.distributed as dist
    from functools import partial
    from wan import WanI2VCausal
    from wan.image2video import T5EncoderModel
    from wan.configs import WAN_CONFIGS
    from wan.distributed.fsdp import shard_model
    from torch.distributed.fsdp import ShardingStrategy
    from .loading import streaming_loader

    class TextEncoder:
        def __init__(self, **kwargs):
            self.encoder = T5EncoderModel(**kwargs) if rank == 0 else None

        def __call__(self, texts, device):
            result = [self.encoder(texts, torch.device("cpu")) if rank == 0 else None]
            if world > 1:
                dist.broadcast_object_list(result, src=0)
            return result[0]

    class Pipeline(WanI2VCausal):
        def _configure_model(
            self, model, use_sp, dit_fsdp, shard_fn, convert_model_dtype
        ):
            shard_fn = partial(
                shard_model,
                device_id=local,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
            )
            return super()._configure_model(
                model, use_sp, dit_fsdp, shard_fn, convert_model_dtype
            )

    return Pipeline(
        config=WAN_CONFIGS["i2v-A14B"],
        checkpoint_dir=args.checkpoint,
        assets_dir=args.assets_dir,
        device_id=local,
        rank=rank,
        t5_cpu=True,
        dit_fsdp=args.fsdp,
        use_sp=world > 1,
        local_attn_size=-1,
        sink_size=0,
        infer_mode="causal_fast",
        convert_model_dtype=True,
        dit_loader=streaming_loader,
        text_encoder_cls=TextEncoder,
    )


def main():
    p = parser()
    a = p.parse_args()
    if a.method == "aptmem" and not a.codecs:
        p.error("--codecs is required for AptMem")
    if a.method != "aptmem" and a.runtime != "reference":
        p.error(
            "--runtime applies to AptMem; --rope and --cache-camera apply to every method"
        )
    if a.manifest:
        cases = json.loads(Path(a.manifest).read_text())
    else:
        if not all((a.image, a.prompt_file, a.action_path)):
            p.error("Supply --manifest or image, prompt-file and action-path")
        cases = [
            dict(
                id="video",
                image=a.image,
                prompt=Path(a.prompt_file).read_text().strip(),
                action_path=a.action_path,
                frames=a.frames,
                seed=a.seed,
                latent_camera=a.latent_camera,
            )
        ]
    if not isinstance(cases, list) or not cases:
        p.error("Manifest must be a nonempty JSON list")
    seen = set()
    import numpy as np

    for c in cases:
        ident = c["id"]
        if (
            not ident
            or Path(ident).name != ident
            or ident in (".", "..")
            or ident in seen
        ):
            p.error("Unique single-component case IDs required")
        seen.add(ident)
        c.setdefault("frames", a.frames)
        c.setdefault("seed", a.seed)
        if c["seed"] < 0 or c["frames"] < 13 or (c["frames"] + 3) % 16:
            p.error(
                "Four-latent chunks require frames = 16*n - 3; explicit nonnegative seed"
            )
        poses = np.load(Path(c["action_path"]) / "poses.npy", allow_pickle=False)
        if len(poses) < c["frames"]:
            p.error("Camera input shorter than requested video")
    import torch
    import torch.distributed as dist
    from PIL import Image
    from .checkpoint import load_config, load_codecs, sha256
    from .integration import attached

    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world not in (1, 4):
        p.error("Use one GPU or four-way sequence parallelism")
    if a.fsdp and world == 1:
        p.error("--fsdp requires a distributed launch")
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group(
            "nccl", timeout=timedelta(minutes=30), device_id=torch.device("cuda", local)
        )
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        config = load_config(a.config) if a.method == "aptmem" else None
        codecs = (
            load_codecs(
                a.codecs,
                config,
                range(4) if world == 1 else [rank],
                torch.device("cuda", local),
            )
            if config
            else None
        )
        started = time.monotonic()
        pipe = make_pipeline(a, rank, local, world)
        load_seconds = time.monotonic() - started
        print(f"rank={rank} model_ready load_seconds={load_seconds:.1f}", flush=True)
        source_root = Path(__file__).resolve().parents[1]
        sources = {
            str(x.relative_to(source_root)): sha256(x)
            for folder in ("aptmem", "baselines", "wan")
            for x in (source_root / folder).rglob("*.py")
        }
        for case in cases:
            out = output / case["id"]
            out.mkdir(exist_ok=True)
            inputs = [
                Path(case["image"]),
                Path(case["action_path"]) / "poses.npy",
                Path(case["action_path"]) / "intrinsics.npy",
            ]
            if case.get("latent_camera"):
                inputs.append(Path(case["latent_camera"]))
            contract = dict(
                case=case,
                method=a.method,
                config=config,
                baseline_config=(
                    None
                    if config or not a.config
                    else json.loads(Path(a.config).read_text())
                ),
                input_sha256={str(x): sha256(x) for x in inputs},
                sources=sources,
                max_area=a.max_area,
                fps=a.fps,
                skip_decode=a.skip_decode,
                checkpoint=str(Path(a.checkpoint).resolve()),
                world_size=world,
                fsdp=a.fsdp,
                runtime=a.runtime,
                rope=a.rope,
                cache_camera=a.cache_camera,
                codec_manifest=(
                    None
                    if not config
                    else json.loads((Path(a.codecs) / "manifest.json").read_text())
                ),
            )
            digest = hashlib.sha256(
                json.dumps(contract, sort_keys=True).encode()
            ).hexdigest()
            marker = out / "COMPLETE.json"
            if marker.exists():
                done = json.loads(marker.read_text())
                if done["contract_sha256"] != digest:
                    raise ValueError(
                        "Completed case has a different contract; choose a new output directory"
                    )
                if (
                    not a.skip_decode
                    and sha256(out / "video.mp4") != done["video_sha256"]
                ):
                    raise ValueError("Completed video checksum mismatch")
                continue
            previous = out / "CONTRACT.json"
            if previous.exists() and json.loads(previous.read_text()) != contract:
                raise ValueError("Incomplete case contract changed; use a new output")
            if rank == 0:
                previous.write_text(json.dumps(contract, indent=2) + "\n")
            if world > 1:
                dist.barrier()
            pipe.latent_camera_poses = (
                np.load(case["latent_camera"], allow_pickle=False)
                if case.get("latent_camera")
                else None
            )
            if config:
                context = attached(pipe, config, codecs, runtime=a.runtime)
            elif a.method == "native_full":
                context = nullcontext()
            else:
                from baselines.config import preset
                from baselines.integration import (
                    attached as baseline_attached,
                    camera_chunk_poses,
                )

                overrides = (
                    {} if not a.config else json.loads(Path(a.config).read_text())
                )
                if overrides.pop("method", a.method) != a.method:
                    raise ValueError("Baseline preset method mismatch")
                cfg = preset(a.method, **overrides)
                poses = (
                    torch.from_numpy(
                        pipe.latent_camera_poses.reshape(-1, 4, 4, 4).mean(1)
                    ).float()
                    if pipe.latent_camera_poses is not None
                    else camera_chunk_poses(case["action_path"], case["frames"], 4)
                )
                context = baseline_attached(pipe, cfg, chunk_frames=4, poses=poses)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            from .runtime import common_runtime

            with (
                torch.no_grad(),
                common_runtime(pipe, rope=a.rope, cache_camera=a.cache_camera),
                context,
            ):
                video = pipe.generate(
                    case["prompt"],
                    Image.open(case["image"]).convert("RGB"),
                    action_path=case["action_path"],
                    chunk_size=4,
                    max_area=a.max_area,
                    frame_num=case["frames"],
                    timesteps_index=[0, 250, 500, 750],
                    shift=5.0,
                    seed=case["seed"],
                    offload_model=False,
                    decode_video=not a.skip_decode,
                )
            torch.cuda.synchronize()
            stats = dict(
                seconds=time.monotonic() - start,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            (out / f"rank{rank}.json").write_text(json.dumps(stats, indent=2) + "\n")
            if rank == 0:
                if not a.skip_decode:
                    if (
                        video.shape[1] != case["frames"]
                        or not torch.isfinite(video).all()
                    ):
                        raise ValueError("Invalid generated video")
                    import imageio.v2 as imageio

                    rgb = (
                        ((video.float().clamp(-1, 1) + 1) * 127.5)
                        .permute(1, 2, 3, 0)
                        .round()
                        .byte()
                        .cpu()
                        .numpy()
                    )
                    imageio.mimwrite(
                        out / "video.tmp.mp4",
                        rgb,
                        fps=a.fps,
                        codec="libx264",
                        quality=8,
                        macro_block_size=1,
                    )
                    (out / "video.tmp.mp4").replace(out / "video.mp4")
                marker.write_text(
                    json.dumps(
                        dict(
                            contract_sha256=digest,
                            video_sha256=(
                                None if a.skip_decode else sha256(out / "video.mp4")
                            ),
                            model_load_seconds=load_seconds,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                print(f"complete {case['id']} {stats}", flush=True)
            if world > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
