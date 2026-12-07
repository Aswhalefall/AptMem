# Usage

## Inputs and batches

Camera folders contain `poses.npy` and `intrinsics.npy`. Supported video lengths follow `16*n - 3`, such as 125, 317 and 381 frames.

For batch generation, save a JSON list as `cases.json`:

```json
[
  {
    "id": "example00",
    "image": "examples/00/image.jpg",
    "prompt": "A continuous camera movement through the scene.",
    "action_path": "examples/00",
    "frames": 317,
    "seed": 42
  }
]
```

Pass `--manifest cases.json` in place of the individual input arguments. Completed videos are skipped when rerunning the same command.

## Acceleration

B200 setup: PyTorch 2.7.1 / CUDA 12.8, Triton 3.3.1 and FlashAttention 2.8.3.

- Single GPU: add `--runtime accelerated --rope fused_fp64 --cache-camera`.
- Four GPUs: add `--runtime accelerated` to the distributed command in the README.
- Default runtime: `--runtime reference`.

## Baselines

Use `--method` to select `native_full`, `full`, `fifo`, `attention_sink`, `deep_sink`, `deep_forcing`, `relax` or `worldkv`. Presets are in [`baselines/configs/`](../baselines/configs/).

```bash
python -m aptmem.generate --method worldkv \
  --checkpoint /path/to/14b-causal-fast --assets-dir /path/to/14b-causal-fast \
  --config baselines/configs/worldkv.json \
  --manifest cases.json --output outputs/worldkv
```

## Codec export

To convert an existing training checkpoint:

```bash
python -m aptmem.checkpoint \
  --source /path/to/training-checkpoint \
  --output /path/to/ngsafe_step900 \
  --trust-local-checkpoint
```

Run `python -m aptmem.generate --help` for all options.
