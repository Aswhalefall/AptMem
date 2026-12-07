# Tests

Run from the repository root.

```bash
python -m pytest tests baselines/tests -q
```

Compare reference and accelerated generation on one GPU:

```bash
PYTHONPATH=. python scripts/smoke_runtime.py \
  --checkpoint /path/to/14b-causal-fast --assets-dir /path/to/14b-causal-fast \
  --codecs /path/to/ngsafe_step900 \
  --frames 381 --max-area 399360 --output outputs/test_single
```

For four GPUs:

```bash
PYTHONPATH=. torchrun --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
  --nproc_per_node=4 scripts/smoke_runtime.py \
  --checkpoint /path/to/14b-causal-fast --assets-dir /path/to/14b-causal-fast \
  --codecs /path/to/ngsafe_step900 \
  --frames 125 --max-area 30720 --output outputs/test_sp4
```

Use a new output directory for each run.
