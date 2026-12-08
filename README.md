<h1 align="center">AptMem</h1>
<h3 align="center">What Memory Do World Models Need?</h3>
<p align="center">
  <img src="https://img.shields.io/badge/arXiv-Coming_Soon-8B949E?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=6E7681" alt="arXiv — Coming soon" title="arXiv link coming soon" height="28">
  <a href="https://aswhalefall.github.io/AptMem/">
    <img src="https://img.shields.io/badge/Project_Page-087E86?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project Page" height="28">
  </a>
  <a href="https://huggingface.co/mxuang/AptMem">
    <img src="https://img.shields.io/badge/Model_Weights-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=black" alt="Model Weights" height="28">
  </a>
  <a href="#installation">
    <img src="https://img.shields.io/badge/Quick_Start-3955A3?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Quick Start" height="28">
  </a>
</p>

Inference code for **AptMem**, adaptive memory for long-horizon world generation with LingBot-World v2.

## Results

AptMem achieves **78.30 Overall** on WBench Navigation158. On a single B200, it runs **1.41× faster** than Full KV with **42.6% lower peak GPU memory**.

<p align="center">
  <img src="docs/assets/quality_memory.svg" alt="WBench Overall versus peak GPU memory; bubble area represents latency cubed." width="780">
</p>

| Method | Quality | Setting | Interaction | Consistency | Physical | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Full-history KV | 80.81 | 80.68 | 81.83 | 83.74 | 63.62 | 78.13 |
| FIFO | 79.96 | 79.91 | 73.00 | 80.57 | 54.96 | 73.68 |
| Attention Sink | 80.59 | 79.10 | 80.11 | 81.73 | 60.58 | 76.42 |
| Deep Sink | 81.04 | 79.26 | 81.14 | 82.90 | 62.07 | 77.28 |
| Deep Forcing | 81.20 | 79.43 | **82.34** | 82.86 | 58.52 | 76.87 |
| Relax Forcing | **81.49** | 80.97 | 82.25 | 80.27 | 61.09 | 77.21 |
| WorldKV | 80.50 | 78.73 | 80.39 | 82.22 | 60.87 | 76.54 |
| **AptMem** | 81.21 | **81.90** | 80.57 | **84.10** | **63.70** | **78.30** |

WBench Navigation158, seed 42; higher is better. Efficiency: 381 frames, 832×464, one B200, FlashAttention 2. See the paper for details.

## Installation

Use Python 3.11 with a CUDA-compatible PyTorch and FlashAttention 2 installation.

```bash
git clone https://github.com/Aswhalefall/AptMem.git
cd AptMem
pip install -r requirements.txt
pip install -e . --no-deps
```

Download the [LingBot-World v2 14B causal-fast weights](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast), including T5, VAE and tokenizer assets. Set `--checkpoint` and `--assets-dir` to that directory.

Download the [AptMem codec weights](https://huggingface.co/mxuang/AptMem):

```bash
hf download mxuang/AptMem --local-dir weights/aptmem
```

## Inference

### Single GPU

```bash
python -m aptmem.generate --method aptmem \
  --checkpoint /path/to/14b-causal-fast --assets-dir /path/to/14b-causal-fast \
  --codecs weights/aptmem \
  --image examples/00/image.jpg --prompt-file examples/00/prompt.txt \
  --action-path examples/00 --frames 317 --seed 42 \
  --output outputs/aptmem
```

For single-gpu acceleration like B200, add `--runtime accelerated --rope fused_fp64 --cache-camera`. See [setup](docs/INFERENCE.md#acceleration).

### Four GPUs

```bash
torchrun --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --nproc_per_node=4 \
  -m aptmem.generate --method aptmem --fsdp \
  --checkpoint /path/to/14b-causal-fast --assets-dir /path/to/14b-causal-fast \
  --codecs weights/aptmem \
  --image examples/00/image.jpg --prompt-file examples/00/prompt.txt \
  --action-path examples/00 --frames 317 --seed 42 \
  --output outputs/aptmem_sp4
```

[Batch generation and baselines](docs/INFERENCE.md) · [Test commands](docs/VALIDATION.md)

Preview the project page with `python -m http.server 8080 --directory docs`.

## Acknowledgements

Built on [LingBot-World v2](https://github.com/robbyant/lingbot-world-v2). See [LICENSE.txt](LICENSE.txt) and [third-party notices](baselines/NOTICE.md).
