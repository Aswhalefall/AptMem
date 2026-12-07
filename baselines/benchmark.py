"""CPU-only synthetic KV microbenchmark. No checkpoint loading or video generation."""
import argparse
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import platform
import statistics
import time
import torch
from .config import METHODS, preset
from .cpu_native import attention_module, definitions
from .memory import Memory
from .metrics import JSONL


def native_freqs(dim, length=1024):
    ns = dict(torch=torch)
    definitions('wan/modules/model.py', ['rope_params'], ns)
    c = dim//2
    return torch.cat([ns['rope_params'](length, n*2) for n in (c-2*(c//3), c//3, c//3)], 1)


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    freq = native_freqs(args.dim, max(1024, args.chunks*args.chunk_frames+1))
    rope = attention_module().causal_rope_apply
    grid = torch.tensor([[args.chunk_frames, 1, args.frame_tokens]])
    generator = torch.Generator().manual_seed(args.seed)
    shape = (1, args.chunk_frames*args.frame_tokens, args.heads, args.dim)
    # Shared Q/K/V fixtures are outside all timed regions. Not model-generated traces.
    stream = []
    for chunk in range(args.chunks):
        states = []
        for step in range(args.steps+1):
            q, k, v = [torch.randn(shape, generator=generator) for _ in range(3)]
            states.append((rope(q, grid, freq, chunk*args.chunk_frames), k,
                           rope(k, grid, freq, chunk*args.chunk_frames), v))
        stream.append(states)
    poses = torch.eye(4).repeat(args.chunks, 1, 1)
    poses[:,0,3] = torch.arange(args.chunks).remainder(7).float()
    rows = []
    for method in args.methods.split(','):
        config = preset(method, profile=True)
        if args.chunk_frames != 3:
            raise ValueError('paper presets in this benchmark use 3 latent frames per chunk')
        totals = []
        for repeat in range(args.repeats):
            logger = JSONL(output/f'{method}.r{repeat}.jsonl')
            memory = Memory(config, args.heads, freqs=freq, poses=poses,
                            chunk_frames=args.chunk_frames, callback=logger)
            # Kernel warmup on separate disposable state, excluded from measured stream.
            warm = Memory(config, args.heads, freqs=freq, poses=poses, chunk_frames=args.chunk_frames)
            warm.forward(*stream[0][0], 0, args.frame_tokens)
            del warm
            start = time.perf_counter()
            for chunk, states in enumerate(stream):
                for step, tensors in enumerate(states):
                    result = memory.forward(*tensors, chunk*shape[1], args.frame_tokens, clean=step==args.steps)
                    if not torch.isfinite(result).all():
                        raise RuntimeError('nonfinite attention output')
                memory.finalize_clean()
            elapsed = time.perf_counter()-start
            totals.append(elapsed)
            logger.close()
            stats = memory.stats
            del memory
        rows.append(dict(method=method, config=asdict(config), wall_seconds=totals,
                         wall_median_seconds=statistics.median(totals),
                         final_repeat_stats=stats, gpu_peak_allocated_bytes=None,
                         gpu_peak_reserved_bytes=None))
    root = Path(__file__).resolve().parents[1]
    source_paths = list((root/'baselines').glob('*.py')) + [root/'baselines/sources.lock.json', root/'wan/modules/model.py', root/'wan/modules/model_fast.py']
    source_hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    summary = dict(schema='lingbot_baseline_cpu_benchmark_v1', source_sha256=source_hashes,
                   scope='synthetic CPU KV only; NOT video quality, GPU FPS, DiT FLOPs or end-to-end latency',
                   torch=torch.__version__, python=platform.python_version(), args=vars(args), results=rows,
                   timings_include='synchronized instrumentation, Python, logging and finite checks; not fixture construction',
                   flops_definition='QK+AV dense attention only, multiply-add=2; selector/projections/softmax excluded')
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps([dict(method=r['method'], median_s=r['wall_median_seconds'],
                           **r['final_repeat_stats']) for r in rows], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--chunks', type=int, default=16)
    p.add_argument('--chunk-frames', type=int, default=3)
    p.add_argument('--frame-tokens', type=int, default=16)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261003)
    args = p.parse_args()
    if min(args.chunks,args.frame_tokens,args.heads,args.steps,args.repeats,args.threads) < 1:
        p.error('counts must be positive')
    if args.dim < 6 or args.dim%2:
        p.error('dim must be even and at least 6')
    if any(m not in METHODS for m in args.methods.split(',')):
        p.error('invalid method')
    run(args)

if __name__ == '__main__':
    main()
