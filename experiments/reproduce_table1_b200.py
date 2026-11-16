#!/usr/bin/env python3
"""Compare replicated FA4 and composed DualKV–FA4 on the Block E workloads.

Install the pinned CuTe DSL package and run on one B200.

    python -m pip install 'flash-attn-4 @ git+https://github.com/Dao-AILab/flash-attention.git@2dd89523b5e28ceeb2ed1802527a77d7a367c8bf#subdirectory=flash_attn/cute'
    CUDA_VISIBLE_DEVICES=0 python experiments/reproduce_table1_b200.py

Use ``--smoke --warmup 1 --repeats 1`` for a small CUDA check and ``--json``
for machine-readable results. Run the DualKV–FA4 parity tests before timing.

Both methods use the same Q/K/V and upstream gradients. The replicated
baseline receives the prompt output gradient on one copy. Timings are
synchronized wall-clock milliseconds with compilation and inputs prepared
before measurement. The peak includes live inputs, output gradients,
forward/backward intermediates, and input gradients.
"""

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version

import torch


H, H_KV, D = 32, 8, 128
R = 2048
WORKLOADS = [(28, 4096), (28, 16384), (16, 32768), (28, 32768), (16, 65536)]


@dataclass(frozen=True)
class Result:
    fwd_ms: float
    bwd_ms: float
    total_ms: float
    peak_bytes: int


def _inputs(n, p, r, dtype, seed, shared):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    inputs = []
    for heads in (H, H_KV, H_KV):
        prompt = randn(p, heads, D)
        responses = randn(n, r, heads, D)
        if shared:
            inputs.append((prompt.requires_grad_(), responses.requires_grad_()))
        else:
            qkv = torch.cat((prompt.expand(n, -1, -1, -1), responses), dim=1)
            inputs.append(qkv.requires_grad_())

    prompt_grad = randn(p, H, D)
    response_grad = randn(n, r, H, D)
    if shared:
        prompts, responses = zip(*inputs)
        return (*prompts, *responses), (prompt_grad, response_grad)

    grad = torch.empty((n, p + r, H, D), dtype=dtype, device="cuda")
    grad[:, :p].zero_()
    grad[0, :p].copy_(prompt_grad)
    grad[:, p:].copy_(response_grad)
    return tuple(inputs), (grad,)


def _benchmark(forward, shared, n, p, r, dtype, seed, warmup, repeats):
    try:
        inputs, grad_outputs = _inputs(n, p, r, dtype, seed, shared)

        def step():
            start = time.perf_counter()
            outputs = forward(*inputs)
            torch.cuda.synchronize()
            after_fwd = time.perf_counter()
            torch.autograd.backward(outputs, grad_outputs)
            torch.cuda.synchronize()
            after_bwd = time.perf_counter()
            for tensor in inputs:
                tensor.grad = None
            return (after_fwd - start) * 1e3, (after_bwd - after_fwd) * 1e3

        torch.cuda.synchronize()
        for _ in range(warmup):
            step()
        torch.cuda.reset_peak_memory_stats()
        fwd, bwd = zip(*(step() for _ in range(repeats)))
        fwd_ms = sorted(fwd)[len(fwd) // 2]
        bwd_ms = sorted(bwd)[len(bwd) // 2]
        return Result(
            fwd_ms, bwd_ms, fwd_ms + bwd_ms, torch.cuda.max_memory_allocated()
        )
    except torch.cuda.OutOfMemoryError:
        return None


def _comparison(baseline, dualkv):
    if baseline is None or dualkv is None:
        return None
    return {
        "fwd_speedup": baseline.fwd_ms / dualkv.fwd_ms,
        "bwd_speedup": baseline.bwd_ms / dualkv.bwd_ms,
        "total_speedup": baseline.total_ms / dualkv.total_ms,
        "memory_reduction_pct": 100 * (1 - dualkv.peak_bytes / baseline.peak_bytes),
    }


def _print_table(report):
    print(f"{report['gpu']} · {report['dtype']} · {H} Q heads · {H_KV} KV heads · d={D}")
    print("      P    N     R  Method          Fwd ms    Bwd ms  Total ms  Peak MiB")
    for row in report["rows"]:
        for method, label in (("fa4", "FA4"), ("dualkv_fa4", "DualKV–FA4")):
            result = row[method]
            prefix = f"{row['prompt']:7} {row['rollouts']:4} {row['response']:5}  {label:<13}"
            if result is None:
                print(f"{prefix} OOM")
                continue
            peak = result["peak_bytes"] / 2**20
            print(
                f"{prefix} {result['fwd_ms']:9.2f} {result['bwd_ms']:9.2f} "
                f"{result['total_ms']:9.2f} {peak:9.1f}"
            )
        if comparison := row["comparison"]:
            print(
                f"  Speedup {comparison['fwd_speedup']:.2f}× fwd, "
                f"{comparison['bwd_speedup']:.2f}× bwd, "
                f"{comparison['total_speedup']:.2f}× total · "
                f"peak memory reduction {comparison['memory_reduction_pct']:.1f}%"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Run one small shape")
    parser.add_argument("--json", action="store_true", help="Produce JSON instead of a table")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        parser.error("This benchmark requires an SM100-class CUDA GPU")

    from flash_attn import cute

    from dualkv_fa4 import dualkv_fa4

    try:
        fa4_version = version("flash-attn-4")
    except PackageNotFoundError:
        fa4_version = None

    def stock_attention(q, k, v):
        out, _ = cute.flash_attn_func(q, k, v, causal=True)
        return (out,)

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "fa4_version": fa4_version,
        "fa4_module": cute.__file__,
        "q_heads": H,
        "kv_heads": H_KV,
        "head_dim": D,
        **vars(args),
        "rows": [],
    }
    r = 256 if args.smoke else R
    for n, p in ([(2, 256)] if args.smoke else WORKLOADS):
        results = []
        for forward, shared in ((stock_attention, False), (dualkv_fa4, True)):
            gc.collect()
            torch.cuda.empty_cache()
            results.append(
                _benchmark(forward, shared, n, p, r, dtype, args.seed, args.warmup, args.repeats)
            )
        baseline, dualkv = results
        report["rows"].append({
            "prompt": p,
            "rollouts": n,
            "response": r,
            "fa4": asdict(baseline) if baseline else None,
            "dualkv_fa4": asdict(dualkv) if dualkv else None,
            "comparison": _comparison(baseline, dualkv),
        })
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)


if __name__ == "__main__":
    main()
