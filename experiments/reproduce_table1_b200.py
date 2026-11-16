#!/usr/bin/env python3
"""Compare replicated FA4 and DualKV–FA4 on the Block E workloads.

Run from the repository root. This setup uses a Linux B200 with CUDA 13.

1. Set up PyTorch and install the pinned FA4 revision.
    python3.12 -m venv .venv-fa4
    . .venv-fa4/bin/activate
    python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
    python -m pip install pytest
    python -m pip install 'flash-attn-4[cu13] @ git+https://github.com/Dao-AILab/flash-attention.git@2dd89523b5e28ceeb2ed1802527a77d7a367c8bf#subdirectory=flash_attn/cute'

2. Check attention forward, backward, and one fixed-batch policy update.
   Run on the B200 and confirm the GPU parity tests pass without skips.
    export CUDA_VISIBLE_DEVICES=0
    python -m pytest -q experiments/test_dualkv_fa4.py experiments/test_dualkv_fa4_sparse.py

3. Smoke-test timing for all three methods.
    python experiments/reproduce_table1_b200.py --sparse --smoke --warmup 1 --repeats 1

4. Time all five Block E workloads (FP16, 5 warmups, 10 measurements).
    python experiments/reproduce_table1_b200.py --sparse
   Add --json and redirect stdout to save timings and environment details.

All methods use the same Q/K/V and upstream gradients. The replicated
baseline receives the prompt output gradient on one copy. Timings are
synchronized wall-clock milliseconds with compilation, inputs, and sparse
tile metadata prepared before measurement. The peak includes live inputs,
tile metadata, output gradients, forward/backward intermediates, and input
gradients.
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


def _inputs(n, p, r, dtype, seed, layout):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    inputs = []
    for index, heads in enumerate((H, H_KV, H_KV)):
        prompt = randn(p, heads, D)
        responses = randn(n, r, heads, D)
        if layout == "replicated":
            qkv = torch.cat((prompt.expand(n, -1, -1, -1), responses), dim=1)
            inputs.append(qkv.requires_grad_())
        elif layout == "packed" and index > 0:
            packed = torch.cat((prompt, responses.flatten(0, 1)), dim=0)
            inputs.append(packed.requires_grad_())
        else:
            inputs.extend((prompt.requires_grad_(), responses.requires_grad_()))

    prompt_grad = randn(p, H, D)
    response_grad = randn(n, r, H, D)
    if layout == "composed":
        return (*inputs[::2], *inputs[1::2]), (prompt_grad, response_grad)
    if layout == "packed":
        q_prompt, q_responses, k, v = inputs
        return (q_prompt, k, v, q_responses), (prompt_grad, response_grad)

    grad = torch.empty((n, p + r, H, D), dtype=dtype, device="cuda")
    grad[:, :p].zero_()
    grad[0, :p].copy_(prompt_grad)
    grad[:, p:].copy_(response_grad)
    return tuple(inputs), (grad,)


def _benchmark(forward, layout, n, p, r, dtype, seed, warmup, repeats, build_plan=None):
    try:
        inputs, grad_outputs = _inputs(n, p, r, dtype, seed, layout)
        args = () if build_plan is None else (build_plan(p, r, n, inputs[0].device),)

        def step():
            start = time.perf_counter()
            outputs = forward(*inputs, *args)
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
    methods = (("fa4", "FA4"), ("dualkv_fa4", "DualKV–FA4"))
    comparisons = (("comparison", "Speedup"),)
    if report.get("sparse"):
        methods += (("dualkv_fa4_sparse", "DualKV–FA4 sparse"),)
        comparisons = (
            ("comparison", "Composed speedup"),
            ("sparse_comparison", "Sparse speedup"),
        )
    width = max(13, *(len(label) for _, label in methods))
    print(f"      P    N     R  {'Method':<{width}}   Fwd ms    Bwd ms  Total ms  Peak MiB")
    for row in report["rows"]:
        for method, label in methods:
            result = row[method]
            prefix = f"{row['prompt']:7} {row['rollouts']:4} {row['response']:5}  {label:<{width}}"
            if result is None:
                print(f"{prefix} OOM")
                continue
            peak = result["peak_bytes"] / 2**20
            print(
                f"{prefix} {result['fwd_ms']:9.2f} {result['bwd_ms']:9.2f} "
                f"{result['total_ms']:9.2f} {peak:9.1f}"
            )
        for key, label in comparisons:
            if comparison := row[key]:
                print(
                    f"  {label} {comparison['fwd_speedup']:.2f}× fwd, "
                    f"{comparison['bwd_speedup']:.2f}× bwd, "
                    f"{comparison['total_speedup']:.2f}× total · "
                    f"peak memory reduction {comparison['memory_reduction_pct']:.1f}%"
                )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Run one small shape")
    parser.add_argument("--sparse", action="store_true", help="Also benchmark two-call DualKV–FA4")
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

    methods = [
        (stock_attention, "replicated", None),
        (dualkv_fa4, "composed", None),
    ]
    if args.sparse:
        from dualkv_fa4_sparse import build_sparse_plan, dualkv_fa4_sparse

        methods.append((dualkv_fa4_sparse, "packed", build_sparse_plan))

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
        for forward, layout, build_plan in methods:
            gc.collect()
            torch.cuda.empty_cache()
            results.append(
                _benchmark(
                    forward, layout, n, p, r, dtype, args.seed, args.warmup, args.repeats, build_plan
                )
            )
        baseline, dualkv, *extra = results
        row = {
            "prompt": p,
            "rollouts": n,
            "response": r,
            "fa4": asdict(baseline) if baseline else None,
            "dualkv_fa4": asdict(dualkv) if dualkv else None,
            "comparison": _comparison(baseline, dualkv),
        }
        if args.sparse:
            sparse = extra[0]
            row["dualkv_fa4_sparse"] = asdict(sparse) if sparse else None
            row["sparse_comparison"] = _comparison(baseline, sparse)
        report["rows"].append(row)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
    if args.smoke and any(result is None for result in results):
        parser.exit(1, "Smoke test failed because a method ran out of memory.\n")


if __name__ == "__main__":
    main()
