#!/usr/bin/env python3
"""H100 extension of Paper Table 1 with FA2 and FA3 backends.

Benchmarks four methods on one SM90-class GPU:

* FA2 with the replicated ``N * (P + R)`` layout;
* DualKV + FA2 with the prompt-once ``P + N * R`` layout;
* FA3 with the replicated ``N * (P + R)`` layout;
* DualKV + FA3 with the prompt-once ``P + N * R`` layout.

The tensor dimensions and timing protocol match ``reproduce_table1.py``:
Qwen3-8B dimensions (H=32, H_k=8, d=128, GQA 4:1), fp16, R=2048,
five warmup iterations, and the median of ten measurements.

Before using the performance numbers, run the validated FA3 H100 Table 1
correctness test:

    pytest -q \
      flash-attention/hopper/test_dualkv.py::test_table1_prompt_once_kernel_contract_qwen3_fp16

Usage:
    CUDA_VISIBLE_DEVICES=0 python experiments/reproduce_table1_h100.py
"""

import gc
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch


WARMUP = 5
MEASURE = 10
H, H_k, d = 32, 8, 128
R = 2048
CONFIGS = [
    (28, 4096),
    (28, 16384),
    (16, 32768),
    (28, 32768),
    (16, 65536),
]


StandardAttention = Callable[..., torch.Tensor]
DualKVAttention = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class BenchResult:
    fwd_ms: float
    bwd_ms: float
    peak_mb: float

    @property
    def combined_ms(self) -> float:
        return self.fwd_ms + self.bwd_ms


def _sync() -> None:
    torch.cuda.synchronize()


def _reset() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _clear_grads(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        tensor.grad = None


def _median(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def _bench_standard(attention: StandardAttention, N: int, P: int) -> BenchResult:
    """Benchmark a standard FA backend on N replicated prompt-response sequences."""
    seqlen = P + R
    total = N * seqlen
    dtype = torch.float16
    device = "cuda"

    q = torch.randn(total, H, d, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(total, H_k, d, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(total, H_k, d, dtype=dtype, device=device, requires_grad=True)
    cu = torch.arange(
        0, (N + 1) * seqlen, seqlen, dtype=torch.int32, device=device
    )

    for _ in range(WARMUP):
        out = attention(q, k, v, cu, cu, seqlen, seqlen, causal=True)
        out.sum().backward()
        _clear_grads(q, k, v)
        _sync()

    _reset()
    fwd_times, bwd_times = [], []
    for _ in range(MEASURE):
        _sync()
        start = time.perf_counter()
        out = attention(q, k, v, cu, cu, seqlen, seqlen, causal=True)
        _sync()
        fwd_end = time.perf_counter()
        out.sum().backward()
        _sync()
        bwd_end = time.perf_counter()
        fwd_times.append((fwd_end - start) * 1000)
        bwd_times.append((bwd_end - fwd_end) * 1000)
        _clear_grads(q, k, v)

    return BenchResult(
        fwd_ms=_median(fwd_times),
        bwd_ms=_median(bwd_times),
        peak_mb=torch.cuda.max_memory_allocated() / (1024**2),
    )


def _bench_standard_fixed(
    attention: StandardAttention, N: int, P: int
) -> BenchResult:
    """Benchmark FA3 on its correct fixed-length batched GQA path."""
    seqlen = P + R
    dtype = torch.float16
    device = "cuda"

    q = torch.randn(
        N, seqlen, H, d, dtype=dtype, device=device, requires_grad=True
    )
    k = torch.randn(
        N, seqlen, H_k, d, dtype=dtype, device=device, requires_grad=True
    )
    v = torch.randn(
        N, seqlen, H_k, d, dtype=dtype, device=device, requires_grad=True
    )

    for _ in range(WARMUP):
        out = attention(q, k, v, causal=True)
        out.sum().backward()
        _clear_grads(q, k, v)
        _sync()

    _reset()
    fwd_times, bwd_times = [], []
    for _ in range(MEASURE):
        _sync()
        start = time.perf_counter()
        out = attention(q, k, v, causal=True)
        _sync()
        fwd_end = time.perf_counter()
        out.sum().backward()
        _sync()
        bwd_end = time.perf_counter()
        fwd_times.append((fwd_end - start) * 1000)
        bwd_times.append((bwd_end - fwd_end) * 1000)
        _clear_grads(q, k, v)

    return BenchResult(
        fwd_ms=_median(fwd_times),
        bwd_ms=_median(bwd_times),
        peak_mb=torch.cuda.max_memory_allocated() / (1024**2),
    )


def _bench_dualkv(attention: DualKVAttention, N: int, P: int) -> BenchResult:
    """Benchmark a DualKV backend on the prompt-once Table 1 layout."""
    total_q = P + N * R
    dtype = torch.float16
    device = "cuda"

    q = torch.randn(total_q, H, d, dtype=dtype, device=device, requires_grad=True)
    k_ctx = torch.randn(P, H_k, d, dtype=dtype, device=device, requires_grad=True)
    v_ctx = torch.randn(P, H_k, d, dtype=dtype, device=device, requires_grad=True)
    k_dec = torch.randn(
        N * R, H_k, d, dtype=dtype, device=device, requires_grad=True
    )
    v_dec = torch.randn(
        N * R, H_k, d, dtype=dtype, device=device, requires_grad=True
    )

    cu_q = torch.zeros(N + 1, dtype=torch.int32, device=device)
    cu_q[1] = P + R
    for sequence_idx in range(2, N + 1):
        cu_q[sequence_idx] = cu_q[sequence_idx - 1] + R
    cu_k_dec = torch.arange(
        0, (N + 1) * R, R, dtype=torch.int32, device=device
    )
    max_seqlen_q = P + R

    for _ in range(WARMUP):
        out = attention(
            q,
            k_ctx,
            v_ctx,
            k_dec,
            v_dec,
            cu_q,
            cu_k_dec,
            max_seqlen_q,
            P,
            R,
            causal=True,
        )
        out.sum().backward()
        _clear_grads(q, k_ctx, v_ctx, k_dec, v_dec)
        _sync()

    _reset()
    fwd_times, bwd_times = [], []
    for _ in range(MEASURE):
        _sync()
        start = time.perf_counter()
        out = attention(
            q,
            k_ctx,
            v_ctx,
            k_dec,
            v_dec,
            cu_q,
            cu_k_dec,
            max_seqlen_q,
            P,
            R,
            causal=True,
        )
        _sync()
        fwd_end = time.perf_counter()
        out.sum().backward()
        _sync()
        bwd_end = time.perf_counter()
        fwd_times.append((fwd_end - start) * 1000)
        bwd_times.append((bwd_end - fwd_end) * 1000)
        _clear_grads(q, k_ctx, v_ctx, k_dec, v_dec)

    return BenchResult(
        fwd_ms=_median(fwd_times),
        bwd_ms=_median(bwd_times),
        peak_mb=torch.cuda.max_memory_allocated() / (1024**2),
    )


# Backend adapters. Imports stay local so missing FA2 or FA3 installations produce
# an error only when that backend is selected.
def bench_fa2(N: int, P: int) -> BenchResult:
    from flash_attn import flash_attn_varlen_func

    return _bench_standard(flash_attn_varlen_func, N, P)


def bench_dualkv_fa2(N: int, P: int) -> BenchResult:
    from flash_attn import flash_attn_dualkv_varlen_func

    return _bench_dualkv(flash_attn_dualkv_varlen_func, N, P)


def bench_fa3(N: int, P: int) -> BenchResult:
    from flash_attn_interface import flash_attn_func

    return _bench_standard_fixed(flash_attn_func, N, P)


def bench_dualkv_fa3(N: int, P: int) -> BenchResult:
    from flash_attn_interface import flash_attn_dualkv_varlen_func

    return _bench_dualkv(flash_attn_dualkv_varlen_func, N, P)


def _response_rows(output: torch.Tensor, N: int, P: int) -> torch.Tensor:
    seqlen = P + R
    return torch.cat(
        [
            output[sequence_idx * seqlen + P : (sequence_idx + 1) * seqlen]
            for sequence_idx in range(N)
        ],
        dim=0,
    )


def check_correctness(N: int, P: int) -> dict[str, tuple[bool, float]]:
    """Run a forward preflight for all four backends on identical inputs."""
    from flash_attn import flash_attn_dualkv_varlen_func as dualkv_fa2
    from flash_attn import flash_attn_varlen_func as fa2
    from flash_attn_interface import (
        flash_attn_dualkv_varlen_func as dualkv_fa3,
    )
    from flash_attn_interface import flash_attn_func as fa3

    dtype = torch.float16
    device = "cuda"
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    seqlen = P + R
    prompt_k = torch.randn(P, H_k, d, dtype=dtype, device=device)
    prompt_v = torch.randn(P, H_k, d, dtype=dtype, device=device)
    prompt_q = torch.randn(P, H, d, dtype=dtype, device=device)

    q_parts, k_parts, v_parts = [], [], []
    response_q, response_k, response_v = [], [], []
    for _ in range(N):
        q_i = torch.randn(R, H, d, dtype=dtype, device=device)
        k_i = torch.randn(R, H_k, d, dtype=dtype, device=device)
        v_i = torch.randn(R, H_k, d, dtype=dtype, device=device)
        response_q.append(q_i)
        response_k.append(k_i)
        response_v.append(v_i)
        q_parts.extend((prompt_q.clone(), q_i))
        k_parts.extend((prompt_k.clone(), k_i))
        v_parts.extend((prompt_v.clone(), v_i))

    q_standard = torch.cat(q_parts, dim=0)
    k_standard = torch.cat(k_parts, dim=0)
    v_standard = torch.cat(v_parts, dim=0)
    cu_standard = torch.arange(
        0, (N + 1) * seqlen, seqlen, dtype=torch.int32, device=device
    )

    q_dualkv = torch.cat((prompt_q, *response_q), dim=0)
    k_decoded = torch.cat(response_k, dim=0)
    v_decoded = torch.cat(response_v, dim=0)
    cu_q = torch.zeros(N + 1, dtype=torch.int32, device=device)
    cu_q[1] = P + R
    for sequence_idx in range(2, N + 1):
        cu_q[sequence_idx] = cu_q[sequence_idx - 1] + R
    cu_k_decoded = torch.arange(
        0, (N + 1) * R, R, dtype=torch.int32, device=device
    )

    with torch.no_grad():
        out_fa2 = fa2(
            q_standard,
            k_standard,
            v_standard,
            cu_standard,
            cu_standard,
            seqlen,
            seqlen,
            causal=True,
        )
        out_dualkv_fa2 = dualkv_fa2(
            q_dualkv,
            prompt_k,
            prompt_v,
            k_decoded,
            v_decoded,
            cu_q,
            cu_k_decoded,
            P + R,
            P,
            R,
            causal=True,
        )
        out_fa3 = fa3(
            q_standard.reshape(N, seqlen, H, d),
            k_standard.reshape(N, seqlen, H_k, d),
            v_standard.reshape(N, seqlen, H_k, d),
            causal=True,
        ).reshape_as(q_standard)
        out_dualkv_fa3 = dualkv_fa3(
            q_dualkv,
            prompt_k,
            prompt_v,
            k_decoded,
            v_decoded,
            cu_q,
            cu_k_decoded,
            P + R,
            P,
            R,
            causal=True,
        )

    reference_responses = _response_rows(out_fa2, N, P)
    candidates = {
        "DualKV-FA2 vs FA2 responses": (out_dualkv_fa2[P:], 1e-3, 1e-3),
        "FA3 vs FA2 responses": (
            _response_rows(out_fa3, N, P),
            1e-2,
            1e-3,
        ),
        "DualKV-FA3 vs FA2 responses": (
            out_dualkv_fa3[P:],
            1e-2,
            1e-3,
        ),
    }
    checks = {}
    for label, (candidate, atol, rtol) in candidates.items():
        max_error = (candidate - reference_responses).abs().max().item()
        checks[label] = (
            torch.allclose(
                candidate, reference_responses, atol=atol, rtol=rtol
            ),
            max_error,
        )

    full_max_error = (out_dualkv_fa3 - out_dualkv_fa2).abs().max().item()
    checks["DualKV-FA3 vs DualKV-FA2 full output"] = (
        torch.allclose(
            out_dualkv_fa3, out_dualkv_fa2, atol=1e-2, rtol=1e-3
        ),
        full_max_error,
    )
    return checks


def _run_benchmark(
    benchmark: Callable[[int, int], BenchResult], N: int, P: int
) -> Optional[BenchResult]:
    try:
        return benchmark(N, P)
    except torch.cuda.OutOfMemoryError:
        _reset()
        return None


def _speedup(
    baseline: Optional[BenchResult], dualkv: Optional[BenchResult]
) -> tuple[str, str, str, str]:
    if baseline is not None and dualkv is not None:
        return (
            f"{baseline.fwd_ms / dualkv.fwd_ms:.2f}x",
            f"{baseline.bwd_ms / dualkv.bwd_ms:.2f}x",
            f"{baseline.combined_ms / dualkv.combined_ms:.2f}x",
            f"{(1 - dualkv.peak_mb / baseline.peak_mb) * 100:.0f}%",
        )
    if baseline is None and dualkv is not None:
        return "inf", "inf", "inf", "---"
    return "---", "---", "---", "---"


def _print_result(
    N: int,
    P: int,
    method: str,
    result: Optional[BenchResult],
    speedup: tuple[str, str, str, str] = ("---", "---", "---", "---"),
) -> None:
    if result is None:
        timing = f"{'OOM':>9} {'OOM':>9} {'OOM':>9} {'OOM':>9}"
    else:
        timing = (
            f"{result.fwd_ms:9.1f} {result.bwd_ms:9.1f} "
            f"{result.combined_ms:9.1f} {result.peak_mb:9.0f}"
        )
    speedup_text = " ".join(f"{value:>7}" for value in speedup)
    print(f"{N:4d} {P:7d} {method:<12} {timing} | {speedup_text}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("reproduce_table1_h100.py requires a CUDA GPU")

    torch.cuda.set_device("cuda:0")
    capability = torch.cuda.get_device_capability(0)
    if capability[0] < 9:
        raise RuntimeError(
            "FA3 requires an SM90-class GPU; "
            f"detected compute capability {capability[0]}.{capability[1]}"
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {capability[0]}.{capability[1]}")
    print(f"PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}")

    print(f"\n{'=' * 96}")
    print("Four-backend forward correctness preflight")
    print(f"{'=' * 96}")
    all_pass = True
    for N, P in ((4, 4096), (4, 16384)):
        checks = check_correctness(N, P)
        for label, (matches, max_error) in checks.items():
            status = "PASS" if matches else "FAIL"
            print(
                f"  N={N:2d}, P={P:5d}: {status:<4} "
                f"{label} (max_err={max_error:.2e})"
            )
            all_pass &= matches
        _reset()
    if not all_pass:
        raise RuntimeError(
            "Correctness preflight failed; refusing to report benchmark numbers"
        )

    print("\nTable 1 backward correctness is covered by:")
    print(
        "  pytest -q "
        "flash-attention/hopper/test_dualkv.py::"
        "test_table1_prompt_once_kernel_contract_qwen3_fp16"
    )

    print(f"\n{'=' * 112}")
    print(
        "H100 Table 1 extension "
        f"(H={H}, H_k={H_k}, d={d}, R={R}, fp16, "
        f"warmup={WARMUP}, measure={MEASURE})"
    )
    print(f"{'=' * 112}")
    print(
        f"{'N':>4} {'P':>7} {'Method':<12} "
        f"{'fwd ms':>9} {'bwd ms':>9} {'f+b ms':>9} {'peak MB':>9} | "
        f"{'fwd sp':>7} {'bwd sp':>7} {'f+b sp':>7} {'Mem down':>7}"
    )
    print("-" * 112)

    methods = (
        ("FA2", bench_fa2),
        ("DualKV-FA2", bench_dualkv_fa2),
        ("FA3", bench_fa3),
        ("DualKV-FA3", bench_dualkv_fa3),
    )
    for N, P in CONFIGS:
        results = {}
        for name, benchmark in methods:
            _reset()
            results[name] = _run_benchmark(benchmark, N, P)

        fa2_speedup = _speedup(results["FA2"], results["DualKV-FA2"])
        fa3_speedup = _speedup(results["FA3"], results["DualKV-FA3"])
        _print_result(N, P, "FA2", results["FA2"])
        _print_result(N, P, "DualKV-FA2", results["DualKV-FA2"], fa2_speedup)
        _print_result(N, P, "FA3", results["FA3"])
        _print_result(N, P, "DualKV-FA3", results["DualKV-FA3"], fa3_speedup)
        print("-" * 112)
        _reset()


if __name__ == "__main__":
    main()
