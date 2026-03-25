#!/usr/bin/env python3
"""
FP8 TensorCore Peak TFLOPS Benchmark
=====================================
Measures peak FP8 (E4M3/E5M2) TensorCore throughput on NVIDIA GPUs (Ada/Hopper+).

Design principles to isolate TensorCore compute from memory bottlenecks:
1. Large square matrices → high arithmetic intensity (2N/3 FLOPs per byte)
2. Dimensions aligned to 128 → optimal TensorCore tile mapping
3. Warm-up passes → data resident in L2 / register file
4. Multiple iterations with CUDA events → accurate kernel-only timing
5. Sweep across matrix sizes to find the compute-bound plateau

Supports two backends:
  - PyTorch (torch._scaled_mm / torch.matmul with float8)
  - Triton (custom tiled GEMM kernel with FP8 dot)

Requirements:
  - NVIDIA GPU with FP8 support (SM89+ Ada Lovelace / SM90+ Hopper)
  - PyTorch >= 2.1 with CUDA
  - (Optional) Triton >= 2.1 for the Triton backend
"""

import argparse
import sys
import time
from dataclasses import dataclass

import torch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@dataclass
class BenchResult:
    M: int
    N: int
    K: int
    elapsed_ms: float
    tflops: float
    dtype_a: str
    dtype_b: str
    backend: str


def compute_tflops(M: int, N: int, K: int, elapsed_ms: float) -> float:
    """Compute effective TFLOPS for a GEMM of shape (M,K)@(K,N)."""
    flops = 2.0 * M * N * K
    return flops / (elapsed_ms * 1e-3) / 1e12


def get_gpu_info() -> dict:
    """Gather basic GPU information."""
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "compute_capability": f"{props.major}.{props.minor}",
        "memory_gb": round(props.total_mem / 1024**3, 1),
    }


def check_fp8_support():
    """Verify the GPU supports FP8 tensor cores."""
    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected.")
        sys.exit(1)
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 9):
        print(f"ERROR: FP8 TensorCores require SM89+ (Ada) or SM90+ (Hopper). "
              f"Detected SM{cc[0]}{cc[1]}.")
        sys.exit(1)
    return cc


# ---------------------------------------------------------------------------
# Backend: PyTorch (torch._scaled_mm)
# ---------------------------------------------------------------------------

def bench_pytorch_fp8(M: int, N: int, K: int, iters: int = 200,
                      warmup: int = 50) -> BenchResult:
    """
    Benchmark FP8 GEMM using PyTorch's _scaled_mm (cuBLASLt under the hood).

    _scaled_mm performs: D = scale_a * (A @ B) * scale_b
    where A is float8_e4m3fn and B is float8_e5m2.
    """
    device = torch.device("cuda:0")

    # Create FP8 tensors – values are small random to avoid overflow in e4m3
    a_fp32 = torch.randn(M, K, device=device) * 0.1
    b_fp32 = torch.randn(K, N, device=device) * 0.1

    a_fp8 = a_fp32.to(torch.float8_e4m3fn)
    # _scaled_mm expects B in col-major (transposed) with e5m2
    b_fp8 = b_fp32.t().contiguous().to(torch.float8_e5m2)

    scale_a = torch.tensor(1.0, device=device, dtype=torch.float32)
    scale_b = torch.tensor(1.0, device=device, dtype=torch.float32)

    # Warm-up: populate instruction cache, JIT, L2
    for _ in range(warmup):
        torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b,
                         out_dtype=torch.float16)

    torch.cuda.synchronize()

    # Timed region – use CUDA events for kernel-level precision
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iters):
        torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b,
                         out_dtype=torch.float16)
    end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event) / iters
    tflops = compute_tflops(M, N, K, elapsed_ms)

    return BenchResult(M, N, K, elapsed_ms, tflops,
                       "e4m3fn", "e5m2", "pytorch_scaled_mm")


# ---------------------------------------------------------------------------
# Backend: Triton (tiled FP8 GEMM)
# ---------------------------------------------------------------------------

def _get_triton_kernel():
    """Lazily import and define the Triton FP8 matmul kernel."""
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64,
                           "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64,
                           "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 64,
                           "GROUP_M": 8}, num_stages=3, num_warps=8),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64,
                           "GROUP_M": 8}, num_stages=4, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128,
                           "GROUP_M": 8}, num_stages=3, num_warps=8),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _fp8_matmul_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        """Tiled FP8 GEMM: C[M,N] = A[M,K] @ B[K,N]  (FP8 inputs, FP16 accum)."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        # Grouped ordering for better L2 locality
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
            # FP8 dot – Triton dispatches to TensorCore MMA instructions
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c = acc.to(tl.float16)
        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=mask)

    return _fp8_matmul_kernel


def bench_triton_fp8(M: int, N: int, K: int, iters: int = 200,
                     warmup: int = 50) -> BenchResult:
    """Benchmark FP8 GEMM using a hand-written Triton kernel."""
    import triton

    kernel = _get_triton_kernel()
    device = torch.device("cuda:0")

    a = (torch.randn(M, K, device=device) * 0.1).to(torch.float8_e4m3fn)
    b = (torch.randn(K, N, device=device) * 0.1).to(torch.float8_e5m2)
    c = torch.empty(M, N, device=device, dtype=torch.float16)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )

    # Warm-up (also triggers autotuning)
    for _ in range(warmup):
        kernel[grid](a, b, c, M, N, K,
                     a.stride(0), a.stride(1),
                     b.stride(0), b.stride(1),
                     c.stride(0), c.stride(1))
    torch.cuda.synchronize()

    # Timed
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(iters):
        kernel[grid](a, b, c, M, N, K,
                     a.stride(0), a.stride(1),
                     b.stride(0), b.stride(1),
                     c.stride(0), c.stride(1))
    end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event) / iters
    tflops = compute_tflops(M, N, K, elapsed_ms)

    return BenchResult(M, N, K, elapsed_ms, tflops,
                       "e4m3fn", "e5m2", "triton")


# ---------------------------------------------------------------------------
# Main benchmark driver
# ---------------------------------------------------------------------------

def run_benchmark(backend: str, sizes: list[int], iters: int):
    """Run the benchmark across all requested matrix sizes."""
    gpu = get_gpu_info()
    cc = check_fp8_support()

    print("=" * 72)
    print("FP8 TensorCore Peak TFLOPS Benchmark")
    print("=" * 72)
    print(f"GPU            : {gpu['name']}")
    print(f"Compute Cap    : SM{cc[0]}{cc[1]}")
    print(f"SMs            : {gpu['sm_count']}")
    print(f"Memory         : {gpu['memory_gb']} GB")
    print(f"Backend        : {backend}")
    print(f"Iterations     : {iters}")
    print(f"Matrix sizes   : {sizes}")
    print("=" * 72)

    # Theoretical peak reference (user can compare)
    print("\nTheoretical FP8 TensorCore peaks (for reference):")
    print("  H100 SXM  : 3,958 TFLOPS (FP8)")
    print("  H100 PCIe : 1,979 TFLOPS (FP8)")
    print("  L40S      :   733 TFLOPS (FP8)")
    print("  RTX 4090  :   660 TFLOPS (FP8)")
    print()

    header = f"{'M':>6} {'N':>6} {'K':>6} │ {'Time(ms)':>10} {'TFLOPS':>10} {'Arith.Int.':>10}"
    print(header)
    print("─" * len(header))

    results: list[BenchResult] = []

    for size in sizes:
        M = N = K = size
        try:
            if backend == "pytorch":
                r = bench_pytorch_fp8(M, N, K, iters=iters)
            elif backend == "triton":
                r = bench_triton_fp8(M, N, K, iters=iters)
            else:
                raise ValueError(f"Unknown backend: {backend}")
        except Exception as e:
            print(f"{M:>6} {N:>6} {K:>6} │ {'ERROR':>10} {str(e)[:30]}")
            continue

        results.append(r)

        # Arithmetic intensity: FLOPs / Bytes_accessed
        bytes_accessed = (M * K + K * N) * 1 + M * N * 2  # FP8=1B, FP16=2B
        arith_intensity = (2.0 * M * N * K) / bytes_accessed

        print(f"{M:>6} {N:>6} {K:>6} │ {r.elapsed_ms:>10.4f} {r.tflops:>10.1f} "
              f"{arith_intensity:>10.1f}")

    if results:
        best = max(results, key=lambda r: r.tflops)
        print("─" * len(header))
        print(f"\n★ Peak measured: {best.tflops:.1f} TFLOPS  "
              f"(M=N=K={best.M}, {best.elapsed_ms:.4f} ms/iter)")

        # Estimate efficiency vs theoretical (if user knows their GPU)
        print(f"\nTo compute efficiency: peak_measured / theoretical_peak * 100%")
        print(f"  e.g. on H100 SXM: {best.tflops:.1f} / 3958 = "
              f"{best.tflops / 3958 * 100:.1f}%")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="FP8 TensorCore peak TFLOPS benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with PyTorch backend
  python fp8_tensorcore_benchmark.py --backend pytorch

  # Full sweep with Triton backend
  python fp8_tensorcore_benchmark.py --backend triton --sizes 1024 2048 4096 8192 12288 16384

  # High-iteration precision run
  python fp8_tensorcore_benchmark.py --backend pytorch --sizes 8192 16384 --iters 500
""")
    parser.add_argument("--backend", choices=["pytorch", "triton"], default="pytorch",
                        help="Compute backend (default: pytorch)")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[1024, 2048, 4096, 8192, 12288, 16384],
                        help="Square matrix sizes M=N=K to benchmark")
    parser.add_argument("--iters", type=int, default=200,
                        help="Timing iterations per size (default: 200)")
    args = parser.parse_args()

    # Ensure all sizes are multiples of 128 for optimal TensorCore tiling
    for s in args.sizes:
        if s % 128 != 0:
            print(f"WARNING: size {s} is not a multiple of 128, "
                  f"TensorCore utilization may be sub-optimal.")

    run_benchmark(args.backend, args.sizes, args.iters)


if __name__ == "__main__":
    main()
