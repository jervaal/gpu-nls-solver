#!/usr/bin/env python3
"""Benchmark the NLS right-hand side across backends and grid sizes.

Run this **on your machine** (with the RTX 2060) to see the real numbers:

    python scripts/benchmark.py --sizes 128 256 512 1024

It times, per step, the finite-difference RHS on whatever backends are
available:

- ``numpy``          : vectorized array ops on the CPU
- ``numba-cpu``      : the hand-written stencil (serial njit)
- ``cupy``           : the same vectorized ops on the GPU (if CuPy is installed)
- ``numba-cuda``     : the hand-written CUDA kernel on the GPU (if a GPU is present)

Only the compute is timed; GPU timings synchronize the device and exclude the
one-time host->device transfer.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from nlsf.operators import laplacian, ddx


def _vectorized_rhs(U, V, v0, dx, xp):
    absm1 = U * U + V * V - 1.0
    fU = -0.5 * laplacian(V, dx, xp) + absm1 * V + v0 * ddx(U, dx, xp)
    fV = 0.5 * laplacian(U, dx, xp) - absm1 * U + v0 * ddx(V, dx, xp)
    return fU, fV


def _time(fn, iters):
    fn()  # warmup / JIT
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return 1000.0 * (time.perf_counter() - t0) / iters  # ms/call


def bench_numpy(N, iters, v0=0.75, dx=1.0):
    U = np.ones((N, N)); V = np.zeros((N, N))
    return _time(lambda: _vectorized_rhs(U, V, v0, dx, np), iters)


def bench_numba_cpu(N, iters, v0=0.75, dx=1.0):
    from nlsf.cuda_kernels import rhs_cpu_parallel
    U = np.ones((N, N)); V = np.zeros((N, N))
    fU = np.zeros((N, N)); fV = np.zeros((N, N))
    return _time(lambda: rhs_cpu_parallel(U, V, fU, fV, v0, dx), iters)


def bench_cupy(N, iters, v0=0.75, dx=1.0):
    import cupy as cp
    U = cp.ones((N, N), dtype=cp.float32); V = cp.zeros((N, N), dtype=cp.float32)

    def run():
        _vectorized_rhs(U, V, v0, dx, cp)
        cp.cuda.Stream.null.synchronize()
    return _time(run, iters)


def bench_numba_cuda(N, iters, v0=0.75, dx=1.0):
    from numba import cuda
    from nlsf.cuda_kernels import rhs_cuda
    U = cuda.to_device(np.ones((N, N), dtype=np.float32))
    V = cuda.to_device(np.zeros((N, N), dtype=np.float32))
    fU = cuda.device_array((N, N), dtype=np.float32)
    fV = cuda.device_array((N, N), dtype=np.float32)

    def run():
        rhs_cuda(U, V, fU, fV, v0, dx)
        cuda.synchronize()
    return _time(run, iters)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--iters", type=int, default=50)
    args = p.parse_args()

    backends = [("numpy", bench_numpy), ("numba-cpu", bench_numba_cpu)]
    try:
        import cupy  # noqa: F401
        backends.append(("cupy", bench_cupy))
    except Exception:
        print("[info] CuPy not available - skipping GPU array backend")
    try:
        from nlsf.cuda_kernels import available
        if available():
            backends.append(("numba-cuda", bench_numba_cuda))
        else:
            print("[info] no CUDA GPU detected - skipping numba-cuda")
    except Exception:
        pass

    names = [n for n, _ in backends]
    print("\nms per RHS call (lower is better)\n")
    print("  grid  | " + " | ".join(f"{n:>11}" for n in names))
    print("  " + "-" * (8 + 14 * len(names)))
    for N in args.sizes:
        row = []
        for _, fn in backends:
            try:
                row.append(f"{fn(N, args.iters):>11.3f}")
            except Exception as e:
                row.append(f"{'err':>11}")
                print(f"[warn] {N}: {e}")
        print(f"  {N:>5} | " + " | ".join(row))
    print()


if __name__ == "__main__":
    main()
