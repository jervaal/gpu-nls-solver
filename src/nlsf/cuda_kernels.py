r"""Hand-written CUDA kernel for the NLS right-hand side — the *learning* path.

This module is where you meet the GPU programming model directly: threads,
blocks, and a 2D launch grid. It computes the same right-hand side as
``nlsf.solver.NLS2D._rhs`` (the finite-difference form), but as an explicit
CUDA kernel written with ``numba.cuda`` instead of array expressions.

Two twins are provided so the logic can be validated on any machine:

- :func:`rhs_cuda` — runs on an NVIDIA GPU (needs ``numba`` + a CUDA toolkit).
- :func:`rhs_cpu_parallel` — identical arithmetic, multi-threaded on the CPU with
  ``numba.njit(parallel=True)``. Used in the test suite to confirm the kernel
  math matches the vectorized operators, without needing a GPU.

How the CUDA launch works
-------------------------
Each GPU thread computes exactly one grid cell ``(i, k)``. Threads are grouped
into 2D blocks (e.g. 16x16 = 256 threads); enough blocks are launched to cover
the whole ``N x N`` grid. Inside the kernel, ``cuda.grid(2)`` returns this
thread's ``(i, k)``. Neumann boundaries are handled by clamping neighbour
indices to the edge — the same rule as the vectorized ``mode="edge"`` padding.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import cuda, njit
    _HAS_NUMBA = True
except Exception:                                     # numba not installed
    _HAS_NUMBA = False


# --------------------------------------------------------------------- CUDA
if _HAS_NUMBA:

    @cuda.jit
    def _rhs_cuda_kernel(U, V, fU, fV, v0, dx):
        i, k = cuda.grid(2)
        N = U.shape[0]
        if i >= N or k >= N:
            return
        # Neumann neighbours: clamp indices to the domain edge
        im = i - 1 if i > 0 else i
        ip = i + 1 if i < N - 1 else i
        km = k - 1 if k > 0 else k
        kp = k + 1 if k < N - 1 else k

        lapU = (U[ip, k] + U[im, k] + U[i, kp] + U[i, km] - 4.0 * U[i, k]) / (dx * dx)
        lapV = (V[ip, k] + V[im, k] + V[i, kp] + V[i, km] - 4.0 * V[i, k]) / (dx * dx)
        dxU = (U[i, kp] - U[i, km]) / (2.0 * dx)
        dxV = (V[i, kp] - V[i, km]) / (2.0 * dx)

        absm1 = U[i, k] * U[i, k] + V[i, k] * V[i, k] - 1.0
        fU[i, k] = -0.5 * lapV + absm1 * V[i, k] + v0 * dxU
        fV[i, k] = 0.5 * lapU - absm1 * U[i, k] + v0 * dxV

    def rhs_cuda(U, V, fU, fV, v0, dx, threads_per_block=(16, 16)):
        """Launch the CUDA kernel. ``U, V, fU, fV`` are device arrays."""
        N = U.shape[0]
        tpb = threads_per_block
        bpg = ((N + tpb[0] - 1) // tpb[0], (N + tpb[1] - 1) // tpb[1])
        _rhs_cuda_kernel[bpg, tpb](U, V, fU, fV, v0, dx)

    @njit(cache=True)
    def rhs_cpu_parallel(U, V, fU, fV, v0, dx):
        """CPU twin of the kernel (same arithmetic), for validation/benchmarks.

        Serial ``njit`` (numba's ``parallel=True`` parfor mishandles the branch
        indices here). Fast enough as a single-core baseline; the GPU kernel is
        the parallel one.
        """
        N = U.shape[0]
        inv_dx2 = 1.0 / (dx * dx)
        inv_2dx = 1.0 / (2.0 * dx)
        for i in range(N):
            im = i - 1 if i > 0 else i
            ip = i + 1 if i < N - 1 else i
            for k in range(N):
                km = k - 1 if k > 0 else k
                kp = k + 1 if k < N - 1 else k
                lapU = (U[ip, k] + U[im, k] + U[i, kp] + U[i, km] - 4.0 * U[i, k]) * inv_dx2
                lapV = (V[ip, k] + V[im, k] + V[i, kp] + V[i, km] - 4.0 * V[i, k]) * inv_dx2
                dxU = (U[i, kp] - U[i, km]) * inv_2dx
                dxV = (V[i, kp] - V[i, km]) * inv_2dx
                absm1 = U[i, k] * U[i, k] + V[i, k] * V[i, k] - 1.0
                fU[i, k] = -0.5 * lapV + absm1 * V[i, k] + v0 * dxU
                fV[i, k] = 0.5 * lapU - absm1 * U[i, k] + v0 * dxV

else:  # pragma: no cover - only when numba is absent
    def rhs_cuda(*a, **k):
        raise ImportError("numba is required for the CUDA kernel")

    def rhs_cpu_parallel(*a, **k):
        raise ImportError("numba is required for the CPU-parallel twin")


def available():
    """Return True if a CUDA GPU is usable via numba."""
    if not _HAS_NUMBA:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False
