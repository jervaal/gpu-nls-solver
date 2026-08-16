# Numerical methods & performance notes

## Time integration: Crank–Nicolson

The field is advanced with the **Crank–Nicolson** (implicit midpoint) scheme,
which conserves particle number and energy far better than an explicit Euler
step. The implicit equation is solved by a simple **fixed-point iteration**
(the report's eqs. 13–14):

```
X*     = ψᵗ + (Δt/2) f(ψᵗ)          # explicit half-step, held fixed
X_{n+1} = X* + (Δt/2) f(X_n)         # iterate n = 0 … 5
ψᵗ⁺¹    = X_∞                        # 6 iterations in practice
```

where `f(ψ) = ∂_t ψ` is the right-hand side above.

> **Fix vs. the original.** The original `NLSE1attempt.py` set `Unew = U` without
> copying, so the "old" array was mutated during the sweep and `X*` was not
> actually held fixed (effectively a Gauss–Seidel-in-place update). This package
> implements the scheme as documented. The physics is unchanged qualitatively;
> quantitative results are the *intended* ones and can differ slightly from the
> original figures.

## Space discretization

Second-order central finite differences on a uniform grid:

- Laplacian: standard 5-point stencil.
- First derivatives `∂_x`, `∂_y`: central differences.
- Neumann BCs are imposed by **edge replication** (`numpy.pad(..., mode="edge")`),
  which reproduces exactly the per-cell boundary branches of the original
  `physicalop.py` but as a single vectorized expression.

## Why the rewrite is faster

The original code looped over the `128 × 128` grid in **pure Python**, calling
small `@njit` scalar functions once per cell, per fixed-point iteration, per
frame. Numba accelerated each scalar call, but the dispatch overhead was paid
`16384 × 6` times per step, and the outer loop stayed interpreted.

Measured on one CPU core, `128²`:

| Implementation                                   | ms / step | 17-velocity sweep |
|--------------------------------------------------|-----------|-------------------|
| Original: Python loop + per-cell `njit` dispatch | ~320      | ~45 min           |
| Fused `njit` loops (CPU)                          | ~1.8      | ~15 s             |
| **Vectorized array ops (this package, CPU)**     | ~4.3      | ~30 s             |

So the single biggest win — roughly **75–180×** — comes from removing the
per-cell Python dispatch, independent of any GPU.

## Where the GPU pays off

Vectorized NumPy allocates temporary arrays each step, so on the small `128²`
grid it is not automatically faster than fused Numba loops. The value of the
vectorized form is that **the identical code runs on the GPU** by swapping
NumPy for CuPy (`device="gpu"`), and it **scales to large grids**, where the GPU
dominates:

| Grid    | Vectorized CPU (1 core) |
|---------|--------------------------|
| 128²    | ~4 ms/step               |
| 256²    | ~16 ms/step              |
| 512²    | ~67 ms/step              |

On the GPU, prefer `float32` (the default for `device="gpu"`): the RTX 2060 is a
Turing card whose FP64 throughput is ~1/32 of FP32. Large-grid, turbulent, or
long-time runs — exactly the "future work" in the report (stochastic initial
conditions, vortex tangles) — are where the card earns its keep.

## Spectral split-step solver (implemented)

`nlsf.spectral.NLSSpectral` integrates the same equation with a **Strang
split-step Fourier** method: the linear part (Laplacian, boost, chemical
potential) is advanced *exactly* in Fourier space, and the density-dependent
phase rotation exactly in real space. Properties:

- spectrally accurate in space, 2nd-order in time, two FFTs per step;
- **exact norm conservation** (measured drift ~0% vs. ~0.5% for finite
  differences);
- FFT-based, so `device="gpu"` maps straight onto cuFFT via `cupy.fft`.

The FFT implies periodic boundaries, so the obstacle is a smooth repulsive
potential (a soft wall, avoiding Gibbs ringing) and an optional absorbing
**sponge** at the domain edge relaxes the field to the uniform background
`Ψ = 1`, preventing sound from wrapping around the box.

## Vortex tracking (implemented)

`nlsf.vortex` locates vortices from the **phase circulation** around each grid
plaquette (a winding of ±2π marks a ±1 vortex) and links them across frames with
a charge-aware nearest-neighbour tracker, yielding per-vortex trajectories,
lifetimes, and a running net charge (which stays ~0 because vortices nucleate in
pairs).

## Remaining roadmap ideas

- **ML surrogate** in the spirit of Kochkov et al. (2021) to accelerate or
  coarse-grain the dynamics (a good use for a PyTorch/JAX backend).
- A **shared-memory** CUDA Laplacian and a fully fused GPU time step
  (see `docs/gpu_guide.md`).
- Equilibrium positions and interaction dynamics of vortex pairs.
