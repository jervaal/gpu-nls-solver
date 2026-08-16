# Learning GPU computing with this project

You said you want to *learn* GPU programming, not just flip a switch. This guide
maps the landscape and gives a concrete, staged plan that uses the code already
in this repository, on your RTX 2060.

## The one idea behind GPUs

A CPU has a handful of fast cores optimized for latency. A GPU has thousands of
small cores optimized for throughput: it runs the *same operation on many data
elements at once* (SIMT — single instruction, multiple threads). Our simulation
is a perfect fit, because every grid cell does the identical arithmetic. The
whole game is: **express the work as "one operation per cell" and let the GPU
spread those cells across its cores.**

Two ways to do that in Python:

1. **Array style** — write NumPy-like array expressions and let a library issue
   the GPU kernels for you (CuPy). Easiest; you already know the syntax.
2. **Kernel style** — write the per-cell function yourself and say how threads
   map to cells (Numba CUDA). This is where you actually learn the GPU model:
   threads, blocks, grids, and memory.

This repo has both, computing the exact same right-hand side, so you can compare
them line by line.

## The three realistic paths

| Path | What you write | Learn the GPU model? | Best for |
|------|----------------|----------------------|----------|
| **CuPy** | `xp = cupy`; NumPy-style code | A little (it hides kernels) | production, FFT / spectral solver |
| **Numba CUDA** | `@cuda.jit` kernels in Python | **Yes** — threads/blocks directly | learning, custom stencils |
| **PyTorch / JAX** | tensor ops + autodiff | Some | later, if you add an ML surrogate |

**Recommendation for you:** use **CuPy** as the everyday backend (it's already
wired via `device="gpu"`, and it gives you cuFFT for free — which is exactly
what the spectral solver needs), and use **Numba CUDA** as your learning vehicle
by studying and extending `src/nlsf/cuda_kernels.py`. Keep PyTorch in your back
pocket for the ML idea from the report's "future work".

## Setup on the RTX 2060

The 2060 is a Turing card (compute capability 7.5). Check your CUDA toolkit
(`nvidia-smi` shows the driver's max CUDA version), then install the matching
CuPy wheel:

```bash
pip install cupy-cuda12x     # if your CUDA is 12.x
# pip install cupy-cuda11x   # if your CUDA is 11.x
```

Numba's CUDA support comes with `numba` itself (plus the CUDA toolkit /
`cuda-python`). Verify both:

```python
import cupy;  print(cupy.cuda.runtime.getDeviceProperties(0)["name"])
from nlsf.cuda_kernels import available; print("numba CUDA:", available())
```

### One thing that matters a lot on this card

The 2060's **double-precision (FP64) throughput is about 1/32 of its
single-precision (FP32)**. Always run the GPU in `float32` (the default when
`device="gpu"`), and only fall back to `float64` for a precision check.

## A staged plan (each step is runnable)

1. **Measure your baseline.** Run the benchmark on your machine:
   ```bash
   python scripts/benchmark.py --sizes 128 256 512 1024
   ```
   You'll get a table of `numpy` / `numba-cpu` / `cupy` / `numba-cuda`. Notice
   where the GPU starts to win (usually 256²–512² and above).

2. **Run the real solver on the GPU.** Same code, one flag:
   ```bash
   python scripts/run.py --device gpu --N 512 --v0 0.75 --steps 2000
   ```

3. **Read the kernel.** Open `src/nlsf/cuda_kernels.py`. The CUDA version and
   the CPU twin are identical arithmetic; the only new things are
   `i, k = cuda.grid(2)` (which cell am I?) and the block/grid launch config.
   The repo test `test_kernel_twin_matches_vectorized` proves they agree.

4. **Write your own kernel.** Good first exercises, in increasing difficulty:
   - a kernel that applies the obstacle mask (`Psi = 0` inside the disk);
   - a kernel that computes `|Psi|^2` and the local energy density;
   - a **shared-memory** version of the Laplacian stencil (load a tile of the
     grid into fast on-chip memory once, reuse it for the 5-point stencil).
     This is the classic optimization and teaches you the memory hierarchy.

5. **Fuse the whole step.** Combine the RHS + the Crank–Nicolson update into one
   kernel launch to cut memory traffic — then re-run the benchmark and see the
   difference you made.

## Where each solver wants to live

- **Finite-difference (`NLS2D`)** is stencil-based → great for a custom
  **Numba CUDA** kernel; the learning playground.
- **Spectral (`NLSSpectral`)** is FFT-based → **CuPy** is ideal, because
  `cupy.fft` calls cuFFT. Switching it to GPU is literally `device="gpu"`.

Start with CuPy to get wins immediately, then earn the deeper understanding by
hand-writing kernels for the finite-difference path.
