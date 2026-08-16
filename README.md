![tests](https://github.com/jervaal/gpu-nls-solver/actions/workflows/tests.yml/badge.svg)

# Turbulent drag in a superfluid — a GPU-ready NLS solver

Simulation of a **superfluid flowing past an obstacle**, governed by the 2D
defocusing non-linear Schrödinger / Gross–Pitaevskii equation. Above a critical
flow speed the obstacle sheds **quantized vortices**, and the time-averaged drag
grows linearly with the flow speed.

This repository is a clean, tested, **backend-agnostic** rewrite of a summer
research project: the same code runs on CPU (NumPy) or GPU (CuPy) by flipping a
single flag, with a second **spectral** solver and automatic **vortex tracking**.

![Vortices shed above the critical velocity](docs/assets/vortices.png)

*Density `|Ψ|²` and phase `arg(Ψ)` at `v₀ = 0.75` — a vortex pair behind the
obstacle with the characteristic ±π phase branch; at `v₀ = 0.20` the flow stays
quiescent.*

## Features

- **Three solvers, all CPU/GPU:**
  - `NLS2D` — vectorized finite-difference Crank–Nicolson.
  - `NLSSpectral` — spectral split-step Fourier (spectrally accurate, exact norm
    conservation), FFT-based and ideal for the GPU.
  - `GPE` — the engine for the geometry study: **batched** (a whole parameter
    sweep is one stream of FFTs), **arbitrary and time-dependent obstacle or
    trap geometry**, **imaginary time** for exact ground states, and an energy
    budget split into sound / vortices / quantum pressure.
- **Arbitrary shapes via signed distance functions** (`nlsf.geometry`) — disks,
  ellipses ("cigars" along or across the flow), squares, diamonds, rhombi,
  wedges, obstacle arrays, and *containers* (the same shapes turned inside out).
  Every shape gets a wall of the same physical thickness, which is what makes
  shape comparisons meaningful.
- **Geometry quenches** — morph, squeeze or rotate the geometry at a controlled
  rate, from sudden to adiabatic, with the rate itself batched.
- **Single-flag backend** — `device="cpu"` / `"gpu"` / `"auto"` (NumPy ↔ CuPy).
- **Vortex detection & tracking** — locate phase singularities and follow their
  trajectories, charge, and lifetime over time.
- **A hand-written CUDA kernel** (`numba.cuda`) for learning the GPU model, with
  a validated CPU twin and a benchmark harness.
- Homogeneous **and stochastic (turbulent)** initial conditions.
- Unit tests, and docs for the physics, the numerics, and GPU learning.

## Install

```bash
git clone https://github.com/<you>/nls-superfluid.git
cd nls-superfluid
pip install -e .

# Optional GPU backend (pick the wheel for YOUR CUDA toolkit):
pip install cupy-cuda12x    # CUDA 12.x (e.g. an RTX 2060 on a recent driver)
# pip install cupy-cuda11x  # CUDA 11.x
```

## Quick start

```python
from nlsf import NLS2D, NLSSpectral, analysis

# finite-difference solver (device="gpu" on the RTX 2060)
sim = NLS2D(N=128, v0=0.75, device="cpu")
t, f = sim.run(400, record_every=5)
sim.density(); sim.phase()

# spectral solver on a bigger box with an absorbing edge
spec = NLSSpectral(N=256, v0=0.75, sponge_width=24, device="cpu")
spec.run(1500, record_every=25)
```

Command line:

```bash
python scripts/run.py --v0 0.75 --steps 400 --frames-dir out/frames
python scripts/sweep.py --steps 800 --plot out/drag_law.png
python scripts/benchmark.py --sizes 128 256 512 1024     # on your GPU box
python scripts/run.py --device gpu --N 512 --ic stochastic --alpha 0.05 --v0 0.6 --steps 2000
```

## Results reproduced

The new engine reproduces the report's physics: vortex shedding above `v_c`,
quiescence below it, and the **linear drag law** (fitted slope ≈ 0.17, report
0.18).

![Linear drag law](docs/assets/drag_law.png)

The spectral solver gives a very clean field with **exact** norm conservation,
and the tracker follows each vortex (red `+1`, blue `−1`) — nucleated in pairs,
so the net topological charge stays zero.

![Spectral field](docs/assets/spectral.png)
![Tracked vortex trajectories](docs/assets/vortex_tracks.png)

## Does the shape of the obstacle matter?

Ten bodies of **equal displaced area**, twenty-seven flow speeds, all started
from their own exact ground state with the flow accelerated smoothly from rest —
270 independent 2D GPE runs, executed as one batched stream of FFTs.

![Obstacle catalogue](docs/assets/shape_gallery.png)
![Drag law per shape](docs/assets/shape_drag.png)

Two results, both visible in that figure:

- **The critical velocity varies by a factor of two with shape alone** — from
  `v_c ≈ 0.17` for a cigar broadside to the flow up to `≈ 0.35` for the same
  cigar streamlined along it, with the disk at `0.31` (the report measured
  `0.34`). Ideal potential flow predicts `v_c (1+b/a) = const`; the measured
  product runs from `0.44` to `0.68`, so the local Landau picture captures the
  trend but is ~55% off across the range. Sharp corners lower `v_c` by a further
  6–13% at fixed aspect ratio.
- **Above threshold the drag is set almost entirely by the projected width.**
  Divide by the frontal width and ten very different shapes collapse onto one
  curve; the shape re-enters only through `v_c`.

![Critical velocity scaling](docs/assets/shape_vc.png)
![Wakes](docs/assets/shape_wakes.png)

See [`docs/geometry.md`](docs/geometry.md).

## What if the geometry changes while the fluid is at rest?

Prepare the exact ground state of a container, then deform it — squeeze a cigar
into its perpendicular twin, rotate it 90°, or turn a disk into a square — at a
controlled rate, at **constant area**, with the rate batched from sudden to
adiabatic.

![Adiabaticity](docs/assets/quench_adiabaticity.png)

- What costs energy is not how different the shapes look but **how far the wall
  has to travel**: disk → square is 130× cheaper than cigar → cigar and nucleates
  no vortices at all.
- The vortex threshold is the **Landau criterion with the roles swapped** — the
  wall now moves and the fluid is still. `Δ/τ ≈ v_c` predicts `τ ≈ 45`; the
  vortex count collapses between `τ = 20` and `τ = 40`.
- Slow does not mean gentle: the sound fraction stays ~40% at every rate, while
  the vortical fraction falls from ~30% to ~8%.
- Adiabaticity is **not** monotone — `τ = 10` injects *more* energy than a sudden
  quench, because the ramp resonates with a collective mode.

And yes, this really is the superfluid analogue of optical squeezing — but of
the *quasiparticle* field, not of the condensate, and the obvious test for it
does not work (a superfluid at rest is already squeezed). The measurement that
does work, and why, is in [`docs/quench.md`](docs/quench.md).

## Performance

The original code looped over the grid in pure Python, calling small `njit`
functions once per cell — paying dispatch overhead `16384 × 6` times per step.
Removing that is the single biggest win (`~75–180×` on CPU alone). The vectorized
form additionally runs unchanged on the GPU and scales to large grids, where the
GPU dominates.

| Implementation (128², 1 CPU core)                | ms / step | 17-velocity sweep |
|--------------------------------------------------|-----------|-------------------|
| Original: Python loop + per-cell `njit` dispatch | ~320      | ~45 min           |
| Fused `njit` loops (CPU)                          | ~1.8      | ~15 s             |
| Vectorized (this package, CPU)                   | ~4.3      | ~30 s             |

For the parameter studies the decisive win is the **batch axis**, not the GPU on
its own: a single 256² FFT leaves an RTX 2060 almost idle, and only a stack of
them fills it. Measured throughput, in independent-run-steps per second:

| grid | batch | CPU (8 cores) | GPU (RTX 2060) | speed-up |
|------|-------|---------------|----------------|----------|
| 256² | 1     | 213           | 1 528          | 7×       |
| 256² | 32    | 114           | 9 147          | 80×      |
| 256² | 96    | ~110          | 9 184          | ~84×     |
| 512² | 32    | 25            | 2 263          | 89×      |

The full ten-shape × twenty-seven-speed sweep — 6.75 million slice-steps — takes
about 13 minutes on the GPU, against roughly a day slice-by-slice on the CPU.

See [`docs/geometry.md`](docs/geometry.md) for the shape study,
[`docs/quench.md`](docs/quench.md) for the geometry quenches and the squeezing
question, [`docs/gpu_guide.md`](docs/gpu_guide.md) for a staged plan to learn GPU
programming on this project, [`docs/numerics.md`](docs/numerics.md) for the
methods, and [`docs/physics.md`](docs/physics.md) for the derivation.

## Project layout

```
nls-superfluid/
├── src/nlsf/
│   ├── backend.py       # numpy / cupy switch
│   ├── fft.py           # multi-threaded CPU FFT / plan-cached GPU FFT
│   ├── operators.py     # vectorized finite-difference stencils (Neumann BC)
│   ├── geometry.py      # signed-distance shapes, containers, morphs
│   ├── solver.py        # NLS2D: Crank-Nicolson step, drag force, diagnostics
│   ├── spectral.py      # NLSSpectral: split-step Fourier (CPU/GPU)
│   ├── gpe.py           # GPE: batched, arbitrary + time-dependent geometry
│   ├── vortex.py        # detect + track quantized vortices
│   ├── initial.py       # homogeneous + stochastic initial conditions
│   ├── analysis.py      # drag averaging + linear-law fit
│   └── cuda_kernels.py  # hand-written numba.cuda kernel + CPU twin
├── scripts/             # run.py, sweep.py, benchmark.py,
│                        # shape_sweep.py, trap_quench.py, squeezing.py,
│                        # plot_shapes.py, plot_quench.py
├── docs/                # physics.md, numerics.md, geometry.md, quench.md,
│                        # gpu_guide.md
├── tests/               # pytest suite (26 tests)
└── examples/
```

## Playing with it

Every obstacle in the catalogue (22 of them: disks, cigars, squares, diamonds,
stars, crosses, aerofoils, rings, slits, obstacle pairs) works in a **channel of
any aspect ratio**, and a run is one command.

![catalogue](docs/assets/shape_gallery_all.png)

```bash
python scripts/channel.py --list                      # what is available
python scripts/channel.py --shapes disk star5 airfoil --v0 0.6 --aspect 4
python scripts/animate.py --shape star5 --v0 0.6 --aspect 3 --vortices \
       --out out/anim/star5.mp4
```

![channel](docs/assets/channel_shapes.png)

Eight shapes of equal area in a 4:1 channel at `v0 = 0.6`. The aerofoil is
**below its critical velocity at a speed where the disk sheds 77 vortices**:
zero drag, no wake, nothing. Put it at 12° of attack and it sheds 50 and
deflects the wake — that deflection is lift, and in a superfluid it can only be
carried by quantized circulation. The slit is the opposite extreme: forcing the
whole flow through one gap gives `F = 12.4` and continuous phase slips.

Defining your own shape takes two lines — `geometry.Polygon` takes any outline,
convex or not, and everything else (wall, normals, drag, morphing) follows:

```python
from nlsf import geometry as geo
mine = geo.Polygon([(0, 0), (3, 1), (2, 2), (0.5, 3)]).with_area(80.0)
```

## What else this opens up

Things the machinery now supports that have not been run yet, roughly in order
of effort:

- **Obstacle arrays** (`geometry.Union`) — flow through a lattice of pinning
  sites; a superfluid analogue of vortex pinning in type-II superconductors.
- **Lift, and whether it is quantized.** An asymmetric body (an aerofoil, or any
  wedge at an angle of attack) can only generate lift by carrying circulation,
  and circulation in a superfluid comes in quanta of `2π`. So the lift should
  come in steps, not continuously — a sharp, checkable prediction.
- **Oscillating obstacles**: replace the flow ramp with `v0(t) = A sin(ωt)` and
  measure the AC drag versus amplitude, the classic superfluid-turbulence
  experiment.
- **Rotation** — spin a non-circular container and watch the Abrikosov lattice
  form; the anisotropy sets the nucleation sequence.
- **Kibble–Zurek**: ramp a barrier through the trap at rate `τ` and count the
  defects left behind; the machinery for rate-batched quenches is already here.
- **Number–phase squeezing** in a double well, the other meaning of "squeezed".

## Tests

```bash
pytest -q
```

## License

MIT — see [`LICENSE`](LICENSE).

## Acknowledgements

Summer research project at the Physics Institute, Pontificia Universidad
Católica de Chile, under the guidance of Prof. Sergio Rica.

## Benchmarks

Per-call cost of the finite-difference right-hand side, 200 iterations per
point. GPU timings synchronise the device and exclude the one-time
host->device transfer.

| grid  | numpy     | numba-cpu | cupy      | GPU speed-up |
|-------|-----------|-----------|-----------|--------------|
| 512   |   9.18 ms |   1.54 ms |   1.37 ms |  6.7x        |
| 1024  |  54.69 ms |   9.84 ms |   1.69 ms | 32.4x        |
| 2048  | 183.04 ms |  21.84 ms |   5.95 ms | 30.8x        |
| 4096  | 582.55 ms |  96.84 ms |  23.23 ms | 25.1x        |

Measured on an NVIDIA RTX 2060 (6 GB) and a mobile CPU. Raw timings in
[`benchmarks/results.csv`](benchmarks/results.csv). Reproduce with:

```bash
python scripts/benchmark.py --sizes 512 1024 2048 4096 --iters 200
```

CPU numbers on a thermally throttled laptop vary by up to 30% between runs;
the table reports a single 200-iteration pass and should be read as an order
of magnitude, not a precision measurement.

### Three regimes

Below ~256 the GPU **loses**. The vectorised right-hand side dispatches many
small kernels, and at that size the device spends most of its time on launch
overhead rather than arithmetic. The crossover with the CPU stencil sits
between 256 and 512.

Between 512 and 1024 the GPU cost stays essentially flat (1.37 -> 1.69 ms for
4x the cells): still launch-bound, with most of the device idle.

Above 2048 it saturates and becomes compute- and bandwidth-bound: 4x the cells
costs 3.5-3.9x the time, within 10% of ideal scaling. This is the regime the
solver targets — 723M grid points/s against 29M/s for the NumPy baseline.

On the CPU side, the hand-written fused stencil avoids the temporary array
that each NumPy elementwise operation allocates, giving a 4-6x advantage that
holds across the whole range.

### Known limitation: the `numba-cuda` backend

The `numba-cuda` backend does not run on NumPy >= 2.5. Both `numba` and
`numba-cuda` register an overload for `np.row_stack` — an alias removed in
NumPy 2.5 — without guarding the attribute lookup
(`numba/np/arrayobj.py:6644`, `numba_cuda/numba/cuda/np/arrayobj.py:6860`).
The GPU timings above therefore come from the CuPy backend.

The hand-written CUDA kernel itself remains in `src/nlsf/cuda_kernels.py` and
is validated by the test suite: `test_kernel_twin_matches_vectorized` checks
the parallel CPU twin of that kernel against the vectorised reference.

## Installation

```bash
pip install -e .                  # core (NumPy / SciPy)
pip install -e ".[fast]"          # + parallel CPU stencil (Numba)
pip install "cupy-cuda13x[ctk]"   # + GPU backend (CUDA 13.x)
pip install -e ".[dev]"           # + test suite
```

## Tests

```bash
pytest -q          # 31 tests: conservation laws, analytic limits, kernel parity
```
