"""nlsf - vectorized, GPU-ready solver for the 2D non-linear Schrodinger
(Gross-Pitaevskii) equation with a superfluid flowing past an obstacle.

Solvers
-------
- nlsf.solver.NLS2D        : finite-difference Crank-Nicolson (CPU/GPU).
- nlsf.spectral.NLSSpectral: spectral split-step Fourier (CPU/GPU).

Tools
-----
- nlsf.vortex       : detect and track quantized vortices.
- nlsf.analysis     : drag averaging and the linear drag-law fit.
- nlsf.cuda_kernels : a hand-written numba.cuda kernel (the GPU-learning path)
                      plus a CPU twin.

Quick start
-----------
>>> from nlsf import NLS2D
>>> sim = NLS2D(N=128, v0=0.75, device="cpu")   # device="gpu" on the RTX 2060
>>> t, f = sim.run(400, record_every=5)
>>> sim.density()          # |Psi|^2 snapshot as a NumPy array
"""
from .solver import NLS2D
from .spectral import NLSSpectral
from .gpe import (GPE, ShapeRamp, ParamRamp,
                  rotation_ramp, aspect_ramp, corner_ramp)
from . import analysis, initial, operators, backend, vortex, geometry

__all__ = [
    "NLS2D", "NLSSpectral", "GPE", "ShapeRamp", "ParamRamp",
    "rotation_ramp", "aspect_ramp", "corner_ramp",
    "analysis", "initial", "operators", "backend", "vortex", "geometry",
]
__version__ = "0.3.0"
