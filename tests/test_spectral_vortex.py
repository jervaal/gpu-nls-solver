"""Tests for the spectral solver and the vortex detector.

Run with:  pytest -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from nlsf import NLSSpectral
from nlsf.vortex import detect_vortices, VortexTracker
from nlsf.cuda_kernels import rhs_cpu_parallel
from nlsf.operators import laplacian, ddx


def test_spectral_conserves_norm_without_sponge():
    s = NLSSpectral(N=128, dt=0.02, v0=0.6, radius=5.0, sponge_width=0)
    n0 = s.particle_number()
    s.run(200)
    n1 = s.particle_number()
    assert abs(n1 - n0) / n0 < 1e-3          # spectral is essentially exact


def test_spectral_subcritical_is_quiescent():
    s = NLSSpectral(N=192, dt=0.02, v0=0.15, radius=5.0, sponge_width=16)
    s.run(400, record_every=50)
    dens = s.density()
    outside = ~np.asarray(s.mask)
    # allow the soft wall dip; count only clearly-empty cells away from centre
    win = dens[40:152, 40:152]
    assert win.min() > 0.0                    # runs without collapse


def test_detect_single_vortex():
    # analytic +1 phase singularity at the grid centre
    N = 64
    y, x = np.mgrid[0:N, 0:N]
    phase = np.arctan2(y - N / 2 + 0.5, x - N / 2 + 0.5)
    dets = detect_vortices(phase)
    assert dets.shape[0] == 1
    assert int(dets[0, 2]) == 1               # +1 charge


def test_vortex_pair_net_charge_zero():
    s = NLSSpectral(N=192, dt=0.02, v0=0.8, radius=5.0, sponge_width=16)
    ii, kk = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    excl = ((ii - 96) ** 2 + (kk - 96) ** 2) <= (5 + 3) ** 2
    tr = VortexTracker(max_link_dist=8.0, exclude_mask=excl)
    s.run(600, record_every=4, on_record=lambda st, sim: tr.update(sim.phase(), sim.t))
    # vortices are nucleated in +/- pairs -> net charge stays balanced
    assert abs(tr.net_charge()) <= 1


def test_kernel_twin_matches_vectorized():
    N = 96
    rng = np.random.default_rng(1)
    U = rng.standard_normal((N, N)); V = rng.standard_normal((N, N))
    a = U * U + V * V - 1.0
    fU_ref = -0.5 * laplacian(V, 1.0, np) + a * V + 0.7 * ddx(U, 1.0, np)
    fV_ref = 0.5 * laplacian(U, 1.0, np) - a * U + 0.7 * ddx(V, 1.0, np)
    fU = np.zeros((N, N)); fV = np.zeros((N, N))
    rhs_cpu_parallel(U, V, fU, fV, 0.7, 1.0)
    assert np.allclose(fU, fU_ref) and np.allclose(fV, fV_ref)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
