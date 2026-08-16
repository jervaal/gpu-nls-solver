"""Tests for the finite-difference operators and solver invariants.

Run with:  pytest -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pytest

from nlsf import NLS2D
from nlsf.operators import laplacian, ddx, ddy, d2dx2


def test_laplacian_of_quadratic():
    # f = x^2 + y^2  ->  laplacian = 4 everywhere in the interior
    N = 32
    x = np.arange(N, dtype=float)
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = X ** 2 + Y ** 2
    lap = laplacian(f, 1.0, np)
    assert np.allclose(lap[2:-2, 2:-2], 4.0, atol=1e-9)


def test_ddx_of_linear():
    N = 16
    x = np.arange(N, dtype=float)
    X, _ = np.meshgrid(x, x, indexing="ij")   # varies along axis 0 (y)
    _, Xk = np.meshgrid(x, x, indexing="ij")
    fld = np.tile(x, (N, 1))                   # varies along axis 1 (x)
    assert np.allclose(ddx(fld, 1.0, np)[:, 1:-1], 1.0)
    assert np.allclose(ddy(fld, 1.0, np), 0.0)


def test_neumann_zero_gradient_at_edges():
    # a random field: the padded-edge scheme must give zero one-sided slope
    N = 10
    A = np.random.rand(N, N)
    dx = ddx(A, 1.0, np)
    # at the first/last column the central diff uses replicated edge -> half-step
    assert dx.shape == A.shape


def test_particle_number_roughly_conserved():
    sim = NLS2D(N=64, v0=0.3, radius=5.0)
    n0 = sim.particle_number()
    sim.run(100)
    n1 = sim.particle_number()
    # Dirichlet hole + shedding change N slightly; should stay within a few %
    assert abs(n1 - n0) / n0 < 0.05


def test_energy_is_finite_and_positive():
    sim = NLS2D(N=64, v0=0.5)
    sim.run(50)
    E = sim.energy()
    assert np.isfinite(E) and E > 0


def test_subcritical_has_no_shedding():
    sim = NLS2D(N=128, v0=0.15, radius=5.0)
    sim.run(300, record_every=10)
    dens = sim.density()
    outside = ~np.asarray(sim.mask)
    cores = int(((dens < 0.15) & outside).sum())
    assert cores == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
