r"""2D non-linear Schrödinger (Gross–Pitaevskii) solver for superfluid flow
past an obstacle.

Physics
-------
We integrate the defocusing NLS equation in a Galilean-boosted frame
(report eq. 4):

.. math::

    i\,\partial_t \Psi = -\Psi - \tfrac12 \nabla^2 \Psi + |\Psi|^2 \Psi
                         + i\,v_0\,\partial_x \Psi ,

on a square domain with Neumann conditions on the outer boundary and a
Dirichlet disk (:math:`\Psi = 0`) of radius ``a`` at the centre. Writing
:math:`\Psi = U + iV`, the real/imaginary parts evolve as

.. math::

    \partial_t U &= -\tfrac12 \nabla^2 V + (|\Psi|^2 - 1)\,V + v_0\,\partial_x U,\\
    \partial_t V &= +\tfrac12 \nabla^2 U - (|\Psi|^2 - 1)\,U + v_0\,\partial_x V.

Time stepping
-------------
Crank–Nicolson (implicit midpoint), solved by a fixed-point iteration
(report eqs. 13–14):

.. math::

    X^* = \psi^t + \tfrac{\Delta t}{2} f(\psi^t), \qquad
    X_{n+1} = X^* + \tfrac{\Delta t}{2} f(X_n),\qquad
    \psi^{t+1} = X_\infty .

The scheme conserves the number of particles and the energy well, which is
why it is preferred here over an explicit Euler step.

.. note::
   The original ``NLSE1attempt.py`` aliased the "new" and "old" arrays
   (``Unew = U`` without a copy), so its fixed-point iteration updated the
   field in place. This class implements the scheme as documented (with a
   held-fixed ``X*``); results are therefore the *intended* ones and may
   differ slightly from the original figures.
"""
from __future__ import annotations

from .backend import get_backend, to_numpy
from .operators import laplacian, ddx, ddy, d2dx2, d2dxdy
from . import initial as ic


class NLS2D:
    def __init__(self, N=128, dx=1.0, dt=0.05, v0=0.5, radius=5.0,
                 cn_iters=6, device="cpu", dtype=None, ic_kind="homogeneous",
                 ic_kwargs=None):
        """Create a solver.

        Parameters
        ----------
        N : int
            Grid size (N x N).
        dx, dt : float
            Space/time steps. Original study used dx=1, dt=0.05.
        v0 : float
            Flow speed. Vortex shedding begins near v0 ~ 0.4 (critical velocity).
        radius : float
            Obstacle radius ``a``.
        cn_iters : int
            Fixed-point iterations per Crank-Nicolson step (original used 6).
        device : {"cpu","gpu","auto"}
            Compute backend.
        dtype : str or None
            "float32" or "float64". Defaults to float32 on GPU (fast on RTX 2060)
            and float64 on CPU.
        ic_kind : {"homogeneous","stochastic"}
            Initial condition family (see :mod:`nlsf.initial`).
        """
        self.xp, self.device = get_backend(device)
        xp = self.xp
        if dtype is None:
            dtype = "float32" if self.device == "gpu" else "float64"
        self.dtype = xp.dtype(dtype)

        self.N, self.dx, self.dt = int(N), float(dx), float(dt)
        self.v0, self.a, self.cn_iters = float(v0), float(radius), int(cn_iters)

        # obstacle + force-band masks, and outward normals on the band
        ii, kk = xp.meshgrid(xp.arange(N), xp.arange(N), indexing="ij")
        c = N / 2.0
        r2 = (c - ii) ** 2 + (c - kk) ** 2
        self.mask = r2 <= self.a ** 2
        self.band = (r2 >= (self.a - 1) ** 2) & (r2 <= (self.a + 1) ** 2)
        rr = xp.sqrt(r2)
        rr = xp.where(rr == 0, xp.asarray(1.0), rr)
        self.nx = ((kk - c) / rr).astype(self.dtype)
        self.ny = ((ii - c) / rr).astype(self.dtype)
        self._band_count = int(self.band.sum())

        # initial field
        ic_kwargs = ic_kwargs or {}
        if ic_kind == "homogeneous":
            self.U, self.V = ic.homogeneous(N, xp, self.dtype)
        elif ic_kind == "stochastic":
            self.U, self.V = ic.stochastic(N, xp, self.dtype, **ic_kwargs)
        else:
            raise ValueError(f"unknown ic_kind={ic_kind!r}")
        self._apply_obstacle(self.U, self.V)
        self.t = 0.0

    # ---------------------------------------------------------------- core
    def _apply_obstacle(self, U, V):
        U[self.mask] = 0.0
        V[self.mask] = 0.0

    def _rhs(self, U, V):
        xp, dx, v0 = self.xp, self.dx, self.v0
        absm1 = U * U + V * V - 1.0
        fU = -0.5 * laplacian(V, dx, xp) + absm1 * V + v0 * ddx(U, dx, xp)
        fV = 0.5 * laplacian(U, dx, xp) - absm1 * U + v0 * ddx(V, dx, xp)
        return fU, fV

    def step(self):
        """Advance the field by one time step ``dt``."""
        dt = self.dt
        fU0, fV0 = self._rhs(self.U, self.V)
        Ustar = self.U + 0.5 * dt * fU0
        Vstar = self.V + 0.5 * dt * fV0
        Un, Vn = Ustar.copy(), Vstar.copy()
        for _ in range(self.cn_iters):
            fU, fV = self._rhs(Un, Vn)
            Un = Ustar + 0.5 * dt * fU
            Vn = Vstar + 0.5 * dt * fV
            self._apply_obstacle(Un, Vn)
        self.U, self.V = Un, Vn
        self.t += dt

    # --------------------------------------------------------- diagnostics
    def density(self):
        r"""Return :math:`|\Psi|^2` as a host (NumPy) array."""
        return to_numpy(self.U * self.U + self.V * self.V)

    def phase(self):
        r"""Return :math:`\arg(\Psi)` as a host (NumPy) array."""
        return to_numpy(self.xp.arctan2(self.V, self.U))

    def force_x(self):
        r"""Mean linear drag-force density :math:`\langle f_x\rangle` on the
        obstacle boundary, from the momentum-flux (stress) tensor."""
        xp, dx = self.xp, self.dx
        U, V = self.U, self.V
        absPsi = U * U + V * V
        Txx = 0.5 * (ddx(U, dx, xp) ** 2 - U * d2dx2(U, dx, xp)
                     + ddx(V, dx, xp) ** 2 - V * d2dx2(V, dx, xp)) + 0.5 * absPsi ** 2
        Txy = 0.5 * (ddx(U, dx, xp) * ddy(U, dx, xp) - U * d2dxdy(U, dx, xp)
                     + ddx(V, dx, xp) * ddy(V, dx, xp) - V * d2dxdy(V, dx, xp))
        fik = (Txx * self.nx + Txy * self.ny) * self.band
        if not self._band_count:
            return 0.0
        return float(fik.sum()) / self._band_count

    def particle_number(self):
        r"""Total particle number :math:`N = \int |\Psi|^2\,dx`."""
        return float((self.U * self.U + self.V * self.V).sum()) * self.dx ** 2

    def energy(self):
        r"""Total energy :math:`\int [\tfrac12|\nabla\Psi|^2
        + \tfrac12(|\Psi|^2-1)^2]\,dx` (fixed vs. the original, which had a
        spurious gradient cross-term)."""
        xp, dx = self.xp, self.dx
        gradsq = (ddx(self.U, dx, xp) ** 2 + ddy(self.U, dx, xp) ** 2
                  + ddx(self.V, dx, xp) ** 2 + ddy(self.V, dx, xp) ** 2)
        pot = (self.U * self.U + self.V * self.V - 1.0) ** 2
        return float((0.5 * gradsq + 0.5 * pot).sum()) * dx ** 2

    # -------------------------------------------------------------- driver
    def run(self, n_steps, record_every=1, on_record=None):
        """Integrate ``n_steps`` steps, recording ``(t, force_x)`` every
        ``record_every`` steps. ``on_record(step, sim)`` is an optional callback
        (e.g. to save frames)."""
        import numpy as np
        ts, fs = [], []
        for s in range(n_steps):
            self.step()
            if s % record_every == 0:
                ts.append(self.t)
                fs.append(self.force_x())
                if on_record is not None:
                    on_record(s, self)
        return np.asarray(ts), np.asarray(fs)
