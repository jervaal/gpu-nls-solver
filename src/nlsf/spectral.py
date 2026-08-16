r"""Spectral split-step Fourier integrator for the 2D NLS / Gross–Pitaevskii
equation.

Why this on top of the finite-difference solver
-----------------------------------------------
The Laplacian is treated *exactly* in Fourier space, so the method is
**spectrally accurate in space** and (with Strang splitting) second-order in
time. Each step costs two FFTs, which map beautifully onto the GPU via
``cupy.fft`` (cuFFT). For smooth superfluid fields this is dramatically more
accurate per grid point than second-order finite differences, and it is the
standard tool for NLS/GPE.

Equation and splitting
----------------------
We solve (report eq. 4)

.. math::
    i\,\partial_t \Psi = -\Psi - \tfrac12\nabla^2\Psi + |\Psi|^2\Psi
                         + i v_0 \partial_x \Psi,

i.e. :math:`\partial_t\Psi = i\Psi + \tfrac{i}{2}\nabla^2\Psi + v_0\partial_x\Psi
- i|\Psi|^2\Psi`. Strang splitting separates the linear part (exact in Fourier
space) from the density-dependent phase rotation (exact in real space):

1. half nonlinear:  :math:`\Psi \leftarrow \Psi\,e^{-i(|\Psi|^2 + V)\,\Delta t/2}`
2. full linear:     :math:`\hat\Psi \leftarrow
   e^{\,i(1 - k^2/2 + v_0 k_x)\,\Delta t}\,\hat\Psi`
3. half nonlinear:  :math:`\Psi \leftarrow \Psi\,e^{-i(|\Psi|^2 + V)\,\Delta t/2}`

Boundaries
----------
The FFT implies **periodic** boundaries (unlike the finite-difference solver's
Neumann walls). The obstacle is imposed with a smooth, strong repulsive
potential ``V`` (a soft wall), and an optional **absorbing sponge** near the
domain edge damps outgoing sound so it does not wrap around the box. For a
sufficiently large box the local shedding physics near the obstacle is
unchanged.
"""
from __future__ import annotations

from .backend import get_backend, to_numpy


class NLSSpectral:
    def __init__(self, N=256, dx=1.0, dt=0.02, v0=0.5, radius=5.0,
                 device="cpu", dtype=None, obstacle_V=50.0, wall_width=1.5,
                 sponge_width=0, sponge_strength=0.5):
        """Spectral solver.

        Parameters
        ----------
        obstacle_V : float
            Height of the repulsive potential representing the obstacle.
        wall_width : float
            Smoothing width (in cells) of the obstacle edge — avoids Gibbs
            ringing that a hard Ψ=0 projection would cause in Fourier space.
        sponge_width : int
            Thickness (in cells) of an absorbing layer at the domain edge.
            0 disables it (pure periodic).
        sponge_strength : float
            Damping rate of the sponge layer.
        """
        self.xp, self.device = get_backend(device)
        xp = self.xp
        if dtype is None:
            dtype = "complex64" if self.device == "gpu" else "complex128"
        self.cdtype = xp.dtype(dtype)
        self.rdtype = xp.dtype("float32" if self.cdtype == xp.dtype("complex64")
                               else "float64")

        self.N, self.dx, self.dt = int(N), float(dx), float(dt)
        self.v0, self.a = float(v0), float(radius)

        # coordinates and wavenumbers
        ii, kk = xp.meshgrid(xp.arange(N), xp.arange(N), indexing="ij")
        c = N / 2.0
        r = xp.sqrt((ii - c) ** 2 + (kk - c) ** 2)
        self.mask = (r <= self.a)                    # for diagnostics/force band
        self.band = (r >= self.a - 1) & (r <= self.a + 1)
        rr = xp.where(r == 0, xp.asarray(1.0), r)
        self.nx = ((kk - c) / rr).astype(self.rdtype)
        self.ny = ((ii - c) / rr).astype(self.rdtype)
        self._band_count = int(self.band.sum())

        # smooth obstacle potential (soft wall): high inside, 0 outside
        self.V = (obstacle_V * 0.5 * (1.0 - xp.tanh((r - self.a) / wall_width))
                  ).astype(self.rdtype)

        # optional absorbing sponge (relaxation toward background at edges)
        self.gamma = xp.zeros((N, N), dtype=self.rdtype)
        self._has_sponge = bool(sponge_width and sponge_width > 0)
        if self._has_sponge:
            d_edge = xp.minimum(xp.minimum(ii, N - 1 - ii),
                                xp.minimum(kk, N - 1 - kk))
            s = xp.clip((sponge_width - d_edge) / sponge_width, 0, 1)
            self.gamma = (sponge_strength * s ** 2).astype(self.rdtype)
        self.psi_bg = xp.asarray(1.0 + 0.0j, dtype=self.cdtype)  # steady state

        # Fourier multiplier for the exact linear step
        k1 = 2.0 * xp.pi * xp.fft.fftfreq(N, d=dx)
        KX, KY = xp.meshgrid(k1, k1, indexing="ij")   # KX along axis 0? fix below
        # d/dx acts along axis 1 (columns); build kx on axis 1
        kxv = 2.0 * xp.pi * xp.fft.fftfreq(N, d=dx)
        KXc = xp.tile(kxv, (N, 1))                     # varies along axis 1 (x)
        KYc = xp.tile(kxv[:, None], (1, N))            # varies along axis 0 (y)
        k2 = KXc ** 2 + KYc ** 2
        phase = (1.0 - 0.5 * k2 + self.v0 * KXc) * self.dt
        self.lin = xp.exp(1j * phase).astype(self.cdtype)

        # initial field: homogeneous background, damped inside the obstacle
        self.psi = xp.ones((N, N), dtype=self.cdtype)
        self.psi *= xp.exp(-self.V * 0.1)              # dip density inside wall
        self.t = 0.0

    # ------------------------------------------------------------------ step
    def step(self):
        xp, dt = self.xp, self.dt
        psi = self.psi
        # half nonlinear + potential
        dens = (psi.real ** 2 + psi.imag ** 2)
        psi = psi * xp.exp(-1j * (dens + self.V) * (dt * 0.5))
        # full linear (exact in Fourier space)
        psi = xp.fft.ifft2(self.lin * xp.fft.fft2(psi))
        # half nonlinear + potential
        dens = (psi.real ** 2 + psi.imag ** 2)
        psi = psi * xp.exp(-1j * (dens + self.V) * (dt * 0.5))
        # absorbing sponge: relax toward the uniform background (Psi = 1),
        # which is the steady state of the boosted equation. Only active where
        # gamma > 0 (a thin edge layer), so it absorbs outgoing sound without
        # removing mass from the bulk.
        if self._has_sponge:
            decay = xp.exp(-self.gamma * dt)
            psi = self.psi_bg + (psi - self.psi_bg) * decay
        self.psi = psi
        self.t += dt

    # ----------------------------------------------------------- diagnostics
    def density(self):
        return to_numpy(self.psi.real ** 2 + self.psi.imag ** 2)

    def phase(self):
        return to_numpy(self.xp.angle(self.psi))

    def force_x(self):
        r"""Mean linear drag density on the obstacle boundary (stress tensor),
        computed spectrally-consistent via central differences of U, V."""
        from .operators import ddx, ddy, d2dx2, d2dxdy
        xp, dx = self.xp, self.dx
        U, V = self.psi.real, self.psi.imag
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
        return float((self.psi.real ** 2 + self.psi.imag ** 2).sum()) * self.dx ** 2

    def run(self, n_steps, record_every=1, on_record=None):
        import numpy as np
        ts, fs = [], []
        for s in range(n_steps):
            self.step()
            if s % record_every == 0:
                ts.append(self.t); fs.append(self.force_x())
                if on_record is not None:
                    on_record(s, self)
        return np.asarray(ts), np.asarray(fs)
