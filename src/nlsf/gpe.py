r"""Batched split-step Gross–Pitaevskii solver with arbitrary, *time-dependent*
obstacle geometry.

This is the engine for the geometry study. Relative to ``NLSSpectral`` it adds
four things, each of which was needed by a physics question we could not ask
before:

1. **Arbitrary shapes** (``nlsf.geometry``) instead of a hard-coded disk, with
   the drag computed in a way that is valid for any boundary.
2. **A batch axis.** ``psi`` has shape ``(B, N, N)``; the flow speed, the
   obstacle, or the initial noise may differ per slice. A 17-point velocity
   sweep, or 8 shapes at once, is *one* stream of FFTs — which is what turns a
   GPU from "mildly faster" into "an order of magnitude faster", because a
   single 256² FFT does not come close to filling an RTX 2060.
3. **Imaginary time** (:meth:`relax`) to prepare the true ground state of a
   given geometry — the mandatory starting point for a quench experiment, where
   "the liquid is at rest" must mean *at rest*, not "close to it".
4. **A time-dependent potential**, so the obstacle can be *morphed* from one
   shape into another at a controlled rate (:class:`ShapeRamp`).

Equation
--------
Same as the report (units ``m = hbar = c_s = 1``, so the healing length is
``xi = 1/sqrt(2)``):

.. math::
    i\,\partial_t\Psi = -\Psi - \tfrac12\nabla^2\Psi + |\Psi|^2\Psi + V\Psi
                        - i\,v_0\,\partial_x\Psi .

.. note::
   The sign of the boost term is flipped with respect to the report (which
   writes ``+ i v0 d_x``). The two are the same equation under ``x -> -x``; with
   the sign used here, **``v0 > 0`` means the fluid flows towards +x**, so the
   wake appears on the right of every figure and the drag comes out positive
   along the flow. With the report's sign the flow runs to the *left* and the
   drag is negative-x, which is a needless trap.

Strang splitting, with the potential evaluated at the **midpoint** of the step
so that a moving/morphing ``V`` keeps second-order accuracy:

``N(dt/2) · L(dt) · N(dt/2)``,  ``L`` exact in Fourier space,
``N`` exact in real space.
"""
from __future__ import annotations

import math

import numpy as np

from .backend import get_backend, to_numpy
from .fft import make_fft
from . import geometry as geo

__all__ = ["GPE", "ShapeRamp", "ParamRamp",
           "rotation_ramp", "aspect_ramp", "corner_ramp"]


# --------------------------------------------------------------------------
class _Ramp:
    """Common timing logic for a geometry quench.

    A ramp supplies two things to the solver: the schedule ``s(t)`` in
    ``[0, 1]``, and the signed distance field ``phi(s)`` of the geometry at that
    point along the path. Subclasses differ only in what "the path from A to B"
    means — blending two shapes, or rigidly rotating one.
    """

    #: set by :meth:`prepare`
    _ready = False

    def prepare(self, X, Y, xp, rdtype):    # pragma: no cover - abstract
        raise NotImplementedError

    def phi(self, s, xp):                   # pragma: no cover - abstract
        raise NotImplementedError

    def s(self, t):
        """Blend parameter at time ``t``: scalar, or one value per batch slice."""
        tau = self.tau
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(tau > 0, (t - self.t0) / np.where(tau > 0, tau, 1.0),
                         np.inf)
        u = np.clip(np.where(t <= self.t0, 0.0, u), 0.0, 1.0)
        if self.profile == "linear":
            s = u
        elif self.profile == "smooth":
            s = 0.5 * (1.0 - np.cos(np.pi * u))
        else:
            s = 0.5 * (1.0 + np.tanh(6.0 * (2.0 * u - 1.0)))
            s = np.where(u <= 0, 0.0, np.where(u >= 1, 1.0, s))
        return float(s[0]) if self.scalar else s

    def done(self, t):
        return bool(np.all(t >= self.t0 + self.tau))

    def _set_timing(self, tau, t0, profile):
        self.tau = np.atleast_1d(np.asarray(tau, dtype=float))
        self.scalar = np.isscalar(tau) or getattr(tau, "ndim", 1) == 0
        self.t0, self.profile = float(t0), profile


class ShapeRamp(_Ramp):
    r"""Drive a shape quench: morph obstacle A into obstacle B over a time
    ``tau`` starting at ``t0``.

    ``profile``:

    ``"smooth"``
        :math:`s(t) = \tfrac12[1-\cos(\pi u)]`, :math:`u=(t-t_0)/\tau` — smooth
        but with a discontinuous second derivative at the ends.
    ``"tanh"``
        :math:`s = \tfrac12[1+\tanh(6(2u-1))]` — :math:`C^\infty`, so the
        excitation spectrum is exponentially small at large ``tau``. This is the
        one to use for adiabaticity scans, because any kink in ``s(t)`` would
        put a power-law floor on the injected energy and mask the real
        adiabatic behaviour.
    ``"linear"``
        constant rate; the kinks at both ends dominate at large ``tau``.

    ``tau = 0`` is a *sudden* quench (the potential jumps in one step).

    ``tau`` may be an **array**, one quench rate per batch slice: the whole
    sudden-to-adiabatic scan then runs as a single batched simulation, which is
    the only way it fits in a few minutes.
    """

    def __init__(self, A, B, tau, t0=0.0, profile="tanh"):
        self.A, self.B = A, B
        self._set_timing(tau, t0, profile)

    def prepare(self, X, Y, xp, rdtype):
        self._phiA = self.A.phi(X, Y, xp).astype(rdtype)
        self._phiB = self.B.phi(X, Y, xp).astype(rdtype)
        self._ready = True

    def phi(self, s, xp):
        sb = xp.asarray(np.atleast_1d(s), dtype=self._phiA.dtype)[:, None, None]
        return (1.0 - sb) * self._phiA[None] + sb * self._phiB[None]


class ParamRamp(_Ramp):
    r"""Move along a **path in shape-parameter space**: ``shape_fn(s)`` returns
    the geometry at ``s in [0, 1]``, and the SDF is re-evaluated as the path is
    traversed.

    This is not the same as blending two SDFs, and the difference matters.
    Blending a cigar at 0° with the same cigar at 90° does not rotate it — the
    intermediate level set is a cross. Blending a horizontal and a vertical
    ellipse of equal area gives an intermediate that is *fatter than both*, so
    the deformation quench comes with a spurious monopole (breathing) kick on
    top of the quadrupole one is trying to study. Parameterising the path
    instead lets us hold the area fixed exactly, all the way along.

    Use the factory helpers below rather than this class directly.
    """

    def __init__(self, shape_fn, tau=0.0, t0=0.0, profile="tanh",
                 container=False, name="param"):
        self.shape_fn, self.container, self.name = shape_fn, container, name
        self._set_timing(tau, t0, profile)

    def prepare(self, X, Y, xp, rdtype):
        self._X, self._Y, self._rdtype = X, Y, rdtype
        self._ready = True

    def phi(self, s, xp):
        out = []
        for sv in np.atleast_1d(s):
            p = self.shape_fn(float(sv)).phi(self._X, self._Y, xp)
            out.append(-p if self.container else p)
        return xp.stack(out, axis=0).astype(self._rdtype)


def rotation_ramp(shape, dtheta=math.pi / 2, **kw):
    r"""Rigid rotation by ``dtheta``: same body, same area, same aspect ratio,
    only the orientation changes.

    For a *trap* this is the textbook way to excite the **scissors mode**, whose
    frequency is the sharpest available discriminator between a superfluid
    (irrotational flow, :math:`\omega=\sqrt{\omega_x^2+\omega_y^2}`) and a normal
    fluid (which instead follows the trap rigidly).
    """
    th0 = shape.theta

    def fn(s):
        return geo.Superellipse(shape.a, shape.b, shape.p, th0 + s * dtheta,
                                shape.center)
    return ParamRamp(fn, name="rotate", **kw)


def aspect_ramp(shape, aspect_end, **kw):
    r"""**Squeeze** at constant area: the aspect ratio ``b/a`` is swept
    geometrically from its initial value to ``aspect_end`` while ``a*b`` is held
    fixed.

    ``x -> e^{-\lambda}x``, ``y -> e^{+\lambda}y`` with ``a b`` constant is
    exactly a symplectic *squeeze* of the confining geometry — which is why this
    particular path, and not an arbitrary morph, is the one to compare with the
    optics analogy (see ``docs/quench.md``).
    """
    r0, prod = shape.b / shape.a, shape.a * shape.b

    def fn(s):
        r = r0 * (aspect_end / r0) ** s
        a = math.sqrt(prod / r)
        return geo.Superellipse(a, a * r, shape.p, shape.theta, shape.center)
    return ParamRamp(fn, name="squeeze", **kw)


def corner_ramp(shape, p_end=10.0, **kw):
    """Sharpen (or round) the corners at constant area: ``p`` is swept from the
    shape's value to ``p_end``. ``2 -> 10`` is "circle becomes square"."""
    p0, area = shape.p, shape.area

    def fn(s):
        p = p0 * (p_end / p0) ** s
        base = geo.Superellipse(shape.a, shape.b, p, shape.theta, shape.center)
        return base.with_area(area)
    return ParamRamp(fn, name="corners", **kw)


# --------------------------------------------------------------------------
class GPE:
    """Batched GPE solver on a periodic square box.

    Parameters
    ----------
    N, dx, dt : grid and time step. The box is ``L = N*dx`` on a side.
    v0 : float or sequence
        Flow speed(s). A sequence creates a batch, one flow speed per slice.
    shape : nlsf.geometry shape, list of shapes, or None
        The obstacle. A list creates a batch, one shape per slice. ``None``
        means no obstacle (useful for pure-quench / homogeneous studies).
    ramp : ShapeRamp, optional
        If given, ``shape`` is ignored and the potential follows the ramp.
        Cannot be combined with a per-slice shape batch.
    V0, wall : float
        Height and thickness (physical units) of the soft obstacle wall.
    sponge_width, sponge_strength : absorbing edge layer (0 disables). Leave it
        off for closed-box energy accounting; turn it on for open flow.
    dtype : "complex64" (default on GPU) or "complex128".
    """

    def __init__(self, N=256, dx=0.5, dt=0.02, v0=0.0, shape=None, ramp=None,
                 V0=40.0, wall=1.0, sponge_width=0, sponge_strength=0.5,
                 device="cpu", dtype=None, workers=-1, v0_ramp=None, g=1.0,
                 mu=1.0):
        self.xp, self.device = get_backend(device)
        xp = self.xp
        if dtype is None:
            dtype = "complex64" if self.device == "gpu" else "complex128"
        self.cdtype = xp.dtype(dtype)
        self.rdtype = xp.dtype("float32" if self.cdtype == xp.dtype("complex64")
                               else "float64")
        self.fft2, self.ifft2 = make_fft(xp, self.device, workers=workers)

        # (Ny, Nx): a rectangular domain is allowed and is the right choice for
        # a channel. self.N stays as the transverse size so existing calls that
        # pass a single int keep working unchanged.
        self.ny, self.nx = geo.as_shape(N)
        self.N = self.ny
        self.dx, self.dt = float(dx), float(dt)
        self.Lx, self.Ly = self.nx * self.dx, self.ny * self.dx
        self.L = self.Ly
        self.ncells = self.nx * self.ny
        self.V0, self.wall = float(V0), float(wall)
        # Chemical potential and interaction strength. The equilibrium
        # background is rho = mu/g and the sound speed is c^2 = g*rho = mu.
        # Quenching *both* with mu/g fixed therefore changes the Bogoliubov
        # spectrum omega_k = sqrt(e_k(e_k + 2 mu)) while leaving the condensate
        # itself untouched: a pure mode-basis rotation, the cleanest parametric
        # amplifier available. Use set_mu_g() so the Fourier multiplier is
        # rebuilt.
        self.g, self.mu = float(g), float(mu)
        self.t = 0.0

        # ---------------------------------------------------------- batching
        v0arr = np.atleast_1d(np.asarray(v0, dtype=float))
        shapes = shape if isinstance(shape, (list, tuple)) else [shape]
        n_tau = ramp.tau.size if ramp is not None else 1
        B = max(v0arr.size, len(shapes), n_tau)
        if n_tau not in (1, B):
            raise ValueError("ramp tau batch does not match v0/shape batch")
        if v0arr.size == 1:
            v0arr = np.repeat(v0arr, B)
        if len(shapes) == 1:
            shapes = list(shapes) * B
        if v0arr.size != B or len(shapes) != B:
            raise ValueError("v0 and shape batches must match or be length 1")
        self.B, self.v0 = B, v0arr
        self.shapes = shapes
        self.batched = not (np.isscalar(v0) and not isinstance(shape, (list, tuple)))

        # ------------------------------------------------------------- grid
        self.X, self.Y = geo.grid((self.ny, self.nx), self.dx, xp)

        # ------------------------------------------------ Fourier multiplier
        kx1 = 2.0 * xp.pi * xp.fft.fftfreq(self.nx, d=self.dx)
        ky1 = 2.0 * xp.pi * xp.fft.fftfreq(self.ny, d=self.dx)
        KX = xp.tile(kx1, (self.ny, 1))                   # varies along x (axis -1)
        KY = xp.tile(ky1[:, None], (1, self.nx))          # varies along y (axis -2)
        self.KX, self.KY = KX.astype(self.rdtype), KY.astype(self.rdtype)
        self.K2 = (KX ** 2 + KY ** 2).astype(self.rdtype)
        self._v0x = xp.asarray(self.v0, dtype=self.rdtype)[:, None, None]
        self._disp = (self.mu - 0.5 * self.K2)[None]
        # v0_ramp = (t0, tau): accelerate the flow from rest instead of
        # switching it on discontinuously. A sudden switch-on is itself a violent
        # quench — it radiates a sound burst comparable to the drag signal and
        # contaminates the first hundred time units of every run.
        self.v0_ramp = v0_ramp
        self._v0_frac = 0.0 if v0_ramp else 1.0
        self._set_lin(self._v0_frac)

        # -------------------------------------------------------- potential
        self.ramp = ramp
        if ramp is not None:
            if shape is not None:
                raise ValueError("pass either shape= or ramp=, not both")
            ramp.prepare(self.X, self.Y, xp, self.rdtype)
            self._s_cur = None
            self.V = self._V_from_s(ramp.s(0.0))
        else:
            self.V = self._static_V(shapes)
        self._dVdx = None

        # ------------------------------------------------------ sponge layer
        self._has_sponge = bool(sponge_width and sponge_width > 0)
        if self._has_sponge:
            ii = xp.tile(xp.arange(self.ny)[:, None], (1, self.nx))
            kk = xp.tile(xp.arange(self.nx)[None, :], (self.ny, 1))
            d_edge = xp.minimum(xp.minimum(ii, self.ny - 1 - ii),
                                xp.minimum(kk, self.nx - 1 - kk))
            s = xp.clip((sponge_width - d_edge) / sponge_width, 0, 1)
            self.decay = xp.exp(-(sponge_strength * s ** 2) * self.dt).astype(self.rdtype)
        self.psi_bg = xp.asarray(1.0 + 0.0j, dtype=self.cdtype)

        # ------------------------------------------------------ initial field
        self.psi = xp.ones((self.B, self.ny, self.nx), dtype=self.cdtype)
        self.psi = self.psi * xp.exp(-0.15 * self.V).astype(self.cdtype)

    # -------------------------------------------------------- flow ramp / lin
    def _set_lin(self, frac):
        xp = self.xp
        self._lin_phase = self._disp - (frac * self._v0x) * self.KX[None]
        self.lin = xp.exp(1j * self._lin_phase * self.dt).astype(self.cdtype)
        self._v0_frac = frac

    def set_mu_g(self, mu=None, g=None):
        """Change the chemical potential and/or the interaction strength, and
        rebuild the linear propagator. Called mid-run this is a *quench*."""
        if mu is not None:
            self.mu = float(mu)
            self._disp = (self.mu - 0.5 * self.K2)[None]
        if g is not None:
            self.g = float(g)
        self._set_lin(self._v0_frac)

    def _v0_fraction(self, t):
        if self.v0_ramp is None:
            return 1.0
        t0, tau = self.v0_ramp
        if t <= t0:
            return 0.0
        if tau <= 0 or t >= t0 + tau:
            return 1.0
        u = (t - t0) / tau
        return 0.5 * (1.0 - math.cos(math.pi * u))

    def v0_now(self):
        return self.v0 * self._v0_frac

    # ------------------------------------------------------------ potentials
    def _static_V(self, shapes):
        xp = self.xp
        if all(s is None for s in shapes):
            return xp.zeros((1, self.ny, self.nx), dtype=self.rdtype)
        Vs = [(xp.zeros((self.ny, self.nx), dtype=self.rdtype) if s is None
               else s.potential(self.X, self.Y, xp, self.V0, self.wall).astype(self.rdtype))
              for s in shapes]
        V = xp.stack(Vs, axis=0)
        if self.B > 1 and all(s is shapes[0] for s in shapes):
            V = V[:1]                                    # broadcast, save memory
        return V

    def _V_from_s(self, s):
        """Wall built from the blended SDF — one ``tanh`` per step, no rebuild
        of the geometry. ``s`` may be a scalar or one value per batch slice."""
        xp = self.xp
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        if self._s_cur is not None and s_arr.shape == self._s_cur.shape \
                and np.all(np.abs(s_arr - self._s_cur) < 1e-15):
            return self.V
        self._s_cur = s_arr
        phi = self.ramp.phi(s_arr, xp)
        return (self.V0 * 0.5 * (1.0 - xp.tanh(phi / self.wall))).astype(self.rdtype)

    def set_shape(self, shape):
        """Replace the obstacle (a *sudden* quench when called mid-run)."""
        self.shapes = [shape] * self.B
        self.V = self._static_V(self.shapes)
        self._dVdx = None

    # ----------------------------------------------------------------- steps
    def _nonlinear_half(self, V):
        xp, psi = self.xp, self.psi
        dens = psi.real ** 2 + psi.imag ** 2
        self.psi = psi * xp.exp(-1j * (self.g * dens + V) * (self.dt * 0.5))

    def step(self):
        """One real-time Strang step."""
        if self.v0_ramp is not None:
            frac = self._v0_fraction(self.t + 0.5 * self.dt)
            if frac != self._v0_frac:                    # frozen once ramped
                self._set_lin(frac)
        if self.ramp is not None:                        # V at the midpoint
            V = self._V_from_s(self.ramp.s(self.t + 0.5 * self.dt))
            if V is not self.V:
                self.V, self._dVdx = V, None
        V = self.V
        self._nonlinear_half(V)
        self.psi = self.ifft2(self.lin * self.fft2(self.psi))
        self._nonlinear_half(V)
        if self._has_sponge:
            self.psi = self.psi_bg + (self.psi - self.psi_bg) * self.decay
        self.t += self.dt

    def relax(self, n_steps=6000, dtau=0.05, anneal=(1.0, 0.2, 0.04, 0.008),
              tol=1e-12, check_every=200):
        r"""Imaginary-time propagation to the ground state of the *current*
        potential.

        Replacing ``t -> -i tau`` turns the phase factors into real
        exponentials. No renormalisation is needed here: the chemical potential
        ``mu = 1`` is already subtracted in the equation, so the long-wavelength
        growth ``e^{+\tau}`` is exactly balanced by the nonlinear damping
        ``e^{-\rho\tau}``. The fixed point is the stationary state with a
        uniform background — the "liquid at rest".

        **Why the annealing.** Strang splitting is *not* exact for the uniform
        background in imaginary time: solving the fixed point of
        ``N(d\tau/2) L(d\tau) N(d\tau/2)`` for a constant field gives
        :math:`\rho_\infty = 2/(2+d\tau)`, i.e. a background biased low by
        :math:`d\tau/2` — 2.4% at ``dtau = 0.05``. That is a *systematic* offset,
        not a transient: it never decays, and it would silently rescale every
        energy and every sound speed downstream. Stepping ``dtau`` down through
        ``anneal`` keeps the fast early convergence and drives the bias to
        ``~dtau*anneal[-1]/2`` (4e-3 % by default).

        Returns ``max|rho_bulk - 1|``, measured far from the obstacle.
        """
        xp = self.xp
        per_stage = max(1, n_steps // len(anneal))
        for fac in anneal:
            dt_i = dtau * fac
            lin_i = xp.exp(self._lin_phase * dt_i).astype(self.cdtype)
            E_prev = None
            for n in range(per_stage):
                dens = self.psi.real ** 2 + self.psi.imag ** 2
                self.psi = self.psi * xp.exp(-(self.g * dens + self.V) * (dt_i * 0.5))
                self.psi = self.ifft2(lin_i * self.fft2(self.psi))
                dens = self.psi.real ** 2 + self.psi.imag ** 2
                self.psi = self.psi * xp.exp(-(self.g * dens + self.V) * (dt_i * 0.5))
                if (n + 1) % check_every == 0:
                    E = float(np.sum(self.energy()["total"]))
                    if E_prev is not None and abs(E - E_prev) <= tol * max(abs(E_prev), 1e-30):
                        break
                    E_prev = E
        return self.background_error()

    def background_error(self):
        """``max|rho - 1|`` over the cells where the wall is negligible — the
        witness that imaginary time really converged."""
        dens = to_numpy(self.psi.real ** 2 + self.psi.imag ** 2)
        # cells outside every wall, judged relative to the wall height so the
        # criterion does not depend on how strong the obstacle was made
        far = to_numpy(self.V).max(axis=0) < 1e-6 * max(self.V0, 1e-12)
        if not far.any():
            return float("nan")
        return float(np.abs(dens[..., far] - self.mu / self.g).max())

    def run(self, n_steps, record_every=1, on_record=None, progress=False):
        """Advance ``n_steps``; return ``(t, drag)`` with drag of shape
        ``(n_records, B)``."""
        ts, fs = [], []
        for s in range(n_steps):
            self.step()
            if record_every and s % record_every == 0:
                ts.append(self.t)
                fs.append(self.drag())
                if on_record is not None:
                    on_record(s, self)
            if progress and record_every and s % (20 * record_every) == 0:
                print(f"\r  t={self.t:8.2f}", end="", flush=True)
        if progress:
            print()
        return np.asarray(ts), np.asarray(fs)

    # ----------------------------------------------------------- diagnostics
    def density(self, b=0):
        d = self.psi.real ** 2 + self.psi.imag ** 2
        return to_numpy(d[b] if self.B > 1 or d.ndim == 3 else d)

    def phase(self, b=0):
        return to_numpy(self.xp.angle(self.psi)[b])

    def potential(self, b=0):
        V = self.V
        return to_numpy(V[b] if V.shape[0] > b else V[0])

    def drag(self):
        r"""Drag force on the obstacle, :math:`F_x = \int \rho\,\partial_x V\,d^2x`.

        The fluid feels the force density :math:`-\rho\nabla V`; by Newton's
        third law the obstacle feels :math:`+\int\rho\nabla V`. This is *exact*
        for a soft wall, needs no boundary normals, no stress-tensor stencils
        and no arbitrary integration band — so it is the only definition that
        compares different shapes on an equal footing. (:meth:`drag_stress`
        keeps the report's stress-tensor version for continuity.)
        """
        xp = self.xp
        if self._dVdx is None:
            # Spectral derivative, not a central difference. The wall is a tanh
            # only ~2 cells thick, where a 2-point stencil has an O(dx^2 V''')
            # error of order unity per cell. For a fore-aft symmetric body those
            # errors cancel; for an asymmetric one (a wedge) they do not, and
            # they show up as a spurious *constant* drag of order 1 that is
            # already present in the v0 = 0 ground state — where the exact
            # momentum balance of a stationary state demands ∫rho grad V = 0.
            # The spectral derivative is the exact derivative of the same
            # trigonometric interpolant the solver evolves, so the identity is
            # respected to round-off.
            self._dVdx = self.ifft2(
                1j * self.KX[None] * self.fft2(self.V.astype(self.cdtype))).real
        dens = self.psi.real ** 2 + self.psi.imag ** 2
        return to_numpy((dens * self._dVdx).sum(axis=(-2, -1))) * self.dx ** 2

    def drag_stress(self, shape=None, half_width=1.0):
        """Report-style drag: mean of ``T_ik n_k`` over a boundary band."""
        from .operators import ddx, ddy, d2dx2, d2dxdy
        xp, dx = self.xp, self.dx
        sh = shape or self.shapes[0]
        if sh is None:
            return np.zeros(self.B)
        nx, ny = sh.normals(self.X, self.Y, xp, dx)
        band = sh.band(self.X, self.Y, xp, half_width)
        cnt = int(band.sum())
        if not cnt:
            return np.zeros(self.B)
        U, V_ = self.psi.real, self.psi.imag
        absPsi = U * U + V_ * V_
        Txx = 0.5 * (ddx(U, dx, xp) ** 2 - U * d2dx2(U, dx, xp)
                     + ddx(V_, dx, xp) ** 2 - V_ * d2dx2(V_, dx, xp)) + 0.5 * absPsi ** 2
        Txy = 0.5 * (ddx(U, dx, xp) * ddy(U, dx, xp) - U * d2dxdy(U, dx, xp)
                     + ddx(V_, dx, xp) * ddy(V_, dx, xp) - V_ * d2dxdy(V_, dx, xp))
        f = (Txx * nx[None] + Txy * ny[None]) * band[None]
        return to_numpy(f.sum(axis=(-2, -1))) / cnt

    def moments(self):
        r"""Density moments, per batch slice.

        Returns ``xx``, ``yy``, ``xy`` (all normalised by the particle number),
        plus the two shape observables read off in quench experiments:

        ``quadrupole``
            :math:`Q = (\langle x^2\rangle-\langle y^2\rangle)/
            (\langle x^2\rangle+\langle y^2\rangle)` — how elongated the cloud
            is along the flow axis. Oscillates after a *deformation* quench.
        ``scissors``
            :math:`S = 2\langle xy\rangle/(\langle x^2\rangle+\langle y^2\rangle)`
            — the tilt of the cloud. Oscillates after a *rotation* quench, and
            is zero for any un-tilted state, so it isolates the scissors mode
            from the breathing modes.
        """
        xp = self.xp
        rho = self.psi.real ** 2 + self.psi.imag ** 2
        n = rho.sum(axis=(-2, -1))
        xx = (rho * (self.X ** 2)[None]).sum(axis=(-2, -1)) / n
        yy = (rho * (self.Y ** 2)[None]).sum(axis=(-2, -1)) / n
        xy = (rho * (self.X * self.Y)[None]).sum(axis=(-2, -1)) / n
        xx, yy, xy = to_numpy(xx), to_numpy(yy), to_numpy(xy)
        return {"xx": xx, "yy": yy, "xy": xy,
                "quadrupole": (xx - yy) / (xx + yy),
                "scissors": 2.0 * xy / (xx + yy)}

    def particle_number(self):
        dens = self.psi.real ** 2 + self.psi.imag ** 2
        return to_numpy(dens.sum(axis=(-2, -1))) * self.dx ** 2

    # -------------------------------------------------------------- energies
    def _grad(self, f):
        """Spectral gradient of a (B,N,N) complex field."""
        fh = self.fft2(f)
        return self.ifft2(1j * self.KX[None] * fh), self.ifft2(1j * self.KY[None] * fh)

    def energy(self):
        r"""Energy budget, per batch slice.

        .. math::
            E = \int \Big[\tfrac12|\nabla\Psi|^2 + \tfrac12(|\Psi|^2-1)^2
                          + V|\Psi|^2\Big]\,d^2x

        Returned keys: ``kinetic`` (the full ``|grad Psi|^2/2``, i.e. flow +
        quantum pressure), ``internal``, ``potential``, ``total``.
        """
        xp = self.xp
        w = self.dx ** 2 / self.ncells
        ph = self.fft2(self.psi)
        kin = 0.5 * w * (self.K2[None] * (ph.real ** 2 + ph.imag ** 2)).sum(axis=(-2, -1))
        dens = self.psi.real ** 2 + self.psi.imag ** 2
        internal = (0.5 * self.g * self.dx ** 2
                    * ((dens - self.mu / self.g) ** 2).sum(axis=(-2, -1)))
        pot = self.dx ** 2 * (dens * self.V).sum(axis=(-2, -1))
        kin, internal, pot = (to_numpy(kin), to_numpy(internal), to_numpy(pot))
        return {"kinetic": kin, "internal": internal, "potential": pot,
                "total": kin + internal + pot}

    def energy_decomposition(self):
        r"""Nore–Abid–Brachet split of the kinetic energy.

        Write :math:`\mathbf{w} = \sqrt\rho\,\mathbf{v} =
        \mathrm{Im}(\Psi^*\nabla\Psi)/\sqrt\rho`. In Fourier space project

        .. math::
            \hat{\mathbf w}^{\,c} = \hat k(\hat k\cdot\hat{\mathbf w}), \qquad
            \hat{\mathbf w}^{\,i} = \hat{\mathbf w} - \hat{\mathbf w}^{\,c},

        so that :math:`E^i` is the energy of the **vortical** flow
        (:math:`\nabla\cdot\mathbf w^i = 0`) and :math:`E^c` that of **sound**
        (longitudinal, curl-free). :math:`E^q = \tfrac12\int|\nabla\sqrt\rho|^2`
        is the quantum pressure, which lives in the vortex cores and the wall.

        This is the observable that separates "the quench radiated phonons" from
        "the quench made vortices".
        """
        xp = self.xp
        gx, gy = self._grad(self.psi)
        dens = self.psi.real ** 2 + self.psi.imag ** 2
        rt = xp.sqrt(xp.maximum(dens, 1e-12))
        # Im(psi* grad psi) / sqrt(rho)
        wx = (self.psi.real * gx.imag - self.psi.imag * gx.real) / rt
        wy = (self.psi.real * gy.imag - self.psi.imag * gy.real) / rt

        wxh, wyh = self.fft2(wx.astype(self.cdtype)), self.fft2(wy.astype(self.cdtype))
        k2 = xp.maximum(self.K2, 1e-30)[None]
        dot = (self.KX[None] * wxh + self.KY[None] * wyh) / k2
        cxh, cyh = self.KX[None] * dot, self.KY[None] * dot
        ixh, iyh = wxh - cxh, wyh - cyh
        w = 0.5 * self.dx ** 2 / self.ncells
        Ec = w * ((cxh.real ** 2 + cxh.imag ** 2 + cyh.real ** 2 + cyh.imag ** 2)
                  ).sum(axis=(-2, -1))
        Ei = w * ((ixh.real ** 2 + ixh.imag ** 2 + iyh.real ** 2 + iyh.imag ** 2)
                  ).sum(axis=(-2, -1))
        rth = self.fft2(rt.astype(self.cdtype))
        Eq = w * (self.K2[None] * (rth.real ** 2 + rth.imag ** 2)).sum(axis=(-2, -1))
        return {"incompressible": to_numpy(Ei), "compressible": to_numpy(Ec),
                "quantum": to_numpy(Eq)}

    # ------------------------------------------------------------ correlators
    def pair_correlator(self, psi_ref=None, kbins=32):
        r"""Anomalous (pair) correlator of the fluctuations,
        :math:`\langle \delta\Psi_{\mathbf k}\,\delta\Psi_{-\mathbf k}\rangle`,
        averaged over the batch.

        A *normal* correlator :math:`\langle|\delta\Psi_k|^2\rangle` only counts
        how many quasiparticles were made. The **anomalous** one is non-zero
        only if the excitations at :math:`+\mathbf k` and :math:`-\mathbf k` are
        created *in phase-correlated pairs* — which is precisely the signature
        of a two-mode squeezed state. This is the quantity that decides whether
        a shape quench is "the superfluid analogue of squeezing" or just
        heating; see ``docs/quench.md``.

        Needs a batch of independent noise realisations to be meaningful
        (``B > 1``, seeded by :meth:`seed_noise`).

        ``psi_ref`` selects what counts as "the condensate" and it matters more
        than it looks. Subtracting a *fixed* reference leaves in any deterministic
        drift — an imperfectly converged ground state, a collective mode excited
        by the quench itself. That drift is identical in every realisation, so it
        survives the ensemble average in full, and for a real-valued density
        perturbation it satisfies ``d_{-k} = d_k^*`` exactly, i.e. it fakes
        ``|m_k| = n_k``: perfect apparent squeezing from nothing at all. The
        default ``"mean"`` subtracts the ensemble mean instead, which removes
        every deterministic component by construction. The price is a ``1/B``
        bias, so ``|m_k|/n_k`` has a noise floor of about ``1/sqrt(B)``: compare
        against that floor, not against zero.
        """
        xp = self.xp
        if psi_ref is None or (isinstance(psi_ref, str) and psi_ref == "mean"):
            ref = self.psi.mean(axis=0, keepdims=True)
        elif isinstance(psi_ref, str) and psi_ref == "background":
            ref = self.psi_bg
        else:
            ref = psi_ref
        d = self.fft2((self.psi - ref).astype(self.cdtype)) / math.sqrt(self.ncells)
        # the entry at -k, in FFT ordering: reverse each axis and roll by one
        dm = xp.roll(d[..., ::-1, ::-1], shift=(1, 1), axis=(-2, -1))
        anom = (d * dm).mean(axis=0)
        norm = (d * xp.conj(d)).real.mean(axis=0)
        return {"anomalous": to_numpy(anom), "normal": to_numpy(norm),
                "k": to_numpy(xp.sqrt(self.K2))}

    def seed_noise(self, amplitude=1e-3, seed=0, kmax=None):
        r"""Seed each batch slice with independent random fluctuations.

        With ``amplitude = sqrt(1/2)`` per mode this is the **truncated Wigner**
        vacuum: the classical field then carries the half-quantum of zero-point
        noise, and the classical GPE reproduces, to leading order, the quantum
        dynamics of the fluctuations — including quasiparticle pair creation.
        Smaller amplitudes give a purely classical linear-response probe.
        """
        xp = self.xp
        rng = np.random.default_rng(seed)
        n = rng.normal(size=(self.B, self.ny, self.nx, 2))
        noise = xp.asarray(n[..., 0] + 1j * n[..., 1], dtype=self.cdtype)
        if kmax is not None:
            h = self.fft2(noise)
            h = h * (self.K2[None] < kmax ** 2)
            noise = self.ifft2(h)
        self.psi = self.psi + amplitude * noise
        return self
