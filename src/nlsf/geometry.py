r"""Obstacle geometry for the GPE solver, via signed distance functions (SDF).

Why SDFs
--------
The original solver hard-coded a disk: a boolean mask ``r <= a`` plus the
analytic normals ``(x/r, y/r)``. That does not generalize. Here every obstacle
is described by a single scalar field

.. math::  \phi(x, y) \;\approx\; \text{signed distance to the boundary},

negative inside, zero on the wall, positive outside. From :math:`\phi` alone we
get, for *any* shape:

* the soft wall potential  :math:`V = \tfrac{V_0}{2}\,[1 - \tanh(\phi/w)]`,
  whose thickness ``w`` is the *same physical length* for every shape because
  :math:`\phi` is a true distance (this is what makes shape comparisons fair);
* the outward normal :math:`\hat n = \nabla\phi / |\nabla\phi|`, needed for the
  stress-tensor drag;
* a boundary band :math:`|\phi| < \delta` for line integrals;
* a continuous **morph** between two shapes, by interpolating the two SDFs.

The shape family
----------------
Everything is built from the *superellipse* (Lamé curve)

.. math::  \left|\frac{x'}{a}\right|^{p} + \left|\frac{y'}{b}\right|^{p} = 1 ,

with :math:`(x', y')` the coordinates rotated by :math:`\theta`. This single
two-parameter family already contains every case we want to study:

======================  ======  ==========  ==============================
shape                   ``p``   ``b/a``     physical role
======================  ======  ==========  ==============================
disk                    2       1           the report's reference case
ellipse "cigar" ‖ flow  2       < 1         streamlined body
ellipse "cigar" ⊥ flow  2       > 1         bluff body, broadside
square (faces on)       ≫ 2     1           sharp corners, flat faces
diamond (θ = 45°)       ≫ 2     1           sharp corners, wedge on
plate / bar             ≫ 2     ≪ 1 or ≫ 1  extreme aspect ratio
======================  ======  ==========  ==============================

Because ``p`` and ``b/a`` are continuous, "circle → square" and
"cigar ⊥ → cigar ‖" are *paths* in parameter space, not discrete jumps — which
is exactly what a shape quench needs.

Fair comparison
---------------
Two shapes can only be compared at fixed *something*. Use
:meth:`Superellipse.with_area` (equal displaced area — equal "amount of
obstacle") or :meth:`Superellipse.with_frontal` (equal projected width normal to
the flow — equal geometric cross-section). The two normalizations answer
different questions and generally disagree; see ``docs/geometry.md``.
"""
from __future__ import annotations

import math

__all__ = ["Superellipse", "Polygon", "ConvexPolygon", "Union", "Difference",
           "Complement", "Translated", "Morph",
           "SHAPES", "POLY_SHAPES", "GEN_SHAPES", "ALL_SHAPES", "make_shape",
           "regular_polygon", "star", "cross", "airfoil", "slit", "annulus",
           "grid", "as_shape", "wall_depth"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def as_shape(N):
    """Normalize a grid size to ``(Ny, Nx)``.

    ``N`` may be an int (square) or a pair. A **rectangular** domain is not a
    cosmetic choice: a channel four times longer than it is wide lets the wake
    develop and leave without wrapping onto the obstacle, and lets the
    transverse confinement be varied independently of the streamwise length.
    """
    if isinstance(N, (tuple, list)):
        ny, nx = N
        return int(ny), int(nx)
    return int(N), int(N)


def grid(N, dx, xp, center=None):
    """Return ``(X, Y)`` physical coordinate arrays, indexed ``[i, k]`` with
    ``i`` the row (y) and ``k`` the column (x), matching the rest of nlsf.

    ``N`` is ``(Ny, Nx)`` or a single int for a square box.
    """
    ny, nx = as_shape(N)
    if center is None:
        center = (0.5 * nx * dx, 0.5 * ny * dx)
    cx = xp.arange(nx, dtype=xp.float64) * dx
    cy = xp.arange(ny, dtype=xp.float64) * dx
    X = xp.tile(cx, (ny, 1)) - center[0]                # varies along axis 1
    Y = xp.tile(cy[:, None], (1, nx)) - center[1]       # varies along axis 0
    return X, Y


def _gamma_area_factor(p):
    """Area of ``|x/a|^p + |y/b|^p <= 1`` is ``4 a b * f(p)``."""
    return math.gamma(1.0 + 1.0 / p) ** 2 / math.gamma(1.0 + 2.0 / p)


class _Shape:
    """Base: anything that can produce an SDF on a grid."""

    def phi(self, X, Y, xp):                       # pragma: no cover - abstract
        raise NotImplementedError

    # ---------------------------------------------------------------- fields
    def potential(self, X, Y, xp, V0=40.0, width=1.0):
        r"""Soft repulsive wall :math:`V = \tfrac{V_0}{2}[1-\tanh(\phi/w)]`.

        ``width`` is in *physical* units. Keep it comparable to the healing
        length (``xi = 1/sqrt(2)`` here) so the wall is sharp but band-limited:
        a hard ``Psi = 0`` projection would cause Gibbs ringing in the spectral
        solver, and a too-soft wall changes the effective shape.
        """
        return V0 * 0.5 * (1.0 - xp.tanh(self.phi(X, Y, xp) / width))

    def normals(self, X, Y, xp, dx):
        r"""Outward unit normal :math:`\hat n = \nabla\phi/|\nabla\phi|`."""
        p = self.phi(X, Y, xp)
        gx = (xp.roll(p, -1, axis=1) - xp.roll(p, 1, axis=1)) / (2.0 * dx)
        gy = (xp.roll(p, -1, axis=0) - xp.roll(p, 1, axis=0)) / (2.0 * dx)
        g = xp.sqrt(gx * gx + gy * gy)
        g = xp.where(g < 1e-12, xp.asarray(1.0), g)
        return gx / g, gy / g

    def band(self, X, Y, xp, half_width=1.0):
        """Boolean mask of the boundary layer ``|phi| < half_width``."""
        return xp.abs(self.phi(X, Y, xp)) < half_width

    def inside(self, X, Y, xp):
        return self.phi(X, Y, xp) <= 0.0

    # ------------------------------------------------------- generic sizing
    # Composite shapes (unions, differences) have no closed-form area, but every
    # shape can be measured on a fine grid and rescaled by evaluating its SDF on
    # stretched coordinates. That gives *every* shape the same
    # with_area/with_frontal normalisation API, which is what makes fair
    # comparisons possible without special-casing each class.
    def measure(self, extent=2.5, n=1201, max_grow=5):
        """Numerically measured ``(area, frontal_width)``.

        The window is grown until the shape no longer touches its border. A
        fixed window would silently clip anything larger than it — and since the
        result feeds ``with_area``, a clipped measurement does not raise, it just
        makes the obstacle come out the wrong size.
        """
        import numpy as np
        for _ in range(max_grow):
            c = np.linspace(-extent, extent, n)
            h = c[1] - c[0]
            X = np.tile(c, (n, 1))
            Y = np.tile(c[:, None], (1, n))
            m = self.phi(X, Y, np) <= 0.0
            # An *empty* window also has to grow: a shape placed off-centre can
            # miss the initial window entirely, and returning zero area there
            # would make with_area divide by zero instead of reporting the
            # problem.
            touches = (not m.any() or m[0].any() or m[-1].any()
                       or m[:, 0].any() or m[:, -1].any())
            if not touches:
                rows = np.nonzero(m.any(axis=1))[0]
                return float(m.sum()) * h * h, float((rows[-1] - rows[0] + 1) * h)
            extent *= 2.0
        raise ValueError(
            f"{self.name}: shape not contained in a window of half-width "
            f"{extent / 2:g}; pass a bigger `extent` to measure()")

    @property
    def area(self):
        return self.measure()[0]

    @property
    def frontal(self):
        return self.measure()[1]

    def scaled(self, s):
        return _Scaled(self, s)

    def with_area(self, area):
        return self.scaled(math.sqrt(area / self.area))

    def with_frontal(self, width):
        return self.scaled(width / self.frontal)


class _Scaled(_Shape):
    """``base`` uniformly magnified by ``s`` about the origin."""

    def __init__(self, base, s):
        self.base, self.s = base, float(s)
        self.name = base.name

    def phi(self, X, Y, xp):
        return self.s * self.base.phi(X / self.s, Y / self.s, xp)

    def scaled(self, s):
        return _Scaled(self.base, self.s * s)

    @property
    def area(self):
        return self.base.area * self.s ** 2

    @property
    def frontal(self):
        return self.base.frontal * self.s


# --------------------------------------------------------------------------
# the superellipse family
# --------------------------------------------------------------------------
class Superellipse(_Shape):
    r"""``|x'/a|^p + |y'/b|^p <= 1`` rotated by ``theta`` (radians, CCW).

    Parameters
    ----------
    a, b : float
        Semi-axes along the shape's own x and y. With the flow along +x,
        ``b/a > 1`` is a *broadside* (bluff) body and ``b/a < 1`` a
        *streamlined* one.
    p : float
        Corner sharpness. ``p=2`` ellipse, ``p=1`` diamond, ``p -> inf``
        rectangle. ``p >= 8`` is visually a square at our resolutions.
    theta : float
        Rotation. ``theta = pi/4`` turns a square into a diamond.
    """

    def __init__(self, a=6.0, b=6.0, p=2.0, theta=0.0, center=(0.0, 0.0),
                 name=None):
        self.a, self.b, self.p, self.theta = float(a), float(b), float(p), float(theta)
        self.center = (float(center[0]), float(center[1]))
        self.name = name or f"se(a={a:.2f},b={b:.2f},p={p:g},th={theta:.2f})"

    # ------------------------------------------------------------ geometry
    @property
    def area(self):
        return 4.0 * self.a * self.b * _gamma_area_factor(self.p)

    @property
    def frontal(self):
        """Projected width perpendicular to the flow (along y), for theta=0.

        For a rotated shape we use the support function of the superellipse,
        evaluated numerically; for ``theta=0`` it reduces to ``2b``.
        """
        if abs(self.theta) < 1e-12:
            return 2.0 * self.b
        # support width along y: max over the boundary of |y|, done by sampling
        import numpy as np
        t = np.linspace(0, 2 * np.pi, 2001)
        ct, st = np.cos(t), np.sin(t)
        xs = self.a * np.sign(ct) * np.abs(ct) ** (2.0 / self.p)
        ys = self.b * np.sign(st) * np.abs(st) ** (2.0 / self.p)
        yr = xs * math.sin(self.theta) + ys * math.cos(self.theta)
        return float(yr.max() - yr.min())

    def scaled(self, s):
        return Superellipse(self.a * s, self.b * s, self.p, self.theta,
                            self.center, self.name)

    def with_area(self, area):
        """Same aspect ratio and sharpness, rescaled to a given area."""
        return self.scaled(math.sqrt(area / self.area))

    def with_frontal(self, width):
        """Same shape, rescaled so the projected width normal to the flow
        matches ``width``."""
        return self.scaled(width / self.frontal)

    # ----------------------------------------------------------------- SDF
    def phi(self, X, Y, xp):
        r"""Approximate signed distance.

        The level set function :math:`f = (|x/a|^p+|y/b|^p)^{1/p}-1` is *not* a
        distance: its gradient magnitude varies over the boundary, so a wall of
        the form ``tanh(f/w)`` would be thicker on the flat parts of a square
        than at its corners. Dividing by :math:`|\nabla f|` gives the standard
        first-order (Eikonal) correction :math:`\phi \simeq f/|\nabla f|`, which
        *is* a distance to first order in ``f`` — i.e. exactly where the wall
        lives. Every shape then gets a wall of the same physical thickness.
        """
        ct, st = math.cos(self.theta), math.sin(self.theta)
        xc, yc = X - self.center[0], Y - self.center[1]
        xr = ct * xc + st * yc
        yr = -st * xc + ct * yc

        p, a, b = self.p, self.a, self.b
        u = xp.abs(xr) / a
        v = xp.abs(yr) / b
        eps = 1e-12
        g = u ** p + v ** p
        g = xp.maximum(g, eps)
        f = g ** (1.0 / p) - 1.0

        # analytic gradient of f (in rotated frame; rotation is an isometry so
        # |grad| is unchanged)
        pref = g ** (1.0 / p - 1.0)
        dfdx = pref * (u ** (p - 1.0)) * xp.sign(xr) / a
        dfdy = pref * (v ** (p - 1.0)) * xp.sign(yr) / b
        gm = xp.sqrt(dfdx ** 2 + dfdy ** 2)
        # |grad f| -> 0 at the *centre*, where f/|grad f| would blow up, so the
        # inside is floored: the true distance to the boundary can never exceed
        # max(a, b), and a bounded SDF is what Morph needs to blend sanely.
        # The outside is left alone. Clipping it too would cap phi at a finite
        # value far from the body, so the wall potential would never decay to
        # zero — a small constant offset everywhere, and, worse, a domain with no
        # "unperturbed background" left for the diagnostics to measure against.
        gm = xp.maximum(gm, 1e-9)
        return xp.maximum(f / gm, -2.0 * max(a, b))


# --------------------------------------------------------------------------
# composites
# --------------------------------------------------------------------------
class Union(_Shape):
    """Union of shapes (``min`` of the SDFs). Use for obstacle arrays."""

    def __init__(self, *shapes, name=None):
        self.shapes = shapes
        self.name = name or "union(" + ",".join(s.name for s in shapes) + ")"

    def phi(self, X, Y, xp):
        out = self.shapes[0].phi(X, Y, xp)
        for s in self.shapes[1:]:
            out = xp.minimum(out, s.phi(X, Y, xp))
        return out


class Complement(_Shape):
    r"""Turn an obstacle into a **container**: :math:`\phi \to -\phi`.

    ``Superellipse`` puts the wall *inside* the curve (a body immersed in the
    fluid). Negating the SDF puts the wall *outside* it, so the fluid is trapped
    in the interior. That is the other half of the geometry question: a square
    *box*, a cigar-shaped *trap*, a channel — the confinement geometry of a
    BEC, rather than an obstacle in a flow.
    """

    def __init__(self, shape, name=None):
        self.shape = shape
        self.name = name or f"box({shape.name})"

    @property
    def area(self):
        return self.shape.area

    def phi(self, X, Y, xp):
        return -self.shape.phi(X, Y, xp)


class ConvexPolygon(_Shape):
    r"""Convex polygon as the intersection of half-planes,
    :math:`\phi = \max_i (\hat n_i\cdot\mathbf x - c_i)`.

    Exact inside and on the faces; slightly conservative in the corner wedges
    outside, which is irrelevant for a wall a healing length thick. Gives us
    genuinely **asymmetric** bodies (a triangle has a nose and a base), which
    the superellipse family — always fore–aft symmetric — cannot produce.
    """

    def __init__(self, verts, center=(0.0, 0.0), name="polygon"):
        import numpy as np
        v = np.asarray(verts, dtype=float)
        c = v.mean(axis=0)
        self.verts = v
        self.center = (float(center[0]), float(center[1]))
        self.name = name
        n, cst = [], []
        for i in range(len(v)):
            e = v[(i + 1) % len(v)] - v[i]
            ni = np.array([e[1], -e[0]])
            ni /= np.linalg.norm(ni)
            if ni @ (c - v[i]) > 0:                     # point outward
                ni = -ni
            n.append(ni)
            cst.append(ni @ v[i])
        self._n, self._c = np.asarray(n), np.asarray(cst)

    @property
    def area(self):
        import numpy as np
        v = self.verts
        x, y = v[:, 0], v[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    @property
    def frontal(self):
        return float(self.verts[:, 1].max() - self.verts[:, 1].min())

    def scaled(self, s):
        return ConvexPolygon(self.verts * s, self.center, self.name)

    def with_area(self, area):
        return self.scaled(math.sqrt(area / self.area))

    def with_frontal(self, width):
        return self.scaled(width / self.frontal)

    def phi(self, X, Y, xp):
        xc, yc = X - self.center[0], Y - self.center[1]
        out = None
        for (nx, ny), c in zip(self._n, self._c):
            d = nx * xc + ny * yc - c
            out = d if out is None else xp.maximum(out, d)
        return out


class Polygon(_Shape):
    r"""**Any** polygon, convex or not, from a list of vertices.

    :class:`ConvexPolygon` is the intersection of half-planes and therefore
    cannot represent a star, a cross, or an aerofoil. This one computes the true
    signed distance: the minimum distance to any edge, signed by a crossing-number
    test. That makes it the general-purpose escape hatch — give it an outline and
    it becomes an obstacle, with a correct wall, correct normals and a correct
    drag, like every other shape here.

    Vertices are in counter-clockwise or clockwise order, it does not matter.
    """

    def __init__(self, verts, center=(0.0, 0.0), name="polygon"):
        import numpy as np
        self.verts = np.asarray(verts, dtype=float)
        self.center = (float(center[0]), float(center[1]))
        self.name = name

    @property
    def area(self):
        import numpy as np
        x, y = self.verts[:, 0], self.verts[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    @property
    def frontal(self):
        return float(self.verts[:, 1].max() - self.verts[:, 1].min())

    def scaled(self, s):
        return Polygon(self.verts * s, self.center, self.name)

    def with_area(self, area):
        return self.scaled(math.sqrt(area / self.area))

    def with_frontal(self, width):
        return self.scaled(width / self.frontal)

    def rotated(self, theta):
        import numpy as np
        c, s = math.cos(theta), math.sin(theta)
        R = np.array([[c, -s], [s, c]])
        return Polygon(self.verts @ R.T, self.center, self.name)

    def phi(self, X, Y, xp):
        px, py = X - self.center[0], Y - self.center[1]
        v = self.verts
        M = len(v)
        d2 = None
        sign = xp.ones_like(px)
        for i in range(M):
            ax, ay = float(v[i, 0]), float(v[i, 1])
            bx, by = float(v[(i + 1) % M, 0]), float(v[(i + 1) % M, 1])
            ex, ey = bx - ax, by - ay
            wx, wy = px - ax, py - ay
            ee = ex * ex + ey * ey
            t = xp.clip((wx * ex + wy * ey) / (ee if ee > 0 else 1.0), 0.0, 1.0)
            qx, qy = wx - t * ex, wy - t * ey
            dd = qx * qx + qy * qy
            d2 = dd if d2 is None else xp.minimum(d2, dd)
            # crossing-number parity (Inigo Quilez's formulation)
            c1 = py >= ay
            c2 = py < by
            c3 = (ex * wy) > (ey * wx)
            flip = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
            sign = xp.where(flip, -sign, sign)
        return sign * xp.sqrt(d2)


# --------------------------------------------------------------------------
# outline generators — everything below returns a Polygon you can rescale
# --------------------------------------------------------------------------
def wall_depth(shape, dx=0.5, V0=40.0, width=1.0, extent=None):
    r"""Peak wall height the grid actually resolves for this shape.

    A body thinner than the wall width never reaches ``V0``: the two ``tanh``
    faces overlap and partially cancel. The barrier stays huge compared with
    ``mu = 1`` for anything reasonable, but a very thin aerofoil or a fine star
    tip can become semi-transparent, which would quietly change the physics.
    Check with this before trusting a slender shape.
    """
    import numpy as np
    if extent is None:
        extent = 1.5 * max(shape.frontal, 1.0)
    n = max(64, int(2 * extent / dx))
    X, Y = grid(n, dx, np, center=(0.5 * n * dx, 0.5 * n * dx))
    return float(shape.potential(X, Y, np, V0, width).max())


def star(points=5, inner=0.45, theta=0.0, center=(0.0, 0.0), name=None):
    """A ``points``-pointed star; ``inner`` is the inner/outer radius ratio.

    Many sharp corners at once — the extreme case of the corner argument in
    ``docs/geometry.md``, and a natural vortex-pinning geometry."""
    import numpy as np
    n = 2 * points
    ang = theta + np.pi / 2 + 2 * np.pi * np.arange(n) / n
    rad = np.where(np.arange(n) % 2 == 0, 1.0, inner)
    verts = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    return Polygon(verts, center, name or f"star{points}")


def cross(arm=1.0, width=0.34, theta=0.0, center=(0.0, 0.0), name="cross"):
    """A plus sign: two bars crossing. Re-entrant corners, and a body that is
    bluff and streamlined at the same time."""
    import numpy as np
    a, w = float(arm), float(width) / 2
    verts = np.array([[w, w], [a, w], [a, -w], [w, -w], [w, -a], [-w, -a],
                      [-w, -w], [-a, -w], [-a, w], [-w, w], [-w, a], [w, a]])
    p = Polygon(verts, center, name)
    return p.rotated(theta) if theta else p


def airfoil(thickness=0.12, camber=0.0, camber_pos=0.4, alpha=0.0, n=80,
            center=(0.0, 0.0), name="airfoil"):
    r"""A NACA 4-digit aerofoil at angle of attack ``alpha`` (radians).

    The point of having one: in a superfluid, **lift requires circulation, and
    circulation is quantized**. A classical wing generates lift continuously with
    angle of attack; this one can only do it in units of ``2 pi``, so the lift
    should climb in steps as ``alpha`` is increased — one step per extra vortex
    shed. That is a sharp, cheap prediction to test with ``GPE.drag`` extended to
    the transverse component.
    """
    import numpy as np
    t, m, p = float(thickness), float(camber), float(camber_pos)
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))                      # cosine clustering
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))
        th = np.arctan(dyc)
        xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
        xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    else:
        xu, yu, xl, yl = x, yt, x, -yt
    verts = np.concatenate([np.stack([xu, yu], 1),
                            np.stack([xl, yl], 1)[::-1][1:-1]])
    verts -= np.array([0.25, 0.0])                      # pivot at quarter chord
    return Polygon(verts, center, name).rotated(-alpha)


def slit(gap=0.3, height=1.0, thickness=0.2, center=(0.0, 0.0), name="slit"):
    """Two bars leaving a gap of width ``gap*height``: a **constriction**, not a
    body. In a channel this is the superfluid analogue of a Josephson junction —
    phase slips happen at the gap once the through-flow goes critical."""
    h, w, g = float(height) / 2, float(thickness) / 2, float(gap) * float(height) / 2
    top = Superellipse(a=w, b=(h - g) / 2, p=10.0, center=(center[0], center[1] + (h + g) / 2))
    bot = Superellipse(a=w, b=(h - g) / 2, p=10.0, center=(center[0], center[1] - (h + g) / 2))
    return Union(top, bot, name=name)


class Translated(_Shape):
    """``base`` moved to a new centre."""

    def __init__(self, base, center):
        self.base = base
        self.center = (float(center[0]), float(center[1]))
        self.name = base.name

    def phi(self, X, Y, xp):
        return self.base.phi(X - self.center[0], Y - self.center[1], xp)

    @property
    def area(self):
        return self.base.area

    @property
    def frontal(self):
        return self.base.frontal

    def scaled(self, s):
        return Translated(self.base.scaled(s), self.center)


class Difference(_Shape):
    r"""``A \ B``: the shape ``A`` with ``B`` punched out of it
    (``phi = max(phi_A, -phi_B)``). Use it for rings and hollow bodies."""

    def __init__(self, A, B, name=None):
        self.A, self.B = A, B
        self.name = name or f"({A.name} - {B.name})"

    def phi(self, X, Y, xp):
        return xp.maximum(self.A.phi(X, Y, xp), -self.B.phi(X, Y, xp))


def annulus(outer=1.0, ratio=0.55, center=(0.0, 0.0), name="annulus"):
    """A ring: an obstacle with a hole through it. The hole is a second channel,
    and it competes with the flow going around the outside."""
    return Difference(Superellipse(outer, outer, 2.0, center=center),
                      Superellipse(outer * ratio, outer * ratio, 2.0, center=center),
                      name=name)


def regular_polygon(nsides, R=1.0, theta=0.0, center=(0.0, 0.0), name=None):
    """Regular ``nsides``-gon of circumradius ``R``; ``theta`` puts vertex 0 at
    that angle (``theta=0`` -> a vertex pointing downstream, ``theta=pi`` -> the
    apex facing the incoming flow)."""
    import numpy as np
    t = theta + 2 * np.pi * np.arange(nsides) / nsides
    verts = np.stack([R * np.cos(t), R * np.sin(t)], axis=1)
    return ConvexPolygon(verts, center, name or f"{nsides}-gon")


class Morph(_Shape):
    r"""Linear interpolation of two SDFs: :math:`\phi_s = (1-s)\phi_A + s\phi_B`.

    SDF blending is the standard way to deform one shape continuously into
    another: the zero level set moves smoothly from A to B and the intermediate
    fields stay very nearly distance functions. ``s`` may be set at any time,
    which is how the solver drives a *shape quench*.
    """

    def __init__(self, A, B, s=0.0, name=None):
        self.A, self.B = A, B
        self.s = float(s)
        self.name = name or f"morph({A.name}->{B.name})"

    def phi(self, X, Y, xp):
        s = self.s
        if s <= 0.0:
            return self.A.phi(X, Y, xp)
        if s >= 1.0:
            return self.B.phi(X, Y, xp)
        return (1.0 - s) * self.A.phi(X, Y, xp) + s * self.B.phi(X, Y, xp)


# --------------------------------------------------------------------------
# the catalogue used by the scripts
# --------------------------------------------------------------------------
#: aspect = b/a  (>1 broadside to the flow), p = corner sharpness
SHAPES = {
    "disk":      dict(aspect=1.0, p=2.0,  theta=0.0),
    "square":    dict(aspect=1.0, p=10.0, theta=0.0),
    "diamond":   dict(aspect=1.0, p=10.0, theta=math.pi / 4),
    "cigar_h":   dict(aspect=1 / 3.0, p=2.0, theta=0.0),   # long axis ‖ flow
    "cigar_v":   dict(aspect=3.0, p=2.0,  theta=0.0),      # long axis ⊥ flow
    "bar_h":     dict(aspect=1 / 3.0, p=10.0, theta=0.0),
    "bar_v":     dict(aspect=3.0, p=10.0, theta=0.0),
    "rhombus":   dict(aspect=1.0, p=1.0,  theta=0.0),
}

#: fore–aft asymmetric bodies (not superellipses)
POLY_SHAPES = {
    "wedge_up":   dict(nsides=3, theta=math.pi),   # apex into the flow
    "wedge_down": dict(nsides=3, theta=0.0),       # flat face into the flow
    "pentagon":   dict(nsides=5, theta=math.pi),
    "hexagon":    dict(nsides=6, theta=0.0),
}

#: everything that needs a generator rather than a parameter dict
GEN_SHAPES = {
    "star5":       lambda: star(5, inner=0.45),
    "star8":       lambda: star(8, inner=0.55),
    "cross":       lambda: cross(arm=1.0, width=0.34),
    "cross45":     lambda: cross(arm=1.0, width=0.34, theta=math.pi / 4),
    "airfoil":     lambda: airfoil(thickness=0.14, alpha=0.0),
    "airfoil_aoa": lambda: airfoil(thickness=0.14, alpha=math.radians(12)),
    "annulus":     lambda: annulus(1.0, ratio=0.55),
    "slit":        lambda: slit(gap=0.30, height=2.0, thickness=0.35),
    "two_disks":   lambda: Union(Superellipse(1, 1, 2.0, center=(0.0, 1.35)),
                                 Superellipse(1, 1, 2.0, center=(0.0, -1.35)),
                                 name="two_disks"),
    "tandem":      lambda: Union(Superellipse(1, 1, 2.0, center=(-1.6, 0.0)),
                                 Superellipse(1, 1, 2.0, center=(1.6, 0.0)),
                                 name="tandem"),
}


def make_shape(name, area=None, frontal=None, center=(0.0, 0.0)):
    """Build a catalogue shape normalized to a given ``area`` *or* ``frontal``
    width. Exactly one of the two must be given."""
    if (area is None) == (frontal is None):
        raise ValueError("give exactly one of area= or frontal=")
    if name in GEN_SHAPES:
        s = GEN_SHAPES[name]()
        if center != (0.0, 0.0):
            s = Translated(s, center)
    elif name in POLY_SHAPES:
        spec = POLY_SHAPES[name]
        s = regular_polygon(spec["nsides"], R=1.0, theta=spec["theta"],
                            center=center, name=name)
    else:
        spec = SHAPES[name]
        s = Superellipse(a=1.0, b=spec["aspect"], p=spec["p"],
                         theta=spec["theta"], center=center, name=name)
    return s.with_area(area) if area is not None else s.with_frontal(frontal)


ALL_SHAPES = list(SHAPES) + list(POLY_SHAPES) + list(GEN_SHAPES)
