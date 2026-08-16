"""Tests for the geometry layer and the batched GPE engine."""
import math

import numpy as np
import pytest

from nlsf import geometry as geo
from nlsf.gpe import GPE, ShapeRamp, aspect_ramp, rotation_ramp, corner_ramp


# --------------------------------------------------------------------- shapes
def test_superellipse_area_formula_matches_pixel_count():
    # dx must be small: pixel counting carries an O(perimeter * dx) error, which
    # for the sharp p=1 rhombus is several percent at dx=0.25.
    dx = 0.1
    X, Y = geo.grid(512, dx, np)
    for p, aspect in [(2.0, 1.0), (2.0, 3.0), (10.0, 1.0), (1.0, 1.0)]:
        s = geo.Superellipse(a=8.0, b=8.0 * aspect, p=p)
        measured = (s.phi(X, Y, np) <= 0).sum() * dx ** 2
        assert measured == pytest.approx(s.area, rel=0.02)


def test_normalization_fixes_area_or_frontal_width():
    for name in geo.ALL_SHAPES:
        a = geo.make_shape(name, area=100.0)
        assert a.area == pytest.approx(100.0, rel=1e-9)
        f = geo.make_shape(name, frontal=10.0)
        assert f.frontal == pytest.approx(10.0, rel=1e-6)


def test_sdf_is_a_distance_near_the_boundary():
    """|grad phi| = 1 is what makes the wall equally thick for every shape."""
    X, Y = geo.grid(400, 0.1, np)
    for name in ["disk", "square", "cigar_v", "rhombus"]:
        s = geo.make_shape(name, area=200.0)
        phi = s.phi(X, Y, np)
        gy, gx = np.gradient(phi, 0.1)
        band = np.abs(phi) < 1.0
        g = np.sqrt(gx[band] ** 2 + gy[band] ** 2)
        assert np.median(g) == pytest.approx(1.0, abs=0.06)


def test_numeric_measurement_agrees_with_the_analytic_area():
    """Composites are sized by measuring them on a grid; check that estimator
    against shapes whose area is known in closed form."""
    for s, truth in [(geo.Superellipse(1.0, 1.0, 2.0), math.pi),
                     (geo.Superellipse(1.5, 0.5, 2.0), math.pi * 0.75),
                     (geo.star(5, inner=0.45), None)]:
        measured, _ = s.measure()
        ref = truth if truth is not None else s.area
        assert measured == pytest.approx(ref, rel=0.01)


def test_measurement_window_grows_to_fit_the_shape():
    """A shape larger than the default window must not be silently clipped."""
    two = geo.Union(geo.Superellipse(1, 1, 2.0, center=(-4.0, 0.0)),
                    geo.Superellipse(1, 1, 2.0, center=(4.0, 0.0)))
    assert two.area == pytest.approx(2 * math.pi, rel=0.02)
    assert two.frontal == pytest.approx(2.0, rel=0.02)


def test_general_polygon_handles_non_convex_outlines():
    """A star is not an intersection of half-planes; ConvexPolygon cannot do it
    and Polygon must."""
    st = geo.star(5, inner=0.4)
    X, Y = geo.grid(400, 0.02, np)          # +-4 box, star of radius 1
    phi = st.phi(X, Y, np)
    # a point in a notch between two arms is OUTSIDE, at radius > inner radius
    ang = math.pi / 2 + math.pi / 5          # halfway between two points
    r = 0.7
    ix = int(round((r * math.cos(ang) + 4.0) / 0.02))
    iy = int(round((r * math.sin(ang) + 4.0) / 0.02))
    assert phi[iy, ix] > 0
    assert phi[200, 200] < 0                 # centre is inside
    gy, gx = np.gradient(phi, 0.02)
    band = np.abs(phi) < 0.15
    assert np.median(np.sqrt(gx[band] ** 2 + gy[band] ** 2)) == pytest.approx(1.0, abs=0.1)


def test_every_catalogue_shape_builds_and_normalizes():
    for name in geo.ALL_SHAPES:
        s = geo.make_shape(name, area=120.0)
        assert s.area == pytest.approx(120.0, rel=1e-6)
        assert s.frontal > 0
        X, Y = geo.grid(96, 0.5, np)
        V = s.potential(X, Y, np, 40.0, 1.0)
        assert np.isfinite(V).all()
        # A body thinner than the wall never reaches the full wall height: the
        # two tanh faces overlap. That is real (the airfoil tops out at ~38.5 of
        # 40 here) and harmless while the barrier still dwarfs mu = 1, but a much
        # thinner body would become semi-transparent. geo.wall_depth() reports it.
        assert V.max() > 0.5 * 40.0


def test_rectangular_domain_matches_a_square_one_locally():
    """A wider box must not change the physics near the obstacle."""
    disk = geo.make_shape("disk", area=50.0)
    a = GPE(N=96, dx=0.5, dt=0.02, v0=0.0, shape=disk, device="cpu")
    b = GPE(N=(96, 192), dx=0.5, dt=0.02, v0=0.0, shape=disk, device="cpu")
    assert b.psi.shape == (1, 96, 192)
    assert b.Lx == 2 * b.Ly
    a.relax(3000, dtau=0.05)
    b.relax(3000, dtau=0.05)
    da, db = a.density(0), b.density(0)
    # compare a 32x32 patch centred on the obstacle
    pa = da[32:64, 32:64]
    pb = db[32:64, 80:112]
    assert np.abs(pa - pb).max() < 5e-3


def test_complement_flips_inside_and_outside():
    X, Y = geo.grid(64, 0.5, np)
    disk = geo.make_shape("disk", area=100.0)
    box = geo.Complement(disk)
    assert np.all(box.phi(X, Y, np) == -disk.phi(X, Y, np))
    V = box.potential(X, Y, np, 40.0, 1.0)
    assert V[32, 32] < 1e-6           # fluid lives at the centre now
    assert V[0, 0] > 39.0             # wall at the outside


# ------------------------------------------------------------------- dynamics
def test_split_step_conserves_norm_exactly():
    sim = GPE(N=64, dx=0.5, dt=0.02, v0=0.0, shape=None, device="cpu")
    sim.seed_noise(amplitude=0.05, seed=3)
    n0 = sim.particle_number()
    sim.run(200, record_every=0)
    assert sim.particle_number() == pytest.approx(n0, rel=1e-12)


def test_energy_is_conserved_in_a_closed_box():
    sim = GPE(N=64, dx=0.5, dt=0.01, v0=0.0,
              shape=geo.make_shape("disk", area=50.0), device="cpu")
    sim.seed_noise(amplitude=0.05, seed=5)
    e0 = sim.energy()["total"][0]
    sim.run(400, record_every=0)
    assert sim.energy()["total"][0] == pytest.approx(e0, rel=2e-4)


def test_imaginary_time_reaches_the_uniform_background():
    """The annealing schedule must kill the O(dtau) splitting bias."""
    sim = GPE(N=64, dx=0.5, dt=0.02, v0=0.0,
              shape=geo.make_shape("disk", area=50.0), device="cpu")
    err = sim.relax(4000, dtau=0.05)
    assert err < 2e-3
    # and the relaxed state is genuinely stationary under real-time evolution
    e0 = sim.energy()["total"][0]
    sim.run(300, record_every=0)
    assert sim.energy()["total"][0] == pytest.approx(e0, rel=1e-5)


def test_batch_slices_are_independent():
    """A batched run must equal the same runs done one at a time."""
    shapes = [geo.make_shape("disk", area=50.0),
              geo.make_shape("square", area=50.0)]
    v0 = np.array([0.3, 0.7])
    b = GPE(N=64, dx=0.5, dt=0.02, v0=v0, shape=shapes, device="cpu")
    b.run(150, record_every=0)
    for i in range(2):
        s = GPE(N=64, dx=0.5, dt=0.02, v0=v0[i], shape=shapes[i], device="cpu")
        s.run(150, record_every=0)
        assert np.allclose(b.density(i), s.density(0), atol=1e-10)


def test_drag_points_along_the_flow_and_grows_with_speed():
    disk = geo.make_shape("disk", area=80.0)
    v0 = np.array([0.15, 0.85])
    sim = GPE(N=128, dx=0.5, dt=0.02, v0=v0, shape=disk, sponge_width=20,
              sponge_strength=1.0, device="cpu", v0_ramp=(0.0, 20.0))
    sim.relax(3000, dtau=0.05)
    t, F = sim.run(3000, record_every=25)
    Fbar = F[len(F) // 2:].mean(axis=0)
    assert Fbar[1] > 0                      # drag along +x, the flow direction
    assert Fbar[1] > 5 * abs(Fbar[0])       # switched on above v_c only


# ---------------------------------------------------------------------- ramps
def test_area_preserving_ramps_really_preserve_area():
    base = geo.Superellipse(1.0, 1 / 3.0, 2.0).with_area(300.0)
    for r in (aspect_ramp(base, aspect_end=3.0, tau=1.0),
              rotation_ramp(base, dtheta=math.pi / 2, tau=1.0),
              corner_ramp(base, p_end=10.0, tau=1.0)):
        for s in np.linspace(0, 1, 9):
            assert r.shape_fn(s).area == pytest.approx(300.0, rel=1e-9)


def test_rotation_ramp_actually_rotates():
    base = geo.Superellipse(1.0, 1 / 3.0, 2.0).with_area(300.0)
    r = rotation_ramp(base, dtheta=math.pi / 2, tau=1.0)
    end = r.shape_fn(1.0)
    assert end.theta == pytest.approx(math.pi / 2)
    assert end.frontal == pytest.approx(2 * base.a, rel=1e-6)


def test_ramp_schedule_is_batched_and_monotone():
    r = ShapeRamp(geo.make_shape("disk", area=50.0),
                  geo.make_shape("square", area=50.0),
                  tau=np.array([0.0, 5.0, 20.0]), t0=2.0)
    assert np.allclose(r.s(0.0), 0.0)
    assert np.allclose(r.s(2.0), 0.0)
    s_mid = r.s(7.0)
    assert s_mid[0] == 1.0                      # tau=0 is a sudden quench
    assert 0.0 < s_mid[1] < 1.0001
    assert s_mid[1] > s_mid[2]                  # slower ramp lags behind
    assert np.allclose(r.s(1000.0), 1.0)


def test_adiabatic_ramp_costs_less_energy_than_a_sudden_one():
    base = geo.Superellipse(1.0, 1 / 3.0, 2.0).with_area(120.0)
    taus = np.array([0.0, 60.0])
    r = aspect_ramp(base, aspect_end=3.0, tau=taus, t0=2.0, container=True)
    sim = GPE(N=96, dx=0.5, dt=0.02, v0=0.0, ramp=r, device="cpu")
    sim.relax(4000, dtau=0.05)
    e0 = sim.energy()["total"][0]
    sim.run(int(90 / 0.02), record_every=0)
    e = sim.energy()["total"]
    assert e[1] - e0 < e[0] - e0                # slow costs less than sudden
    assert e[0] - e0 > 0                        # a quench always does work


def test_quench_energy_splits_into_sound_and_vortices():
    base = geo.Superellipse(1.0, 1 / 3.0, 2.0).with_area(120.0)
    r = aspect_ramp(base, aspect_end=3.0, tau=0.0, t0=1.0, container=True)
    sim = GPE(N=96, dx=0.5, dt=0.02, v0=0.0, ramp=r, device="cpu")
    sim.relax(4000, dtau=0.05)
    d0 = sim.energy_decomposition()
    sim.run(int(60 / 0.02), record_every=0)
    d1 = sim.energy_decomposition()
    assert d1["compressible"][0] > d0["compressible"][0]     # sound radiated
    assert all(np.isfinite(v).all() for v in d1.values())


def test_moments_detect_the_two_deformation_channels():
    base = geo.Superellipse(1.0, 1 / 3.0, 2.0).with_area(200.0)
    sq = GPE(N=96, dx=0.5, dt=0.02, v0=0.0, device="cpu",
             ramp=aspect_ramp(base, 3.0, tau=0.0, t0=1.0, container=True))
    sq.relax(3000, dtau=0.05)
    m = sq.moments()
    assert m["quadrupole"][0] > 0.5          # elongated along the flow axis
    assert abs(m["scissors"][0]) < 1e-6      # and not tilted

    rot = GPE(N=96, dx=0.5, dt=0.02, v0=0.0, device="cpu",
              ramp=rotation_ramp(base, math.pi / 4, tau=0.0, t0=1.0,
                                 container=True))
    rot.relax(3000, dtau=0.05)
    rot.run(400, record_every=0)
    assert abs(rot.moments()["scissors"][0]) > 1e-3   # tilt was excited
