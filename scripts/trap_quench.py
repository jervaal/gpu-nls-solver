#!/usr/bin/env python
r"""Change the geometry while the superfluid is **at rest**, and watch what it
does about it.

The question this answers
-------------------------
Take a superfluid sitting in its ground state inside a container of one shape,
then change the shape — fast or slow — and let it go. What is excited, how much
energy does the change cost, and how slowly must you do it for the fluid not to
notice?

Three area-preserving paths are available, and they excite different things:

``--route squeeze``
    aspect ratio ``b/a`` swept from one value to another at constant area:
    a horizontal cigar becomes a vertical one by being *squeezed*, passing
    through a disk. Excites the **quadrupole** mode.
``--route rotate``
    the same cigar rigidly rotated by 90°. Excites the **scissors** mode, whose
    frequency is the classic superfluid/normal-fluid discriminator.
``--route corners``
    a disk whose corner exponent ``p`` is swept 2 -> 10 at constant area:
    "a circle becomes a square". Excites high-multipole modes and, if done
    suddenly, sound from the four corners.

The quench rate ``tau`` is **batched**: the whole sudden-to-adiabatic scan is
one simulation. Everything else — the initial state, the box, the final
geometry — is identical across slices, so differences are attributable to the
rate alone.

What is measured
----------------
* ``E_exc(tau) = E(t_end) - E_gs(final geometry)`` — the work the deformation
  did on the fluid that it could not give back. This is the adiabaticity curve.
* The Nore-Abid-Brachet split of that energy into **sound** (compressible),
  **vortical** (incompressible) and quantum pressure — i.e. whether the quench
  merely rang the cloud or actually nucleated defects.
* The quadrupole ``Q`` and scissors ``S`` moments as functions of time, and the
  frequency of their oscillation.
* The number of quantized vortices left behind.

Example
-------
    python scripts/trap_quench.py --route squeeze --device gpu --out out/quench
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from nlsf import geometry as geo
from nlsf.gpe import GPE, aspect_ramp, rotation_ramp, corner_ramp
from nlsf.vortex import detect_vortices


def build_ramp(route, base, aspect_end, taus, t0):
    kw = dict(tau=taus, t0=t0, profile="tanh", container=True)
    if route == "squeeze":
        return aspect_ramp(base, aspect_end=aspect_end, **kw)
    if route == "rotate":
        return rotation_ramp(base, dtheta=math.pi / 2, **kw)
    if route == "corners":
        return corner_ramp(base, p_end=10.0, **kw)
    raise ValueError(route)


def dominant_frequency(t, y):
    """Peak of the power spectrum of ``y(t)`` with the mean removed."""
    y = np.asarray(y, dtype=float)
    y = y - y.mean()
    if len(y) < 8 or not np.any(y):
        return np.nan
    w = np.hanning(len(y))
    Y = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(len(y), d=float(t[1] - t[0]))
    Y[0] = 0.0
    return float(2.0 * np.pi * f[np.argmax(Y)])          # angular frequency


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--route", choices=["squeeze", "rotate", "corners"],
                   default="squeeze")
    p.add_argument("--taus", nargs="+", type=float,
                   default=[0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])
    p.add_argument("--aspect0", type=float, default=1 / 3.0)
    p.add_argument("--aspect1", type=float, default=3.0)
    p.add_argument("--trap-radius", type=float, default=12.0,
                   help="radius of the equal-area reference disk")
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--dx", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--t0", type=float, default=10.0)
    p.add_argument("--t-obs", type=float, default=300.0,
                   help="observation time after the slowest ramp finishes")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="out/quench")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    taus = np.asarray(args.taus, dtype=float)
    area = np.pi * args.trap_radius ** 2

    # initial geometry: an ellipse of the requested aspect ratio and area
    if args.route == "corners":
        base = geo.Superellipse(1.0, 1.0, 2.0).with_area(area)
    else:
        base = geo.Superellipse(1.0, args.aspect0, 2.0).with_area(area)
    ramp = build_ramp(args.route, base, args.aspect1, taus, args.t0)

    t_end = args.t0 + taus.max() + args.t_obs
    print(f"route={args.route}  taus={list(taus)}  t_end={t_end:g}")
    print(f"initial trap: a={base.a:.2f} b={base.b:.2f} area={base.area:.1f}")
    print(f"final   trap: {ramp.shape_fn(1.0).name} "
          f"a={ramp.shape_fn(1.0).a:.2f} b={ramp.shape_fn(1.0).b:.2f} "
          f"area={ramp.shape_fn(1.0).area:.1f}")

    sim = GPE(N=args.N, dx=args.dx, dt=args.dt, v0=0.0, ramp=ramp,
              device=args.device)
    print("device:", sim.device, " batch:", sim.B)

    t0 = time.time()
    sim.relax(8000, dtau=0.05)
    E_init = sim.energy()["total"].copy()
    m0 = sim.moments()
    print(f"initial ground state: E={E_init[0]:.4f}  Q={m0['quadrupole'][0]:+.4f} "
          f"({time.time()-t0:.1f} s)")

    # reference: ground state of the FINAL geometry, same box
    ref = GPE(N=args.N, dx=args.dx, dt=args.dt, v0=0.0,
              shape=geo.Complement(ramp.shape_fn(1.0)), device=args.device)
    ref.relax(8000, dtau=0.05)
    E_gs_final = float(ref.energy()["total"][0])
    Q_gs_final = float(ref.moments()["quadrupole"][0])
    print(f"final ground state:   E={E_gs_final:.4f}  Q={Q_gs_final:+.4f}")

    # ---------------------------------------------------------------- evolve
    nsteps = int(t_end / args.dt)
    rec = max(1, int(0.25 / args.dt))
    ts, Etot, Q, S, Ec, Ei, Eq = [], [], [], [], [], [], []

    def record(_step, s):
        ts.append(s.t)
        Etot.append(s.energy()["total"].copy())
        m = s.moments()
        Q.append(m["quadrupole"].copy())
        S.append(m["scissors"].copy())
        d = s.energy_decomposition()
        Ec.append(d["compressible"].copy())
        Ei.append(d["incompressible"].copy())
        Eq.append(d["quantum"].copy())

    t0 = time.time()
    sim.run(nsteps, record_every=rec, on_record=record, progress=True)
    dt_run = time.time() - t0
    print(f"run: {nsteps} steps x {sim.B} slices in {dt_run:.1f} s "
          f"({sim.B*nsteps/dt_run:.0f} slice-steps/s)")

    ts = np.asarray(ts)
    Etot, Q, S = np.asarray(Etot), np.asarray(Q), np.asarray(S)
    Ec, Ei, Eq = np.asarray(Ec), np.asarray(Ei), np.asarray(Eq)

    # ---- how much fluid was thrown over the wall?
    # The barrier is finite (V0 = 40 mu). A violent quench can give atoms enough
    # energy to escape the container, and the escaped halo sits at large |r|, so
    # it contaminates <x^2> and <y^2> far more than its weight suggests. Without
    # this number the quadrupole of a sudden quench is not interpretable.
    Vfin = sim.potential(0)
    inside = Vfin < 1.0
    spilled = []
    for b in range(sim.B):
        d = sim.density(b)
        spilled.append(1.0 - d[inside].sum() / d.sum())

    # ---- vortices left behind
    nvort = []
    for b in range(sim.B):
        V, ph = sim.potential(b), sim.phase(b)
        d = detect_vortices(ph)
        if d.size:
            iy = np.clip(d[:, 0].astype(int), 0, args.N - 1)
            ix = np.clip(d[:, 1].astype(int), 0, args.N - 1)
            d = d[V[iy, ix] < 1.0]
        nvort.append(len(d))

    # ---- summary, measured only after every ramp has finished
    post = ts > args.t0 + taus.max() + 1.0
    E_exc = Etot[post].mean(axis=0) - E_gs_final
    E_cons = Etot[post].std(axis=0) / np.abs(Etot[post].mean(axis=0))

    print(f"\n{'tau':>7s} {'E_exc':>10s} {'E_exc/E_gs':>11s} {'sound%':>7s} "
          f"{'vortical%':>10s} {'Q_end':>7s} {'spilled%':>9s} {'#vort':>6s} "
          f"{'dE/E':>9s}")
    rows = {}
    for b, tau in enumerate(taus):
        tot = Ec[post, b].mean() + Ei[post, b].mean() + Eq[post, b].mean()
        wq = dominant_frequency(ts[post], Q[post, b])
        ws = dominant_frequency(ts[post], S[post, b])
        rows[f"{tau:g}"] = dict(
            E_exc=float(E_exc[b]), E_exc_rel=float(E_exc[b] / E_gs_final),
            sound_frac=float(Ec[post, b].mean() / tot),
            vortical_frac=float(Ei[post, b].mean() / tot),
            omega_Q=wq, omega_S=ws, n_vortices=int(nvort[b]),
            Q_end=float(Q[-1, b]), S_end=float(S[-1, b]),
            spilled=float(spilled[b]), energy_drift=float(E_cons[b]))
        print(f"{tau:7g} {E_exc[b]:10.3f} {E_exc[b]/E_gs_final:11.4f} "
              f"{100*Ec[post,b].mean()/tot:7.1f} {100*Ei[post,b].mean()/tot:10.1f} "
              f"{Q[-1,b]:+7.3f} {100*spilled[b]:9.2f} {nvort[b]:6d} "
              f"{E_cons[b]:9.2e}")

    np.savez_compressed(os.path.join(args.out, f"quench_{args.route}.npz"),
                        t=ts, tau=taus, E=Etot, Q=Q, S=S, Ec=Ec, Ei=Ei, Eq=Eq,
                        E_gs_final=E_gs_final, E_init=E_init,
                        n_vortices=np.asarray(nvort),
                        spilled=np.asarray(spilled),
                        Q_gs_final=Q_gs_final,
                        density=np.stack([sim.density(b) for b in range(sim.B)]),
                        density_gs=ref.density(0))
    with open(os.path.join(args.out, f"quench_{args.route}.json"), "w") as fh:
        json.dump({"config": vars(args), "E_gs_final": E_gs_final,
                   "results": rows}, fh, indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
