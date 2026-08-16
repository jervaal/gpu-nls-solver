#!/usr/bin/env python
r"""Drag law and critical velocity **as a function of obstacle shape**.

The report answered "how does the drag on a *disk* depend on ``v0``". This
script answers "how does that answer depend on the *shape* of the obstacle" —
for the whole catalogue at once.

Protocol (the same for every shape, which is the point)
-------------------------------------------------------
1. Build every ``(shape, v0)`` pair as one slice of a batched simulation.
   10 shapes x 13 speeds = 130 independent 2D GPE runs in a single stream of
   FFTs. On an RTX 2060 that is ~80x faster than the same work done slice by
   slice on 8 CPU cores.
2. **Imaginary time at rest** to the exact ground state of each geometry. The
   old protocol started from ``Psi = 1`` with the obstacle and the flow both
   switched on at ``t = 0`` — a double quench that radiates a sound burst as
   large as the signal we are trying to measure.
3. **Accelerate the flow smoothly** from 0 to ``v0`` over ``--t-ramp``.
4. Average the drag over the second half of the run, once shedding is periodic.

Shapes are normalized to **equal displaced area** by default (``--normalize
area``), so every body removes the same amount of fluid and only its *form*
differs. ``--normalize frontal`` instead fixes the projected width normal to the
flow; the two normalizations answer different questions and are both meaningful
(see ``docs/geometry.md``).

Example
-------
    python scripts/shape_sweep.py --device gpu --t-end 400 --out out/shapes
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from nlsf import geometry as geo
from nlsf.gpe import GPE
from nlsf.vortex import detect_vortices


DEFAULT_SHAPES = ["disk", "square", "diamond", "cigar_h", "cigar_v",
                  "bar_h", "bar_v", "rhombus", "wedge_up", "wedge_down"]


def drag_slope(v, F, frac=0.5):
    """Slope of the linear drag law, fitted **well above** threshold.

    The report fitted a straight line through everything and read the critical
    velocity off as the x-intercept. That works when the drag switches on
    gradually; it does not work here, because with a well-prepared initial state
    the drag switches on almost as a *jump* — it is essentially zero below
    threshold and already several units above it. Extrapolating the
    high-velocity line back to zero then puts the intercept far below the real
    onset. So: the slope comes from the linear regime, and the critical velocity
    comes from where nucleation actually starts (:func:`critical_velocity`).
    """
    F = np.asarray(F, dtype=float)
    m = F > frac * F.max()
    if m.sum() < 2:
        return np.nan, np.nan
    k, b = np.polyfit(v[m], F[m], 1)
    return k, b


def critical_velocity(v, nvort, F=None, rel=0.05):
    """Onset of vortex nucleation.

    Primary criterion: the last speed at which **no** vortex is present and the
    first at which some are; ``v_c`` is placed midway, with half the bin as the
    uncertainty. This is the physical definition (Landau: superflow stays
    dissipationless until it can shed excitations) and it needs no fitting.

    If a shape never sheds in the scanned range the drag threshold is used as a
    fallback.
    """
    nvort = np.asarray(nvort)
    on = np.nonzero(nvort > 0)[0]
    if on.size and on[0] > 0:
        i = on[0]
        return 0.5 * (v[i] + v[i - 1]), 0.5 * (v[i] - v[i - 1])
    if F is not None:
        F = np.asarray(F, dtype=float)
        thr = rel * F.max()
        on = np.nonzero(F > thr)[0]
        if on.size and on[0] > 0:
            i = on[0]
            return 0.5 * (v[i] + v[i - 1]), 0.5 * (v[i] - v[i - 1])
    return np.nan, np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES)
    p.add_argument("--v0", nargs="+", type=float, default=None)
    p.add_argument("--nv", type=int, default=13)
    p.add_argument("--vmin", type=float, default=0.10)
    p.add_argument("--vmax", type=float, default=0.90)
    p.add_argument("--N", type=int, default=256,
                   help="transverse grid points (Ny); the channel width")
    p.add_argument("--aspect", type=float, default=1.0,
                   help="Nx/Ny. >1 gives a channel longer than it is wide, so "
                        "the wake can develop and leave without wrapping back "
                        "onto the obstacle")
    p.add_argument("--dx", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--radius", type=float, default=5.0,
                   help="reference disk radius; sets the common area/width")
    p.add_argument("--normalize", choices=["area", "frontal"], default="area")
    p.add_argument("--t-end", type=float, default=400.0)
    p.add_argument("--t-ramp", type=float, default=40.0)
    p.add_argument("--sponge", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="out/shapes")
    p.add_argument("--frames", type=int, default=0,
                   help="also dump N density snapshots per shape at v0=vmax")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    v0s = np.asarray(args.v0 if args.v0 else
                     np.linspace(args.vmin, args.vmax, args.nv), dtype=float)
    ns, nv = len(args.shapes), len(v0s)

    ref_area = np.pi * args.radius ** 2
    kw = ({"area": ref_area} if args.normalize == "area"
          else {"frontal": 2 * args.radius})
    shapes = [geo.make_shape(s, **kw) for s in args.shapes]

    # batch layout: slice index = i_shape * nv + i_v0
    batch_shapes = [shapes[i] for i in range(ns) for _ in range(nv)]
    batch_v0 = np.tile(v0s, ns)

    gy, gx = args.N, int(round(args.N * args.aspect))
    print(f"{ns} shapes x {nv} speeds = {ns*nv} batched runs, "
          f"grid={gy}x{gx}, dx={args.dx}, box {gx*args.dx:g} x {gy*args.dx:g}")
    for s, sh in zip(args.shapes, shapes):
        print(f"  {s:11s} area={sh.area:7.2f} frontal={sh.frontal:6.2f}")

    sim = GPE(N=(gy, gx), dx=args.dx, dt=args.dt, v0=batch_v0, shape=batch_shapes,
              sponge_width=args.sponge, sponge_strength=1.0,
              device=args.device, v0_ramp=(0.0, args.t_ramp))
    print("device:", sim.device)

    t0 = time.time()
    err = sim.relax(6000, dtau=0.05)
    print(f"ground state: max|rho-1| = {err:.2e}   ({time.time()-t0:.1f} s)")

    nsteps = int(args.t_end / args.dt)
    rec = max(1, int(0.5 / args.dt))

    # count vortices at several times and keep the maximum: a body just above
    # threshold can nucleate a pair and re-absorb it, so a single end-of-run
    # snapshot systematically over-estimates v_c.
    probe_at = {rec * int(f * nsteps / rec) for f in (0.55, 0.7, 0.85, 0.99)}
    nvort_max = np.zeros(ns * nv, dtype=int)

    def probe(step, s):
        if step not in probe_at:
            return
        for b in range(s.B):
            V, ph = s.potential(b), s.phase(b)
            d = detect_vortices(ph)
            if d.size:
                iy = np.clip(d[:, 0].astype(int), 0, s.ny - 1)
                ix = np.clip(d[:, 1].astype(int), 0, s.nx - 1)
                d = d[V[iy, ix] < 1.0]
            nvort_max[b] = max(nvort_max[b], len(d))

    t0 = time.time()
    t, F = sim.run(nsteps, record_every=rec, on_record=probe, progress=True)
    dt_run = time.time() - t0
    print(f"run: {nsteps} steps x {ns*nv} slices in {dt_run:.1f} s "
          f"({ns*nv*nsteps/dt_run:.0f} slice-steps/s)")

    # ---- time averages over the second half (shedding is periodic by then)
    half = t > 0.5 * args.t_end
    Fbar = F[half].mean(axis=0).reshape(ns, nv)
    Fstd = F[half].std(axis=0).reshape(ns, nv)

    # ---- vortices present at the end of the run
    nvort = np.zeros((ns, nv), dtype=int)
    for b in range(ns * nv):
        ph = sim.phase(b)
        V = sim.potential(b)
        d = detect_vortices(ph)
        if d.size:
            iy = np.clip(d[:, 0].astype(int), 0, sim.ny - 1)
            ix = np.clip(d[:, 1].astype(int), 0, sim.nx - 1)
            d = d[V[iy, ix] < 1.0]          # drop spurious ones inside the wall
        nvort.reshape(-1)[b] = max(len(d), nvort_max[b])

    # ---- fits
    results = {}
    print(f"\n{'shape':11s} {'frontal':>8s} {'b/a':>6s} {'slope':>8s} "
          f"{'v_c':>13s} {'v_c*(1+b/a)':>12s} {'F/width@0.9':>12s}")
    for i, name in enumerate(args.shapes):
        k, _b = drag_slope(v0s, Fbar[i])
        vc, dvc = critical_velocity(v0s, nvort[i], Fbar[i])
        sh = shapes[i]
        ratio = (sh.b / sh.a) if hasattr(sh, "b") else float("nan")
        amp = 1.0 + ratio
        results[name] = dict(slope=float(k), v_c=float(vc), v_c_err=float(dvc),
                             frontal=float(sh.frontal), area=float(sh.area),
                             aspect=float(ratio) if np.isfinite(ratio) else None,
                             drag=Fbar[i].tolist(), drag_std=Fstd[i].tolist(),
                             n_vortices=nvort[i].tolist())
        print(f"{name:11s} {sh.frontal:8.2f} {ratio:6.2f} {k:8.2f} "
              f"{vc:7.3f}+-{dvc:.3f} "
              f"{vc*amp if np.isfinite(amp) else float('nan'):12.3f} "
              f"{Fbar[i, -1]/sh.frontal:12.3f}")

    np.savez_compressed(os.path.join(args.out, "sweep.npz"),
                        v0=v0s, shapes=np.array(args.shapes), t=t,
                        drag=F.reshape(len(t), ns, nv), drag_mean=Fbar,
                        drag_std=Fstd, n_vortices=nvort,
                        frontal=np.array([s.frontal for s in shapes]),
                        area=np.array([s.area for s in shapes]))
    with open(os.path.join(args.out, "fits.json"), "w") as fh:
        json.dump({"config": vars(args), "results": results}, fh, indent=2)

    # ---- final density snapshots, one per shape at the top speed
    snaps = np.stack([sim.density(i * nv + (nv - 1)) for i in range(ns)])
    np.savez_compressed(os.path.join(args.out, "snapshots.npz"),
                        density=snaps, shapes=np.array(args.shapes),
                        v0=v0s[-1])
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
