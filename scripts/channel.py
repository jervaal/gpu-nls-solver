#!/usr/bin/env python
r"""Flow past a row of obstacles in a **rectangular channel** — the quickest way
to look at several shapes at once.

Why a channel and not a square box
----------------------------------
In a square box the wake reaches the downstream edge while it is still being
formed, and whatever the sponge does to it is felt back at the obstacle. Making
the domain 4:1 gives the wake room to develop and leave. It also separates two
knobs that a square box ties together: the **streamwise length** (how much wake
you can see) and the **transverse width** (how much the walls squeeze the flow
around the body — the blockage, which raises the local speed and therefore
*lowers* `v_c`). Scan `--aspect` and you are studying wake development; scan
`--N` at fixed obstacle size and you are studying confinement.

Every shape in ``nlsf.geometry.ALL_SHAPES`` works here, and the shapes are run as
one batched simulation, so adding another costs almost nothing.

Examples
--------
    python scripts/channel.py --shapes disk star5 cross airfoil --v0 0.6
    python scripts/channel.py --shapes slit --v0 0.5 --aspect 6 --N 192
    python scripts/channel.py --list
"""
from __future__ import annotations

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nlsf import geometry as geo
from nlsf.gpe import GPE
from nlsf.vortex import detect_vortices


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", nargs="+",
                   default=["disk", "star5", "cross", "airfoil",
                            "airfoil_aoa", "annulus", "slit", "two_disks"])
    p.add_argument("--v0", type=float, default=0.6)
    p.add_argument("--radius", type=float, default=5.0,
                   help="reference disk radius; all shapes get its area")
    p.add_argument("--N", type=int, default=192, help="channel width in cells")
    p.add_argument("--aspect", type=float, default=4.0, help="length / width")
    p.add_argument("--dx", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--t-end", type=float, default=250.0)
    p.add_argument("--t-ramp", type=float, default=30.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--phase", action="store_true", help="plot the phase instead")
    p.add_argument("--out", default="out/channel/channel.png")
    p.add_argument("--list", action="store_true", help="list the catalogue and exit")
    args = p.parse_args()

    if args.list:
        print("available obstacle shapes:")
        for n in geo.ALL_SHAPES:
            s = geo.make_shape(n, area=np.pi * args.radius ** 2)
            print(f"  {n:12s}  frontal width {s.frontal:6.2f}")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ny, nx = args.N, int(round(args.N * args.aspect))
    area = np.pi * args.radius ** 2
    shapes = [geo.make_shape(n, area=area) for n in args.shapes]

    print(f"channel {nx*args.dx:g} x {ny*args.dx:g}  (grid {ny}x{nx}), "
          f"v0={args.v0:g}, {len(shapes)} shapes batched")
    sim = GPE(N=(ny, nx), dx=args.dx, dt=args.dt, v0=args.v0, shape=shapes,
              sponge_width=max(10, ny // 8), sponge_strength=1.0,
              device=args.device, v0_ramp=(0.0, args.t_ramp))
    print("device:", sim.device)
    print(f"ground state: max|rho-1| = {sim.relax(6000, dtau=0.05):.2e}")

    nsteps = int(args.t_end / args.dt)
    t0 = time.time()
    t, F = sim.run(nsteps, record_every=max(1, int(1.0 / args.dt)), progress=True)
    print(f"{nsteps} steps x {sim.B} slices in {time.time()-t0:.1f} s "
          f"({sim.B*nsteps/(time.time()-t0):.0f} slice-steps/s)")

    Fbar = F[len(F) // 2:].mean(axis=0)
    n = len(shapes)
    fig, axs = plt.subplots(n, 1, figsize=(13, 1.9 * n + 1.0), squeeze=False)
    for b, (name, sh, ax) in enumerate(zip(args.shapes, shapes, axs[:, 0])):
        img = sim.phase(b) if args.phase else sim.density(b)
        ax.imshow(img, origin="lower",
                  cmap="twilight" if args.phase else "viridis",
                  vmin=-np.pi if args.phase else 0.0,
                  vmax=np.pi if args.phase else 1.4,
                  interpolation="bilinear", aspect="equal")
        det = detect_vortices(sim.phase(b))
        V = sim.potential(b)
        if det.size:
            iy = np.clip(det[:, 0].astype(int), 0, ny - 1)
            ix = np.clip(det[:, 1].astype(int), 0, nx - 1)
            det = det[V[iy, ix] < 1.0]
        if len(det):
            ax.scatter(det[:, 1], det[:, 0], s=7, c=det[:, 2], cmap="coolwarm",
                       vmin=-1, vmax=1, linewidths=0)
        ax.set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.995, 0.06, f"F = {Fbar[b]:.2f}   D = {sh.frontal:.1f}   "
                             f"{len(det)} vortices",
                transform=ax.transAxes, ha="right", color="w", fontsize=8)
    fig.suptitle(rf"$|\Psi|^2$ in a {args.aspect:g}:1 channel, "
                 rf"$v_0={args.v0:g}$, equal area — flow to the right",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=125)
    plt.close(fig)

    print(f"\n{'shape':12s} {'frontal':>8s} {'drag':>9s} {'drag/width':>11s}")
    for name, sh, f in zip(args.shapes, shapes, Fbar):
        print(f"{name:12s} {sh.frontal:8.2f} {f:9.3f} {f/sh.frontal:11.3f}")
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
