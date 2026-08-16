#!/usr/bin/env python
r"""Make an animated GIF of a run — the quickest way to actually *see* what the
solver is doing.

Two things to watch:

``--mode flow``
    a superfluid flowing past an obstacle of your choice. Below ``v_c`` the
    picture is boring on purpose (that *is* the physics: dissipationless flow);
    above it, vortices peel off the body and drift downstream.

``--mode quench``
    the fluid at rest in a container whose shape changes at a rate you pick.
    Run it twice, once with ``--tau 0`` and once with ``--tau 80``, and put the
    two side by side: the first shreds the cloud, the second carries it.

Examples
--------
    python scripts/animate.py --shape cigar_v --v0 0.6 --out out/anim/cigar_v.gif
    python scripts/animate.py --mode quench --route squeeze --tau 0 \
           --out out/anim/quench_sudden.gif
"""
from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from nlsf import geometry as geo
from nlsf.gpe import GPE, aspect_ramp, rotation_ramp, corner_ramp
from nlsf.vortex import detect_vortices


def _grid(args):
    return (args.N, int(round(args.N * args.aspect)))


def build(args):
    """Return ``(sim, title)`` for the chosen mode."""
    if args.mode == "flow":
        shape = geo.make_shape(args.shape, area=np.pi * args.radius ** 2)
        sim = GPE(N=_grid(args), dx=args.dx, dt=args.dt, v0=args.v0, shape=shape,
                  sponge_width=max(8, args.N // 8), sponge_strength=1.0,
                  device=args.device, v0_ramp=(0.0, args.t_ramp))
        print("relaxing to the ground state ...")
        print(f"  max|rho-1| = {sim.relax(6000, dtau=0.05):.2e}")
        return sim, f"{args.shape},  v0 = {args.v0:g}"

    base = (geo.Superellipse(1.0, 1.0, 2.0) if args.route == "corners"
            else geo.Superellipse(1.0, 1 / 3.0, 2.0))
    base = base.with_area(np.pi * args.trap_radius ** 2)
    kw = dict(tau=args.tau, t0=args.t_ramp, profile="tanh", container=True)
    ramp = {"squeeze": lambda: aspect_ramp(base, aspect_end=3.0, **kw),
            "rotate": lambda: rotation_ramp(base, dtheta=math.pi / 2, **kw),
            "corners": lambda: corner_ramp(base, p_end=10.0, **kw)}[args.route]()
    sim = GPE(N=_grid(args), dx=args.dx, dt=args.dt, v0=0.0, ramp=ramp,
              device=args.device)
    print("relaxing to the ground state ...")
    print(f"  max|rho-1| = {sim.relax(8000, dtau=0.05):.2e}")
    return sim, f"{args.route} quench,  tau = {args.tau:g}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["flow", "quench"], default="flow")
    p.add_argument("--shape", default="disk", choices=geo.ALL_SHAPES)
    p.add_argument("--v0", type=float, default=0.6)
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--route", choices=["squeeze", "rotate", "corners"],
                   default="squeeze")
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--trap-radius", type=float, default=12.0)
    p.add_argument("--N", type=int, default=256,
                   help="transverse grid points (Ny)")
    p.add_argument("--aspect", type=float, default=1.0,
                   help="Nx/Ny: 4 gives a channel four times longer than wide")
    p.add_argument("--dx", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--t-ramp", type=float, default=20.0)
    p.add_argument("--t-end", type=float, default=250.0)
    p.add_argument("--frames", type=int, default=140)
    p.add_argument("--seconds", type=float, default=None,
                   help="wall-clock length of the clip; overrides --frames. "
                        "The simulated time (--t-end) is unchanged: a longer "
                        "clip samples the same run more finely, it does not "
                        "slow the physics down")
    p.add_argument("--fps", type=int, default=18)
    p.add_argument("--dpi", type=int, default=85,
                   help="output resolution; GIF size scales as dpi^2")
    p.add_argument("--phase", action="store_true",
                   help="show the phase next to the density")
    p.add_argument("--vortices", action="store_true",
                   help="mark detected vortices (+1 red, -1 blue)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="out/anim/run.gif")
    args = p.parse_args()
    if args.seconds is not None:
        args.frames = max(2, int(round(args.seconds * args.fps)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    sim, title = build(args)
    print("device:", sim.device)

    nsteps = int(args.t_end / args.dt)
    every = max(1, nsteps // args.frames)

    ncol = 2 if args.phase else 1
    ar = sim.nx / sim.ny
    fig, axs = plt.subplots(ncol, 1, figsize=(5.2 * ar + 1.2, 5.2 * ncol + 0.8)) \
        if ar > 1.6 else plt.subplots(1, ncol, figsize=(5.6 * ncol, 5.9))
    axs = np.atleast_1d(axs)
    im0 = axs[0].imshow(sim.density(0), origin="lower", cmap="viridis",
                        vmin=0.0, vmax=1.4, interpolation="bilinear")
    axs[0].set_title(r"$|\Psi|^2$")
    scat = axs[0].scatter([], [], s=14, c=[], cmap="coolwarm", vmin=-1, vmax=1)
    if args.phase:
        im1 = axs[1].imshow(sim.phase(0), origin="lower", cmap="twilight",
                            vmin=-np.pi, vmax=np.pi, interpolation="bilinear")
        axs[1].set_title(r"$\arg\Psi$")
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    sup = fig.suptitle("")
    fig.tight_layout()

    def update(_frame):
        for _ in range(every):
            sim.step()
        d = sim.density(0)
        im0.set_data(d)
        if args.phase:
            im1.set_data(sim.phase(0))
        if args.vortices:
            det = detect_vortices(sim.phase(0))
            V = sim.potential(0)
            if det.size:
                iy = np.clip(det[:, 0].astype(int), 0, sim.ny - 1)
                ix = np.clip(det[:, 1].astype(int), 0, sim.nx - 1)
                det = det[V[iy, ix] < 1.0]
            if len(det):
                scat.set_offsets(np.c_[det[:, 1], det[:, 0]])
                scat.set_array(det[:, 2])
            else:
                scat.set_offsets(np.empty((0, 2)))
                scat.set_array(np.empty(0))
        extra = ""
        if args.mode == "flow":
            extra = f"   v = {sim.v0_now()[0]:.2f}"
        sup.set_text(f"{title}    t = {sim.t:6.1f}{extra}")
        return [im0]

    print(f"rendering {args.frames} frames ({every} steps each) "
          f"-> {args.frames/args.fps:.1f} s at {args.fps} fps ...")
    anim = FuncAnimation(fig, update, frames=args.frames, blit=False)
    if args.out.endswith(".mp4"):
        from matplotlib.animation import FFMpegWriter
        anim.save(args.out, writer=FFMpegWriter(fps=args.fps, bitrate=2400),
                  dpi=args.dpi)
    else:
        anim.save(args.out, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
