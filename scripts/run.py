#!/usr/bin/env python3
"""Run a single NLS simulation and save the force signal (+ optional frames).

Examples
--------
CPU, quick run:
    python scripts/run.py --v0 0.75 --steps 400

On the RTX 2060 (GPU), larger grid, save every 10th frame as PNG:
    python scripts/run.py --device gpu --N 512 --v0 0.75 --steps 2000 \
        --record-every 10 --frames-dir out/frames

Stochastic (turbulent) initial condition:
    python scripts/run.py --ic stochastic --alpha 0.05 --v0 0.6 --steps 1000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nlsf import NLS2D


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, default=128, help="grid size (default 128)")
    p.add_argument("--dx", type=float, default=1.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--v0", type=float, default=0.5, help="flow speed")
    p.add_argument("--radius", type=float, default=5.0, help="obstacle radius a")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--cn-iters", type=int, default=6)
    p.add_argument("--device", choices=["cpu", "gpu", "auto"], default="cpu")
    p.add_argument("--dtype", choices=["float32", "float64"], default=None)
    p.add_argument("--ic", choices=["homogeneous", "stochastic"], default="homogeneous")
    p.add_argument("--alpha", type=float, default=0.1, help="stochastic IC filter width")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--record-every", type=int, default=5)
    p.add_argument("--frames-dir", default=None, help="save |Psi|^2 PNGs here")
    p.add_argument("--out-csv", default=None, help="save force signal CSV here")
    args = p.parse_args()

    ic_kwargs = dict(alpha=args.alpha, seed=args.seed) if args.ic == "stochastic" else None
    sim = NLS2D(N=args.N, dx=args.dx, dt=args.dt, v0=args.v0, radius=args.radius,
                cn_iters=args.cn_iters, device=args.device, dtype=args.dtype,
                ic_kind=args.ic, ic_kwargs=ic_kwargs)
    print(f"[nlsf] device={sim.device} dtype={sim.dtype} N={args.N} v0={args.v0}")

    saver = None
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def saver(step, s):
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(s.density(), cmap="plasma", vmin=0, vmax=1.5)
            ax.set_title(f"|Psi|^2  t={s.t:.2f}")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            fig.savefig(os.path.join(args.frames_dir, f"frame-{step:05d}.png"),
                        dpi=90, bbox_inches="tight")
            plt.close(fig)

    import time
    t0 = time.time()
    t, f = sim.run(args.steps, record_every=args.record_every, on_record=saver)
    dt_wall = time.time() - t0
    print(f"[nlsf] {args.steps} steps in {dt_wall:.1f}s "
          f"({1000*dt_wall/args.steps:.2f} ms/step)")

    out_csv = args.out_csv or f"NLS_v{args.v0}.csv"
    np.savetxt(out_csv, np.column_stack([t, f]), delimiter=",",
               header="time,force_x", comments="")
    print(f"[nlsf] wrote {out_csv}")


if __name__ == "__main__":
    main()
