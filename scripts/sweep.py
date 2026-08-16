#!/usr/bin/env python3
"""Sweep the flow speed v0 and fit the linear drag law <f_x> = slope*v + b.

Reproduces the central result of the report (Figure 4). On the GPU this whole
sweep runs in seconds.

Example
-------
    python scripts/sweep.py --device gpu --steps 800 \
        --velocities 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 \
        --plot out/drag_law.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nlsf import NLS2D, analysis


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--velocities", type=float, nargs="+",
                   default=[0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
    p.add_argument("--N", type=int, default=128)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--device", choices=["cpu", "gpu", "auto"], default="cpu")
    p.add_argument("--t-start", type=float, default=None,
                   help="transient cutoff for averaging (default: second half)")
    p.add_argument("--plot", default=None, help="save the drag-law figure here")
    args = p.parse_args()

    means, stds = [], []
    for v in args.velocities:
        sim = NLS2D(N=args.N, v0=v, radius=args.radius, device=args.device)
        t, f = sim.run(args.steps, record_every=2)
        m, sd = analysis.mean_drag(t, f, t_start=args.t_start)
        means.append(m); stds.append(sd)
        print(f"v0={v:<4}  <f>={m:.4f} +/- {sd:.4f}")

    fit = analysis.fit_drag_law(args.velocities, means)
    print(f"\nLinear fit:  <f> = {fit['slope']:.3f} v {fit['intercept']:+.3f}")
    print(f"critical velocity v_c = {fit['v_critical']:.3f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        v = np.asarray(args.velocities)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(v, means, yerr=stds, fmt="o", capsize=5, label="simulated")
        xx = np.linspace(v.min(), v.max(), 50)
        ax.plot(xx, fit["slope"] * xx + fit["intercept"], "--",
                label=f"fit: {fit['slope']:.2f} v {fit['intercept']:+.2f}")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("v0"); ax.set_ylabel(r"$\langle f_x\rangle$")
        ax.legend(); ax.grid(alpha=0.3)
        os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
        fig.tight_layout(); fig.savefig(args.plot, dpi=110)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
