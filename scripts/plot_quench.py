#!/usr/bin/env python
"""Figures for the geometry-quench study.

    python scripts/plot_quench.py --dir out/quench --out docs/assets
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="out/quench")
    p.add_argument("--routes", nargs="+", default=["squeeze", "rotate", "corners"])
    p.add_argument("--out", default="docs/assets")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {}
    for r in args.routes:
        f = os.path.join(args.dir, f"quench_{r}.npz")
        if os.path.exists(f):
            data[r] = np.load(f, allow_pickle=True)
    if not data:
        raise SystemExit(f"no quench_*.npz in {args.dir}")

    # ---------------------------------------------------- adiabaticity curves
    fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.4))
    for r, d in data.items():
        tau, E, t = d["tau"], d["E"], d["t"]
        post = t > tau.max() + 1.0
        Eexc = E[post].mean(axis=0) - float(d["E_gs_final"])
        rel = Eexc / float(d["E_gs_final"])
        x = np.where(tau > 0, tau, 0.4)          # put the sudden point on a log axis
        axs[0].plot(x, rel, "o-", label=r)
        axs[1].plot(x, d["n_vortices"], "o-", label=r)
        if "spilled" in d:
            axs[2].plot(x, 100 * d["spilled"], "o-", label=r)
        # how well did the cloud follow the trap?
        Qg = float(d["Q_gs_final"]) if "Q_gs_final" in d else np.nan
        axs[3].plot(x, d["Q"][-1] , "o-", label=r)
        if np.isfinite(Qg):
            axs[3].axhline(Qg, color="k", ls=":", lw=0.8)
    for a, ttl, yl in zip(
            axs,
            ["energy injected by the quench", "vortices left behind",
             "fluid thrown over the wall", "did the cloud follow the trap?"],
            [r"$E_{\rm exc}/E_{\rm gs}$", "number of vortices",
             "% of atoms outside the trap",
             r"final quadrupole $Q$   (dotted = ground state)"]):
        a.set_xscale("log"); a.set_xlabel(r"ramp time $\tau$  (0.4 = sudden)")
        a.set_ylabel(yl); a.set_title(ttl); a.grid(alpha=0.3); a.legend(fontsize=8)
    axs[0].set_yscale("log")
    fig.suptitle("area-preserving geometry quench of a superfluid at rest",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "quench_adiabaticity.png"), dpi=130)
    plt.close(fig)

    # --------------------------------------------------- mode traces + fields
    for r, d in data.items():
        t, tau = d["t"], d["tau"]
        fig = plt.figure(figsize=(13, 6.5))
        gs = fig.add_gridspec(2, 4)
        ax0 = fig.add_subplot(gs[0, :2]); ax1 = fig.add_subplot(gs[1, :2])
        key = "S" if r == "rotate" else "Q"
        lbl = ("scissors  " + r"$2\langle xy\rangle/\langle r^2\rangle$"
               if r == "rotate" else
               "quadrupole  " + r"$(\langle x^2\rangle-\langle y^2\rangle)/\langle r^2\rangle$")
        for b in (0, len(tau) // 2, len(tau) - 1):
            ax0.plot(t, d[key][:, b], lw=1.0, label=fr"$\tau={tau[b]:g}$")
            ax1.plot(t, d["E"][:, b] - float(d["E_gs_final"]), lw=1.0)
        ax0.set_ylabel(lbl); ax0.legend(fontsize=8); ax0.grid(alpha=0.3)
        ax0.set_title(f"route: {r}")
        ax1.set_xlabel("t"); ax1.set_ylabel(r"$E-E_{\rm gs}$")
        ax1.grid(alpha=0.3); ax1.set_yscale("symlog")

        dens = d["density"]
        for j, b in enumerate([0, len(tau) - 1]):
            for i, (img, ttl) in enumerate([
                    (dens[b], fr"final $|\Psi|^2$, $\tau={tau[b]:g}$"),
                    (d["density_gs"], "ground state of the final trap")]):
                if j == 1 and i == 1:
                    continue
                ax = fig.add_subplot(gs[j, 2 + i])
                ax.imshow(img, origin="lower", cmap="viridis", vmin=0, vmax=1.4)
                ax.set_title(ttl, fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"quench_{r}.png"), dpi=130)
        plt.close(fig)

    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()
