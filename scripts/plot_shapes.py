#!/usr/bin/env python
"""Figures for the geometry study: shape gallery, drag laws, the critical-speed
scaling test, and the final wake snapshots.

    python scripts/plot_shapes.py --sweep out/shapes_area --out docs/assets
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nlsf import geometry as geo


def fig_gallery(names, radius, path, normalize="area"):
    """The catalogue itself: the soft wall each shape presents to the flow."""
    X, Y = geo.grid(200, 0.5, np)
    kw = ({"area": np.pi * radius ** 2} if normalize == "area"
          else {"frontal": 2 * radius})
    n = len(names)
    ncol = min(6, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.5 * nrow))
    for ax, name in zip(np.atleast_1d(axs).ravel(), names):
        s = geo.make_shape(name, **kw)
        V = s.potential(X, Y, np, 40.0, 1.0)
        ax.imshow(V, origin="lower", cmap="magma", extent=[-50, 50, -50, 50])
        ax.contour(X, Y, s.phi(X, Y, np), levels=[0.0], colors="cyan",
                   linewidths=1.0)
        ax.set_title(f"{name}\nfrontal={s.frontal:.1f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.atleast_1d(axs).ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"obstacle catalogue, equal {normalize}  "
                 r"($\rightarrow$ flow along +x)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_drag(d, fits, path):
    v0, names, Fbar = d["v0"], list(d["shapes"]), d["drag_mean"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(names):
        c = cmap(i % 10)
        axs[0].plot(v0, Fbar[i], "o-", color=c, ms=4, label=name)
        r = fits["results"][name]
        m = Fbar[i] > 0.5 * Fbar[i].max()          # fit the linear regime only
        if m.sum() >= 2:
            k, b = np.polyfit(v0[m], Fbar[i][m], 1)
            vv = np.linspace(v0[m].min(), v0.max(), 20)
            axs[0].plot(vv, k * vv + b, "--", color=c, lw=0.9, alpha=0.7)
        if np.isfinite(r["v_c"]):
            axs[0].axvline(r["v_c"], color=c, lw=0.6, alpha=0.35)
        # drag per unit frontal width: the shape-independent collapse test
        axs[1].plot(v0, Fbar[i] / r["frontal"], "o-", color=c, ms=4, label=name)
    axs[0].set_xlabel(r"$v_0/c_s$"); axs[0].set_ylabel(r"$\langle F_x\rangle$")
    axs[0].set_title("drag law per shape (equal area)")
    axs[0].legend(fontsize=8, ncol=2); axs[0].grid(alpha=0.3)
    axs[1].set_xlabel(r"$v_0/c_s$")
    axs[1].set_ylabel(r"$\langle F_x\rangle$ / frontal width")
    axs[1].set_title("normalized by projected width")
    axs[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_vc_scaling(d, fits, path):
    r"""Test the potential-flow prediction.

    Ideal incompressible flow past an ellipse with semi-axes ``a`` (along the
    flow) and ``b`` (across it) reaches a maximum surface speed
    ``v_max = v0 (1 + b/a)`` at the equator. If nucleation is a *local* Landau
    criterion — the fluid goes critical where it is fastest — then

        v_c (1 + b/a) = const,

    independent of the aspect ratio. That is a one-line, falsifiable prediction,
    and this panel is the test.
    """
    names = list(d["shapes"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    xs, ys, lab = [], [], []
    for name in names:
        r = fits["results"][name]
        if r["aspect"] is None or not np.isfinite(r["v_c"]):
            continue
        xs.append(1.0 + r["aspect"]); ys.append(r["v_c"]); lab.append(name)
    xs, ys = np.asarray(xs), np.asarray(ys)
    ax[0].plot(xs, ys, "o")
    for x, y, l in zip(xs, ys, lab):
        ax[0].annotate(l, (x, y), fontsize=8, xytext=(4, 3),
                       textcoords="offset points")
    xx = np.linspace(xs.min() * 0.9, xs.max() * 1.05, 50)
    C = np.median(ys * xs)
    ax[0].plot(xx, C / xx, "k--", label=fr"$v_c=({C:.2f})/(1+b/a)$")
    ax[0].set_xlabel(r"$1+b/a$  (potential-flow speed amplification)")
    ax[0].set_ylabel(r"$v_c$"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("critical speed vs. surface-speed amplification")

    ax[1].plot(xs, ys * xs, "o")
    ax[1].axhline(C, color="k", ls="--")
    for x, y, l in zip(xs, ys * xs, lab):
        ax[1].annotate(l, (x, y), fontsize=8, xytext=(4, 3),
                       textcoords="offset points")
    ax[1].set_xlabel(r"$1+b/a$"); ax[1].set_ylabel(r"$v_c\,(1+b/a)$")
    ax[1].set_title("collapse: flat line = local Landau criterion holds")
    ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_snapshots(s, path):
    dens, names, v0 = s["density"], list(s["shapes"]), float(s["v0"])
    n = len(names)
    ncol = min(5, n); nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.7 * nrow))
    for ax, name, d in zip(np.atleast_1d(axs).ravel(), names, dens):
        ax.imshow(d, origin="lower", cmap="viridis", vmin=0, vmax=1.4)
        ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for ax in np.atleast_1d(axs).ravel()[n:]:
        ax.axis("off")
    fig.suptitle(rf"$|\Psi|^2$ at $v_0={v0:g}$ (flow to the right)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="out/shapes_area")
    p.add_argument("--out", default="docs/assets")
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--gallery-only", action="store_true",
                   help="just draw the shape catalogue; no sweep data needed")
    p.add_argument("--shapes", nargs="+", default=None,
                   help="which shapes to draw (default: the whole catalogue)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.gallery_only:
        names = args.shapes or geo.ALL_SHAPES
        fig_gallery(names, args.radius,
                    os.path.join(args.out, "shape_gallery_all.png"))
        print("wrote", os.path.join(args.out, "shape_gallery_all.png"))
        return

    d = np.load(os.path.join(args.sweep, "sweep.npz"), allow_pickle=True)
    with open(os.path.join(args.sweep, "fits.json")) as fh:
        fits = json.load(fh)
    s = np.load(os.path.join(args.sweep, "snapshots.npz"), allow_pickle=True)

    fig_gallery(list(d["shapes"]), args.radius,
                os.path.join(args.out, "shape_gallery.png"))
    fig_drag(d, fits, os.path.join(args.out, "shape_drag.png"))
    fig_vc_scaling(d, fits, os.path.join(args.out, "shape_vc.png"))
    fig_snapshots(s, os.path.join(args.out, "shape_wakes.png"))
    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()
