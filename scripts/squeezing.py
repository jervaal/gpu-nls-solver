#!/usr/bin/env python
r"""Is a sudden change of the geometry "the superfluid analogue of squeezing"?

This script measures the observable that settles the question.

The argument
------------
Split the field into condensate plus fluctuation, ``Psi = Psi0 + dpsi``. The
fluctuation obeys the Bogoliubov-de Gennes equations, whose Hamiltonian contains
terms ``~ a_k a_{-k}`` and ``~ a_k^dag a_{-k}^dag``. A *sudden* change of the
Hamiltonian (the interaction strength, or the geometry) re-expresses the old
quasiparticle operators in terms of the new ones through a **Bogoliubov
transformation**

    b_k = u_k a_k + v_k^* a_{-k}^dag ,

which is *the same algebra as an optical squeezer*. The old vacuum is a two-mode
squeezed state of the new modes, and quasiparticles appear in ``(+k, -k)``
**pairs**.

The observable, and the trap in it
----------------------------------
The normal correlator ``n_k = <|dpsi_k|^2>`` counts excitations and grows for
*any* disturbance, squeezing or plain heating. The **anomalous** correlator

    m_k = <dpsi_k dpsi_{-k}>

is non-zero only if ``+k`` and ``-k`` carry a locked relative phase.

The obvious test — "is m_k non-zero?" — does **not** work, and the simulation
says so loudly: ``|m_k|/n_k`` is already ~1 in the undisturbed ground state.
That is not an artefact. The Bogoliubov quasiparticle vacuum, written in the
*particle* basis, **is itself a two-mode squeezed state**: ``m_k = -u_k v_k``.
A superfluid at rest is already squeezed. So the presence of ``m_k`` proves
nothing about the quench.

What the quench changes is the *dynamics* of ``m_k``. In equilibrium it is
stationary. After a quench that alters the mode basis, it **oscillates at
``2 omega_k``** — twice the Bogoliubov frequency of the post-quench
Hamiltonian, the standard signature of pair creation. That factor of two is the
fingerprint, and it is what this script measures.

Designing a quench that actually changes the basis
--------------------------------------------------
Also non-obvious. The equilibrium background is ``rho = mu/g`` and the sound
speed is ``c^2 = g rho = mu``, so ``omega_k = sqrt(e_k (e_k + 2 mu))`` depends on
``mu`` *alone*. Quenching ``g`` at fixed ``mu`` changes the density but leaves
the whole spectrum invariant — no basis change, no squeezing, only a monopole
kick. (The first version of this script did exactly that and correctly measured
nothing.) The right control experiment quenches ``mu`` and ``g`` **together**,
holding ``rho = mu/g`` fixed: the condensate is untouched and only the mode basis
rotates.

Why the plain GPE is not enough, and what fixes it
--------------------------------------------------
Squeezing acts on the *quantum* fluctuation field. The GPE is a classical field
equation: start it in an exact stationary state and ``dpsi`` is identically zero
forever, so nothing can be squeezed. The standard repair is the **truncated
Wigner approximation**: seed every mode with the half-quantum of vacuum noise
and average over realisations. The classical evolution then reproduces the
leading-order quantum dynamics of the fluctuations, pair creation included. That
is what ``--realisations`` and ``GPE.seed_noise`` do here — the batch axis is
used for realisations rather than for parameters.

Because both ``n_k`` and ``m_k`` are quadratic in the fluctuation, the *ratio*
``|m_k|/n_k`` is independent of the seed amplitude as long as the response stays
linear. So the conclusion does not depend on how we normalise the vacuum.

Modes
-----
``--mode interaction``
    Uniform condensate, ``g`` suddenly changed. Translation invariance is exact,
    so pairing is exactly ``(+k, -k)`` and the Bogoliubov prediction
    ``omega_k = sqrt(e_k (e_k + 2 g rho))``, ``e_k = k^2/2``, is analytic. This
    is the control experiment.
``--mode squeeze``
    The real question: a cigar-shaped container squeezed into the perpendicular
    cigar at fixed area, with the fluid initially at rest. Momentum is *not*
    conserved here, so pairing is between eigenmodes of the new geometry rather
    than between ``+k`` and ``-k``; the ``k``-space anomalous correlator is then
    a lower bound on the pairing, not the whole of it.

Example
-------
    python scripts/squeezing.py --mode interaction --realisations 64 --device gpu
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from nlsf import geometry as geo
from nlsf.gpe import GPE, aspect_ramp


def radial_bin(field2d, kmag, edges):
    """Average a 2D k-space field into radial bins."""
    out = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        m = (kmag >= edges[i]) & (kmag < edges[i + 1])
        out[i] = field2d[m].mean() if m.any() else np.nan
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["interaction", "squeeze"],
                   default="interaction")
    p.add_argument("--realisations", type=int, default=64)
    p.add_argument("--N", type=int, default=128)
    p.add_argument("--dx", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--mu1", type=float, default=4.0,
                   help="post-quench chemical potential; g is quenched with it "
                        "so that the background density is unchanged and only "
                        "the Bogoliubov spectrum moves (interaction mode)")
    p.add_argument("--noise", type=float, default=2e-3)
    p.add_argument("--kmax-seed", type=float, default=2.0,
                   help="only seed modes below this |k| (keeps the response linear)")
    p.add_argument("--t-end", type=float, default=80.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="out/squeezing")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    B = args.realisations
    if args.mode == "interaction":
        sim = GPE(N=args.N, dx=args.dx, dt=args.dt, v0=np.zeros(B), shape=None,
                  device=args.device, dtype="complex128")
    else:
        base = geo.Superellipse(1.0, 1 / 2.0, 2.0).with_area(
            np.pi * (0.28 * args.N * args.dx) ** 2)
        ramp = aspect_ramp(base, aspect_end=2.0, tau=np.zeros(B), t0=0.0,
                           container=True)
        sim = GPE(N=args.N, dx=args.dx, dt=args.dt, v0=0.0, ramp=ramp,
                  device=args.device, dtype="complex128")
    print("device:", sim.device, " realisations:", sim.B, " mode:", args.mode)

    sim.relax(12000, dtau=0.05, anneal=(1.0, 0.2, 0.04, 0.008, 0.002))
    print("background error after relax:", f"{sim.background_error():.2e}")
    sim.seed_noise(amplitude=args.noise, seed=args.seed, kmax=args.kmax_seed)

    # let the seeded noise settle into genuine Bogoliubov quasiparticles before
    # the quench, so the "before" state is a stationary fluctuation gas
    sim.run(int(5.0 / args.dt), record_every=0)
    sim.t = 0.0

    kmag = sim.pair_correlator()["k"]
    floor = 1.0 / np.sqrt(B)          # |m|/n expected from a finite ensemble alone
    edges = np.linspace(0.0, args.kmax_seed, 13)
    kc = 0.5 * (edges[1:] + edges[:-1])

    # ------------------------------------------------------------- the quench
    if args.mode == "interaction":
        sim.set_mu_g(mu=args.mu1, g=args.mu1)     # rho = mu/g stays at 1
        print(f"sudden basis quench: mu, g: 1 -> {args.mu1} at fixed density")
    else:
        print("sudden geometry quench: cigar squeezed to the perpendicular cigar")

    ts, nk, mk = [], [], []
    nrec = max(1, int(0.1 / args.dt))
    nsteps = int(args.t_end / args.dt)
    for s in range(nsteps):
        if s % nrec == 0:
            pc = sim.pair_correlator()
            ts.append(sim.t)
            nk.append(radial_bin(pc["normal"], kmag, edges))
            mk.append(radial_bin(np.abs(pc["anomalous"]), kmag, edges))
        sim.step()
    ts, nk, mk = np.asarray(ts), np.asarray(nk), np.asarray(mk)

    # ---------------------------------------------------- Bogoliubov spectrum
    mu_post = args.mu1 if args.mode == "interaction" else 1.0
    eps = 0.5 * kc ** 2
    omega = np.sqrt(eps * (eps + 2.0 * mu_post))       # c^2 = mu
    omega_pre = np.sqrt(eps * (eps + 2.0))

    print(f"\nensemble noise floor for |m|/n: {floor:.3f}  (B={B})")
    print(f"\n{'k':>6s} {'2w_post':>9s} {'2w_pre':>8s} {'measured':>9s} "
          f"{'err_post':>9s} {'err_pre':>8s} {'|m|/n':>7s}")
    rows = {}
    for i, k in enumerate(kc):
        y = mk[:, i]
        if not np.isfinite(y).all() or np.allclose(y, 0):
            continue
        yy = y - y.mean()
        Y = np.abs(np.fft.rfft(yy * np.hanning(len(yy)))) ** 2
        f = np.fft.rfftfreq(len(yy), d=float(ts[1] - ts[0]))
        Y[0] = 0
        w_meas = 2.0 * np.pi * f[np.argmax(Y)]
        r_end = float(np.nanmean(mk[-10:, i] / nk[-10:, i]))
        r_ini = float(np.nanmean(mk[:5, i] / nk[:5, i]))
        rows[f"{k:.3f}"] = dict(omega_bogoliubov=float(omega[i]),
                                omega_measured=float(w_meas),
                                omega_pre=float(omega_pre[i]),
                                ratio_final=r_end, ratio_initial=r_ini,
                                noise_floor=float(floor))
        if 2 * omega[i] < 3 * 2 * np.pi / (ts[-1] - ts[0]):
            continue                       # fewer than 3 periods: unresolvable
        e_post = abs(w_meas - 2 * omega[i]) / (2 * omega[i])
        e_pre = abs(w_meas - 2 * omega_pre[i]) / (2 * omega_pre[i])
        print(f"{k:6.3f} {2*omega[i]:9.4f} {2*omega_pre[i]:8.4f} {w_meas:9.4f} "
              f"{e_post:9.3f} {e_pre:8.3f} {r_end:7.3f}")

    np.savez_compressed(os.path.join(args.out, f"squeezing_{args.mode}.npz"),
                        t=ts, k=kc, n_k=nk, m_k=mk, omega_bogoliubov=omega)
    with open(os.path.join(args.out, f"squeezing_{args.mode}.json"), "w") as fh:
        json.dump({"config": vars(args), "modes": rows}, fh, indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
