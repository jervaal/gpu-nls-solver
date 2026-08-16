# Changing the geometry while the fluid is at rest

> *"What if you go from one shape to another while the liquid is static — is that
> like turning a laser into a squeezed state, or nothing of the sort?"*

Short answer: **the analogy is exact, but not about the part you would expect.**
The condensate is the analogue of the laser, and the condensate is *not* what
gets squeezed — it just moves. What gets squeezed is the **quasiparticle field
living on top of it**, and there the mathematics is literally the optical
squeezing algebra. This document separates the three layers, because they are
usually conflated.

Everything below is produced by `scripts/trap_quench.py` and
`scripts/squeezing.py`.

---

## Layer 1 — the classical layer: a quench does work

Start from the exact ground state (imaginary time, `GPE.relax`), then change the
container shape along an **area-preserving** path over a time `tau`. Three paths
are implemented, all at constant area so no monopole/breathing mode is excited
by accident:

| route | what moves | mode it excites |
|---|---|---|
| `squeeze` | aspect ratio `b/a`: `1/3 -> 3` through a disk | quadrupole |
| `rotate` | the same cigar turned by 90° | scissors |
| `corners` | `p: 2 -> 10`, a disk becomes a square | high multipoles |

Measured, for a trap of area `pi*12^2` in a `128 x 128` box (`E_gs = 8087`,
ground-state quadrupole of the final trap `Q = -0.879`):

| `tau` | `E_exc/E_gs` squeeze | rotate | corners | vortices | atoms spilled | final `Q` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (sudden) | 0.61 | 0.61 | 0.0048 | 66 | 52% | −0.03 |
| 5 | 0.70 | 0.75 | 0.0035 | 48 | 51% | +0.10 |
| 10 | 0.69 | **0.88** | 0.0024 | 59 | 48% | +0.11 |
| 20 | 0.43 | 0.44 | 0.0013 | 75 | 35% | −0.05 |
| 40 | 0.094 | 0.070 | 0.0004 | 13 | 9% | −0.71 |
| 80 | 0.014 | 0.016 | 0.0001 | 6 | 2.5% | **−0.881** |

(vortices, spill and `Q` are for the `squeeze` route; `rotate` behaves the same
way, `corners` spills ~1.5% and never nucleates.)

![adiabaticity](assets/quench_adiabaticity.png)

Five things fall out of that table.

**(0) A sudden shape change does not reshape the fluid — it throws half of it
away.** This is the result that reframes all the others, and it is invisible
unless you look for it. In the sudden limit **52% of the atoms end up outside
the container**, over a barrier `40x` the chemical potential. The reason is
almost trivial once stated: a sudden squeeze does not *push* the fluid inwards,
it simply redefines where the wall is, and all the fluid that was at
`|x| > 6.9` — most of it — suddenly finds itself sitting on top of a `V = 40`
plateau and leaves. That is also why the final quadrupole is `~0` rather than
`-0.88`: the cloud has not become a vertical cigar, it has become a vertical
cigar plus a diffuse halo filling the box. A slow ramp instead *carries* the
fluid: at `tau = 80` the cloud follows to `Q = -0.881` against a ground-state
value of `-0.879`, i.e. adiabatic to 0.3%.

The moral for the moments: `Q` and `S` are only interpretable as mode amplitudes
once the spill is small. `trap_quench.py` prints the spilled fraction next to
them for exactly this reason.

**(a) It is not the shapes that matter, it is how far the wall travels.**
`corners` costs *a hundred and thirty times less* energy than `squeeze` and
nucleates **zero** vortices at any rate, including the sudden one. A disk and an
equal-area square are, visually, very different shapes; but the wall only has to
move about one healing length to turn one into the other, whereas squeezing a
3:1 cigar into its perpendicular twin drags the wall through ~14 length units.
"How different do the shapes look" is the wrong intuition. "How far does the
boundary have to move, and how fast" is the right one.

**(b) The vortex threshold is the Landau criterion with the roles swapped.**
In the drag problem the fluid moves past a fixed wall and nucleates above
`v_c ~ 0.3 c`. Here the fluid is at rest and the *wall* moves, at speed
`~ Delta/tau` where `Delta ~ 14` is its total displacement. Setting
`Delta/tau = v_c` predicts the nucleation threshold at `tau ~ 45`. Measured:
everything switches between `tau = 20` and `tau = 40` — vortices 75 -> 13, spill
35% -> 9%, `Q` −0.05 -> −0.71. Same criterion, right number, no free parameters.
It is worth pausing on that: the critical velocity measured in a completely
different experiment (a fixed obstacle in a moving fluid, `docs/geometry.md`)
predicts the rate at which a *moving wall in a fluid at rest* stops making
defects. Galilean invariance, doing real work.

**(c) Slow does not mean gentle — it means *sound instead of defects*.**
The compressible (sound) fraction of the excitation energy stays at 35–43%
whatever the rate, while the incompressible (vortical) fraction falls from ~30%
to ~8%. A slow deformation still radiates phonons; what it stops doing is
tearing the phase apart.

**(d) There is a resonance, and slower can be worse.** `tau = 10` injects *more*
energy than the sudden quench — 0.88 vs 0.61 for the rotation route. When the
deformation rate matches a collective-mode frequency the trap acts as a resonant
drive rather than a step. Adiabaticity is only guaranteed asymptotically; the
approach to it is not monotone, and a naive "go a bit slower to be safe" can
land you exactly on the resonance.

Note also that `squeeze` and `rotate` give *bit-identical* results at `tau = 0`
(both `4971.781`), as they must: the sudden limit only sees the final geometry,
and the two paths share it. Two independent code paths agreeing to the last
digit is a useful check that the ramp machinery is right.

---

## Layer 2 — is it squeezing? Yes, and here is the measurement

Write `Psi = Psi0 + dpsi`. The fluctuation obeys the Bogoliubov–de Gennes
equations, whose Hamiltonian contains `a_k a_{-k}` and `a_k^dag a_{-k}^dag`
terms. Changing the Hamiltonian suddenly re-expresses the old quasiparticle
operators in terms of the new ones,

```
b_k = u_k a_k + v_k* a_{-k}^dag ,
```

which is **the same Bogoliubov transformation an optical squeezer implements**.
The old vacuum is a two-mode squeezed state of the new modes; excitations appear
in `(+k, -k)` pairs; `|v_k|^2` is the number created. This is the same structure
as the dynamical Casimir effect, cosmological particle production and analogue
Hawking radiation.

### The observable, and the trap in it

The natural test — "is the anomalous correlator `m_k = <dpsi_k dpsi_{-k}>`
non-zero?" — **does not work**, and the simulation says so immediately:
`|m_k|/n_k` is already ~1 *in the undisturbed ground state*. That is not a bug.
The Bogoliubov vacuum, written in the particle basis, is *itself* a two-mode
squeezed state, `m_k = -u_k v_k`. **A superfluid sitting still is already
squeezed.** So the existence of `m_k` proves nothing.

What the quench changes is the *dynamics*. In equilibrium `m_k` is stationary.
After a quench that rotates the mode basis it **oscillates at `2 omega_k`** —
twice the Bogoliubov frequency of the *post*-quench Hamiltonian. That factor of
two is the fingerprint of pair creation.

### Designing a quench that changes the basis at all

Also not obvious. In this equation the equilibrium background is `rho = mu/g`
and the sound speed is `c^2 = g rho = mu`, so

```
omega_k = sqrt( e_k (e_k + 2 mu) ),   e_k = k^2/2
```

depends on `mu` **alone**. Quenching the interaction `g` at fixed `mu` changes
the density but leaves the entire spectrum invariant: no basis rotation, no
squeezing, just a monopole kick. (The first version of this experiment did
exactly that, and correctly measured nothing.) The clean control experiment
quenches `mu` and `g` *together*, holding `rho = mu/g` fixed — the condensate is
untouched and only the mode basis moves.

Doing that (`mu, g: 1 -> 4`, 96 truncated-Wigner realisations, `t = 80`):

| `k` | `2 omega_post` | `2 omega_pre` | measured | error vs post | error vs pre |
|---:|---:|---:|---:|---:|---:|
| 0.42 | 1.676 | 0.851 | 1.885 | 13% | 121% |
| 0.58 | 2.358 | 1.215 | 2.670 | 13% | 120% |
| 0.75 | 3.052 | 1.602 | 2.749 | 10% | 72% |
| 0.92 | 3.762 | 2.017 | 4.084 | 9% | 103% |
| 1.08 | 4.489 | 2.464 | 4.320 | 4% | 75% |
| 1.25 | 5.239 | 2.948 | 5.105 | 2.5% | 73% |
| 1.58 | 6.812 | 4.039 | 6.754 | **0.8%** | 67% |
| 1.92 | 8.501 | 5.309 | 8.247 | 3% | 55% |

The anomalous correlator oscillates at twice the **post-quench** Bogoliubov
frequency — within a few percent once there are enough periods in the window to
resolve it — and nowhere near the pre-quench one. That is pair creation,
measured. **The squeezing analogy is not a metaphor.**

(The two lowest-`k` rows are dropped: with `2 omega < 0.33` there are barely
three periods in `t = 80`, and the FFT bin width alone is 0.08.)

### Where the analogy does break

* A laser is a coherent state of the *photon* field, and squeezing acts on that
  same field. Here the analogue of the laser is the condensate `Psi0`, and the
  quench does *not* squeeze it — it deforms it classically (Layer 1). The
  squeezing happens to the phonon field riding on top.
* **The plain GPE cannot show any of this.** It is a classical field equation:
  started in an exact stationary state, `dpsi` is identically zero and stays
  zero. The repair is the **truncated Wigner approximation** — seed every mode
  with the half-quantum of vacuum noise and average over realisations
  (`GPE.seed_noise`, batch axis = realisations). The classical evolution then
  reproduces the leading-order quantum dynamics of the fluctuations.
* Because both `n_k` and `m_k` are quadratic in the fluctuation, the *ratio* is
  independent of the seed amplitude in the linear regime — so the conclusion
  does not depend on how the vacuum is normalised. Convenient, and worth
  knowing.
* With an obstacle or a trap, momentum is not conserved, so the pairing is
  between eigenmodes of the new geometry rather than exactly `(+k, -k)`. The
  algebra is unchanged; only the labels are.
* "Squeezing" in cold atoms often means *number–phase* (spin) squeezing between
  two wells, which is a different thing again — reachable here by ramping a
  barrier across the trap rather than deforming its walls.

### One measurement pitfall worth repeating

`GPE.pair_correlator` subtracts the **ensemble mean**, not a fixed reference.
Subtracting a fixed state leaves in any deterministic drift — an imperfectly
converged ground state, a collective mode the quench itself excited. That drift
is identical in every realisation, so it survives the ensemble average in full,
and being a real density perturbation it satisfies `d_{-k} = d_k*` exactly, i.e.
it fakes `|m_k| = n_k`: **perfect apparent squeezing, generated by nothing at
all**. The price of mean subtraction is a `1/B` bias, so `|m_k|/n_k` has a noise
floor of `~1/sqrt(B)`; compare against that floor, not against zero.

---

## Layer 3 — the scissors mode: is it even a superfluid?

The `rotate` route is more than a curiosity. Suddenly rotating an anisotropic
trap and watching the cloud's tilt `S = 2<xy>/(<x^2>+<y^2>)` oscillate is the
**scissors mode**, and its frequency is the sharpest experimental discriminator
there is between a superfluid and a normal fluid:

* a superfluid flows **irrotationally** and responds at a single frequency
  `omega = sqrt(omega_x^2 + omega_y^2)`;
* a normal (rotational) fluid follows the trap more rigidly and shows a
  *different, two-frequency* response.

`GPE.moments()` returns `scissors` precisely so this can be read off, and the
measurement is cheap. For a hard-wall box the frequencies are set by the sound
crossing times rather than by harmonic-trap frequencies, but the qualitative
discriminator survives, and switching to a harmonic trap is a one-line change to
the potential.

---

## Reproducing

```bash
python scripts/trap_quench.py --route squeeze --device gpu --out out/quench
python scripts/trap_quench.py --route rotate  --device gpu --out out/quench
python scripts/trap_quench.py --route corners --device gpu --out out/quench
python scripts/squeezing.py --mode interaction --realisations 64 --device gpu
```

Each quench scan is eight rates run as one batched simulation: ~55 s on an
RTX 2060 for 19 500 steps x 8 slices.
