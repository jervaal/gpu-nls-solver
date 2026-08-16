# Geometry: what the shape of the obstacle actually changes

The report solved one geometry — a disk — and asked how the drag depends on the
flow speed. This document is about the other axis of that question: **what does
the shape do?**

Everything here is set up so that only the shape varies. All bodies are
normalized to the **same displaced area** (`--normalize area`), sit in the same
box, feel the same soft wall of the same physical thickness (that is what the
signed-distance formulation in `nlsf/geometry.py` buys us), and are started from
their own exact ground state with the flow accelerated smoothly from rest.

---

## 1. The one prediction worth testing

For an **ideal incompressible** flow past an ellipse with semi-axis `a` along
the flow and `b` across it, the surface speed is largest at the equator:

```
v_max = v0 (1 + b/a)
```

A circle gives the familiar factor of 2. A body elongated *along* the flow
(`b/a < 1`, a streamlined "cigar") accelerates the fluid less; one elongated
*across* it (`b/a > 1`, a broadside cigar) accelerates it more.

Vortex nucleation in the GPE is a **local** event: a vortex is shed where the
local flow first exceeds the local critical speed, which happens at the point of
maximum surface speed. If that picture is right, the measured critical velocity
should obey

```
v_c (1 + b/a) = const
```

with the constant *independent of the aspect ratio*. This is falsifiable in one
plot, and `scripts/plot_shapes.py` draws exactly that plot
(`docs/assets/shape_vc.png`).

Two things can break it, and both are physics rather than numerics:

* **Compressibility.** The superfluid is not incompressible: density drops where
  it flows fast, which feeds back on the speed. The correction grows with `b/a`,
  so the very bluff bodies should sit below the ideal-flow line.
* **Curvature vs. the healing length.** The ideal-flow argument treats the
  boundary as smooth on every scale. It cannot survive a corner.

## 2. Corners: why a square is not a fat circle

Potential flow around a convex corner of interior angle `alpha < pi` predicts a
velocity that **diverges** at the corner. Nothing diverges in the real problem —
the divergence is cut off at the scale over which the condensate can heal, i.e.
the healing length `xi = 1/sqrt(2)` in our units. What survives the cutoff is a
strong, *local* enhancement:

* the maximum surface speed no longer sits at the equator but is **pinned to the
  corners**, and its value is set by `xi/L` rather than by the aspect ratio;
* nucleation therefore starts at a **lower** `v0` than for a smooth body of the
  same area — a square should be "easier" to make shed than a disk;
* the shedding is *localised*: vortices are emitted from four fixed points
  rather than from a wandering separation line, so the wake is more regular;
* corners also **pin** vortices. A vortex sitting at a corner is in a local
  energy minimum, which produces stationary trapped defects that a smooth body
  does not support.

The consequence for the ideal-flow law of §1 is a clean prediction: shapes with
`p = 10` (square, diamond, bars) should fall *below* the `v_c (1+b/a) = const`
line, and the smooth `p = 2` family should lie on it. The orientation of the
sharp shape matters too: `square` presents a flat face to the flow, `diamond` is
the same square rotated 45° so that a **vertex** meets the flow first. They have
the same area and the same corner sharpness but different frontal widths
(`2b` vs `2b*sqrt(2)`) and a different stagnation geometry.

## 3. Fore–aft asymmetry, and where the drag actually comes from

The superellipse family is symmetric front-to-back, so it cannot answer "does it
matter which end goes first?". `wedge_up` and `wedge_down` are the same triangle
with the apex pointing into the flow and away from it.

In an ordinary viscous fluid the answer is dramatic (that is what streamlining
*is*), and it comes from the boundary layer separating differently. **A
superfluid has no viscosity and no boundary layer**, so the classical mechanism
is simply absent. Whatever difference survives comes from where the flow reaches
its maximum speed and from how the shed vortices interact with the trailing
face — a genuinely different mechanism from the aerodynamic one, and worth
measuring rather than assuming.

This is also why the drag is computed here as

```
F_x = ∫ ρ ∂_x V d²x
```

(the reaction to the force the wall exerts on the fluid) rather than as the
report's boundary-band average of the stress tensor. The band average needs a
boundary normal and an integration band, both of which are ambiguous at a
corner; the volume integral is exact for a soft wall and identical for every
shape. `GPE.drag_stress()` keeps the old estimator for continuity.

## 4. Two normalizations, two different questions

| you fix | question you are asking |
|---|---|
| **area** | "same amount of obstacle, different form" — isolates shape |
| **frontal width** | "same geometric cross-section" — isolates the wake |

They disagree, and the disagreement is informative. At equal area a broadside
cigar has a much larger frontal width, so it *should* have more drag simply by
blocking more flow; dividing the drag by the frontal width (the right panel of
`shape_drag.png`) tests whether that accounts for all of it, or whether the
shape does something beyond blocking.

## 5. What was measured

Ten shapes of equal area (`pi*5^2`), 27 speeds from 0.12 to 0.86, `N = 256`,
`dx = 0.5`, `t = 500`, drag averaged over the second half.

| shape | `b/a` | frontal | `v_c` | `v_c(1+b/a)` | slope | slope/frontal |
|---|---:|---:|---:|---:|---:|---:|
| cigar_h | 1/3 | 5.77 | **0.350** | 0.467 | 6.25 | 1.08 |
| bar_h | 1/3 | 5.15 | 0.330 | 0.440 | 7.02 | 1.36 |
| disk | 1 | 10.00 | 0.310 | 0.620 | 11.02 | 1.10 |
| square | 1 | 8.93 | 0.290 | 0.580 | 11.27 | 1.26 |
| diamond | 1 | 11.78 | 0.290 | 0.580 | 13.27 | 1.13 |
| rhombus | 1 | 12.53 | 0.270 | 0.540 | 14.12 | 1.13 |
| wedge_down | — | 13.47 | 0.230 | — | 17.74 | 1.32 |
| wedge_up | — | 13.47 | 0.210 | — | 14.76 | 1.10 |
| cigar_v | 3 | 17.32 | **0.170** | 0.680 | 17.92 | 1.04 |
| bar_v | 3 | 15.46 | 0.170 | 0.680 | 18.48 | 1.20 |

`v_c` is the nucleation onset (last speed with no vortices / first with some),
`±0.01` from the velocity grid. The disk's `0.310` sits right next to the
report's `0.34` and the literature's `0.4`.

![drag law](assets/shape_drag.png)
![critical velocity](assets/shape_vc.png)

**Shape moves the critical velocity by a factor of two** — 0.17 to 0.35 — with
nothing else changed. That is a bigger effect than anything else in this
problem.

**The ideal-flow law of §1 gets the trend and misses the size.** `v_c(1+b/a)`
should be constant; it runs from 0.44 to 0.68, monotonically increasing with
`b/a`. So the local Landau criterion explains most of a factor-2 spread but
leaves ~55%. The deviation is largest for the *streamlined* bodies, and part of
it is honest physics (compressibility; a slender body has a long stretch of
near-maximal surface speed rather than a single point) and part of it is a
caveat of ours: for `cigar_h` the semi-minor axis is only 2.9 while the soft
wall is 1.0 thick, so the wall is a sizeable fraction of the body and rounds it.
Sharpening that conclusion needs a thinner wall and a finer grid.

**Sharp corners lower `v_c` by 6–13% at fixed aspect ratio** — disk 0.310,
square 0.290, diamond 0.290, rhombus 0.270 (sharpest corners, lowest `v_c`).
The ordering is exactly the corner-singularity argument of §2, cut off by the
healing length. It is a real effect but a modest one: at these resolutions the
cutoff does most of the work.

`diamond` and `rhombus` deserve a note, because they are *almost* the same body:
a `p = 10` superellipse rotated 45° and a `p = 1` one are both diamonds, and at
equal area they differ only in how sharp the four corners are (a `p = 10` corner
sits at `0.933 a`, visibly truncated; `p = 1` is exact). So that pair is a
controlled corner-sharpness experiment at fixed orientation and fixed area, and
it comes out in the predicted direction: sharper corner, lower `v_c`
(0.290 -> 0.270).

**Above threshold, the drag is set by the projected width and almost nothing
else.** The slope-to-frontal-width ratio is `1.17 ± 0.12` across ten shapes that
differ by a factor of 3.4 in frontal width, a factor of 9 in aspect ratio, and
in whether they have corners at all. The right panel of `shape_drag.png` shows
the collapse directly. So the shape enters the drag law essentially only through
`v_c`; past that, the superfluid only sees how much of the channel you block.

**Fore–aft asymmetry does something, but not the classical thing.**
`wedge_up` (apex into the flow) nucleates *earlier* than `wedge_down` (flat face
first): 0.210 vs 0.230. Streamlining the nose does not delay nucleation — if
anything it hastens it. It does cut the drag: slope 14.76 vs 17.74, 17% less,
and per unit frontal width 1.10 vs 1.32. This is not the aerodynamic mechanism —
a superfluid has no viscosity and no boundary layer to separate — so it must
come from where the surface speed peaks and how the shed vortices interact with
the trailing face. This one deserves a closer look rather than a story; it is
the least understood entry in the table.

### Numerical caveats worth stating

* The drag `F_x = ∫ rho d_xV` is computed with a **spectral** derivative of `V`.
  A 2-point central difference on a wall only ~2 cells thick carries an
  `O(dx^2 V''')` error of order unity per cell. For fore–aft symmetric bodies
  those errors cancel; for a wedge they do not, and they produce a spurious
  *constant* drag of order 1 — present even in the `v0 = 0` ground state, where
  the momentum balance of a stationary state demands exactly zero. Switching to
  the spectral derivative dropped that artefact from `1.0` to `0.017`. Anyone
  reproducing this on a coarse grid should check the `v0 -> 0` baseline first.
* `v_c` is read from vortex counts sampled at four times, taking the maximum: a
  body just above threshold can nucleate a pair and re-absorb it, so a single
  end-of-run snapshot biases `v_c` upwards.
* The blockage ratio (frontal width / box width) reaches 14% for `cigar_v`. The
  absolute drag is therefore not in the infinite-domain limit, though the
  comparison between shapes at equal area is.

## 6. Reproducing

```bash
python scripts/shape_sweep.py --device gpu --N 256 --t-end 500 --out out/shapes_area
python scripts/shape_sweep.py --device gpu --N 256 --t-end 500 \
       --normalize frontal --out out/shapes_frontal
python scripts/plot_shapes.py --sweep out/shapes_area --out docs/assets
```

Ten shapes × thirteen speeds is 130 independent 2D GPE runs. They execute as a
**single batched stream of FFTs**: about six minutes on an RTX 2060, against
several hours for the same work slice-by-slice on eight CPU cores. The batch
axis, not the GPU by itself, is what makes the study affordable — a single 256²
FFT leaves the card almost idle.
