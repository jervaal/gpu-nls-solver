# Physics background

This document summarizes the physics behind the solver. For the full derivation
see the accompanying report (`NLS_report.pdf`) and presentation.

## The equation

At low temperature a dilute Bose gas forms a Bose–Einstein condensate whose
dynamics obey the Gross–Pitaevskii equation, equivalently the defocusing
**non-linear Schrödinger equation (NLS)**. Starting from the complex
Ginzburg–Landau equation and keeping only the Hamiltonian (dissipation-free)
part, the field `Ψ` evolves under

```
i ∂_t Ψ = -½ ∇²Ψ + g |Ψ|² Ψ
```

with `g = 1`. Moving to a frame with a constant flow of speed `v₀` past a fixed
obstacle (a Galilean boost) and rescaling gives the equation actually solved
here:

```
i ∂_t Ψ = -Ψ - ½ ∇²Ψ + |Ψ|² Ψ + i v₀ ∂_x Ψ
```

Splitting `Ψ = U + iV` into real and imaginary parts yields the two coupled
real PDEs integrated by the code:

```
∂_t U = -½ ∇²V + (|Ψ|² - 1) V + v₀ ∂_x U
∂_t V = +½ ∇²U - (|Ψ|² - 1) U + v₀ ∂_x V
```

## Domain and boundary conditions

- Square domain `[0, L] × [0, L]`.
- **Neumann** conditions on the outer boundary (`∂_n Ψ = 0`).
- A circular **obstacle** of radius `a` at the centre with **Dirichlet**
  conditions (`Ψ = 0` inside).

## Superfluid behaviour and vortices

The NLS behaves as a compressible, inviscid, irrotational superfluid. Small
perturbations follow the Bogolyubov dispersion relation, and in the
long-wavelength limit they propagate as sound waves with speed `c_s = 1`.

Although the flow is irrotational, the phase `φ` of `Ψ` can wind by multiples of
`2π` around a point, producing **quantized vortices**. Following Landau's
criterion, vortex nucleation sets in once the flow speed exceeds a critical
value near

```
v_c ≈ 0.4 c_s .
```

## Drag force

The `i`-th component of the force on the obstacle is the flux of the
momentum–energy (stress) tensor `T_ik` through its boundary:

```
F_i = d/dt ∫_D j_i ds = ∮_∂D T_ik n̂_k dl
```

Averaging the linear force density over the boundary and over time (after the
initial transient) gives `⟨f_x⟩`, whose dependence on `v₀` is the central
result: below `v_c` the drag is essentially zero, and above it the drag grows
**linearly** with the flow speed.

The report's fit was `⟨f_x⟩ = 0.180 v₀ − 0.061`, implying a measured critical
velocity `v_c ≈ 0.34` (about 19% below the literature value of `0.4`).

## References

1. S. Rica, *Lecture Notes on Non-Linear Physics* (2022).
2. Frisch, Pomeau, Rica, *Transition to dissipation in a model of superflow*,
   Phys. Rev. Lett. **69**, 1644 (1992).
3. Raman et al., *Evidence for a critical velocity in a Bose–Einstein condensed
   gas*, arXiv (1999).
4. Kochkov et al., *Machine learning–accelerated computational fluid dynamics*,
   PNAS **118** (2021).
