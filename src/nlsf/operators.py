"""Vectorized finite-difference operators on a 2D grid.

Every operator is written for a generic array module ``xp`` (NumPy or CuPy) and
enforces **Neumann boundary conditions** (zero normal gradient) on the outer
edge of the domain via edge-replication padding. This reproduces exactly the
per-cell boundary branches used in the original ``physicalop.py``, but in a
single fused array expression instead of a Python double loop.

Index convention
----------------
Arrays are indexed ``A[i, k]`` with ``i`` the row (physical y) and ``k`` the
column (physical x), matching ``imshow`` and the original code. Hence
``d/dx`` acts along axis 1 and ``d/dy`` along axis 0.
"""
from __future__ import annotations


def _pad(A, py, px, xp):
    """Edge-pad the last two axes only, so every operator also accepts a
    batched ``(B, N, N)`` stack."""
    widths = [(0, 0)] * (A.ndim - 2) + [(py, py), (px, px)]
    return xp.pad(A, widths, mode="edge")


def laplacian(A, dx, xp):
    r"""5-point Laplacian :math:`\nabla^2 A` with Neumann BC."""
    Ap = _pad(A, 1, 1, xp)
    return (Ap[..., 2:, 1:-1] + Ap[..., :-2, 1:-1] + Ap[..., 1:-1, 2:]
            + Ap[..., 1:-1, :-2] - 4.0 * A) / (dx * dx)


def ddx(A, dx, xp):
    r"""Central first derivative :math:`\partial_x A` (last axis), Neumann BC."""
    Ap = _pad(A, 0, 1, xp)
    return (Ap[..., :, 2:] - Ap[..., :, :-2]) / (2.0 * dx)


def ddy(A, dx, xp):
    r"""Central first derivative :math:`\partial_y A` (axis -2), Neumann BC."""
    Ap = _pad(A, 1, 0, xp)
    return (Ap[..., 2:, :] - Ap[..., :-2, :]) / (2.0 * dx)


def d2dx2(A, dx, xp):
    r"""Second derivative :math:`\partial_x^2 A` (last axis), Neumann BC."""
    Ap = _pad(A, 0, 1, xp)
    return (Ap[..., :, 2:] + Ap[..., :, :-2] - 2.0 * A) / (dx * dx)


def d2dxdy(A, dx, xp):
    r"""Mixed second derivative :math:`\partial_x\partial_y A`, Neumann BC."""
    Ap = _pad(A, 1, 1, xp)
    return (Ap[..., 2:, 2:] + Ap[..., :-2, :-2] - Ap[..., 2:, :-2]
            - Ap[..., :-2, 2:]) / (4.0 * dx * dx)
