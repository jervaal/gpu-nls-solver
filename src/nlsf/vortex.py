r"""Detection and tracking of quantized vortices.

A quantized vortex is a point where :math:`\Psi = 0` and the phase winds by a
multiple of :math:`2\pi` around it. We locate vortices from the **phase
circulation** around each unit cell (plaquette) of the grid, then link them
between frames with a nearest-neighbour tracker so each vortex keeps a stable
identity and we can follow its trajectory, lifetime, and charge.

Reference: the winding-number / plaquette method is standard for detecting
phase defects in Gross–Pitaevskii and XY-type fields.
"""
from __future__ import annotations

import numpy as np


def _wrap(d):
    """Wrap phase differences into (-pi, pi]."""
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def detect_vortices(phase):
    r"""Locate vortices from a 2D phase array.

    Parameters
    ----------
    phase : ndarray, shape (N, N)
        The field phase ``arg(Psi)`` in radians.

    Returns
    -------
    ndarray, shape (M, 3)
        Rows ``(y, x, charge)`` for each detected vortex. ``charge`` is +1 for a
        vortex and -1 for an antivortex (higher multiplicities are possible but
        rare). Coordinates are plaquette centres.
    """
    th = np.asarray(phase)
    # sum wrapped phase differences counter-clockwise around each plaquette
    d1 = _wrap(th[:-1, 1:] - th[:-1, :-1])     # bottom edge  ->
    d2 = _wrap(th[1:, 1:] - th[:-1, 1:])       # right edge   ^
    d3 = _wrap(th[1:, :-1] - th[1:, 1:])       # top edge     <-
    d4 = _wrap(th[:-1, :-1] - th[1:, :-1])     # left edge    v
    circ = d1 + d2 + d3 + d4
    charge = np.rint(circ / (2.0 * np.pi)).astype(int)
    ys, xs = np.nonzero(charge != 0)
    out = np.empty((ys.size, 3))
    out[:, 0] = ys + 0.5
    out[:, 1] = xs + 0.5
    out[:, 2] = charge[ys, xs]
    return out


class VortexTracker:
    """Link detected vortices across frames into persistent tracks.

    Usage
    -----
    >>> tr = VortexTracker(max_link_dist=6.0)
    >>> for phase in phases:            # one 2D phase array per frame
    ...     tr.update(phase, t)
    >>> tr.tracks                        # dict: id -> list of (t, y, x, charge)
    """

    def __init__(self, max_link_dist=6.0, exclude_mask=None):
        self.max_link_dist = float(max_link_dist)
        self.exclude_mask = exclude_mask       # ignore vortices inside (e.g. obstacle)
        self.tracks = {}                       # id -> list of records
        self._active = {}                      # id -> (y, x, charge)
        self._next_id = 0

    def _filter(self, dets):
        if self.exclude_mask is None or dets.size == 0:
            return dets
        keep = []
        for y, x, q in dets:
            iy, ix = int(round(y)), int(round(x))
            if 0 <= iy < self.exclude_mask.shape[0] and 0 <= ix < self.exclude_mask.shape[1]:
                if self.exclude_mask[iy, ix]:
                    continue
            keep.append((y, x, q))
        return np.array(keep) if keep else np.empty((0, 3))

    def update(self, phase, t):
        dets = self._filter(detect_vortices(phase))
        prev_ids = list(self._active.keys())
        prev = np.array([self._active[i][:2] for i in prev_ids]) if prev_ids else np.empty((0, 2))

        assigned = set()
        new_active = {}
        for y, x, q in dets:
            best_id, best_d = None, self.max_link_dist
            for j, pid in enumerate(prev_ids):
                if pid in assigned:
                    continue
                if self._active[pid][2] != q:      # charge must match
                    continue
                d = np.hypot(prev[j, 0] - y, prev[j, 1] - x)
                if d < best_d:
                    best_d, best_id = d, pid
            if best_id is None:                     # birth of a new vortex
                best_id = self._next_id
                self._next_id += 1
                self.tracks[best_id] = []
            assigned.add(best_id)
            new_active[best_id] = (y, x, q)
            self.tracks[best_id].append((t, float(y), float(x), int(q)))
        self._active = new_active
        return dets

    # ---------------------------------------------------------- summaries
    def net_charge(self):
        """Net topological charge currently present (should stay ~0)."""
        return int(sum(q for (_, _, q) in self._active.values()))

    def count(self):
        """Number of vortices currently present."""
        return len(self._active)

    def trajectories(self, min_len=1):
        """Return {id: Nx4 array of (t, y, x, charge)} for tracks >= min_len."""
        return {i: np.array(r) for i, r in self.tracks.items() if len(r) >= min_len}
