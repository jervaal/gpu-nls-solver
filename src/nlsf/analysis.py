"""Post-processing: average the drag signal and fit the linear drag law.

Reproduces the analysis in ``analisisF.py`` / ``plotFvsV.py`` but as reusable,
tested functions instead of copy-pasted scripts.
"""
from __future__ import annotations

import numpy as np


def mean_drag(t, f, t_start=None):
    """Mean and std of ``|f|`` after the initial transient.

    Parameters
    ----------
    t, f : array
        Time and force-density signals from :meth:`nlsf.solver.NLS2D.run`.
    t_start : float, optional
        Ignore samples before this time (the transient window). If ``None``,
        the second half of the signal is used.
    """
    f = np.abs(np.asarray(f))
    t = np.asarray(t)
    if t_start is None:
        i0 = len(f) // 2
    else:
        i0 = int(np.searchsorted(t, t_start))
    tail = f[i0:]
    return float(tail.mean()), float(tail.std())


def fit_drag_law(velocities, mean_forces, supercritical_from=0.5):
    """Fit ``<f> = slope * v + intercept`` on the supercritical branch.

    Returns
    -------
    dict with keys ``slope``, ``intercept``, ``v_critical`` (root of the fit).
    """
    v = np.asarray(velocities, float)
    f = np.asarray(mean_forces, float)
    m = v >= supercritical_from
    slope, intercept = np.polyfit(v[m], f[m], 1)
    v_c = -intercept / slope if slope != 0 else float("nan")
    return {"slope": float(slope), "intercept": float(intercept),
            "v_critical": float(v_c)}
