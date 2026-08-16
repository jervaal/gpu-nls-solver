"""Initial conditions for the NLS field.

Two families are provided:

- :func:`homogeneous` — uniform background :math:`\\Psi = 1`, the condition used
  in the original report.
- :func:`stochastic` — a random field built by filtering white phase noise in
  Fourier space, following the "future work" section of the report
  (:math:`\\Psi(x,y,0) = \\mathrm{FFT}\\{k^2 e^{-\\alpha k^2} e^{i\\theta_{rd}}\\}`).
  Useful for studying turbulence / spontaneous vortex tangles.
"""
from __future__ import annotations


def homogeneous(N, xp, dtype):
    """Uniform background ``U = 1``, ``V = 0``."""
    U = xp.ones((N, N), dtype=dtype)
    V = xp.zeros((N, N), dtype=dtype)
    return U, V


def stochastic(N, xp, dtype, alpha=0.1, seed=None, normalize=True):
    """Random initial condition from filtered Fourier phase noise.

    Parameters
    ----------
    alpha : float
        Width of the Gaussian spectral filter ``exp(-alpha * k^2)``. Smaller
        alpha keeps more high-frequency content (more turbulent start).
    seed : int, optional
        Seed for reproducibility.
    normalize : bool
        Rescale so the mean density ``<|Psi|^2>`` is 1, matching the homogeneous
        background amplitude.
    """
    rng = xp.random.default_rng(seed) if hasattr(xp.random, "default_rng") else xp.random
    kx = xp.fft.fftfreq(N)[:, None] * N
    ky = xp.fft.fftfreq(N)[None, :] * N
    k2 = kx ** 2 + ky ** 2
    phase = 2.0 * xp.pi * rng.random((N, N))
    spectrum = k2 * xp.exp(-alpha * k2) * xp.exp(1j * phase)
    psi = xp.fft.ifft2(spectrum)
    U = xp.real(psi).astype(dtype)
    V = xp.imag(psi).astype(dtype)
    if normalize:
        rms = float(xp.sqrt((U * U + V * V).mean()))
        if rms > 0:
            U /= rms
            V /= rms
    return U, V
