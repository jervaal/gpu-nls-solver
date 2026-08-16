"""FFT front-end: multi-threaded on the CPU, plan-cached on the GPU.

``numpy.fft`` is single-threaded and re-plans on every call. Two drop-in
replacements remove most of that cost without touching the solver:

* **CPU** — ``scipy.fft`` releases the GIL and takes ``workers=-1``, using every
  core (≈ 3–5x on an 8-core box for 256²–1024² transforms).
  We deliberately do **not** pass ``overwrite_x``: the same transforms are used
  by the diagnostics, where clobbering the input buffer would silently destroy
  the state being measured.
* **GPU** — ``cupy.fft`` keeps a per-shape cuFFT plan cache; we simply make sure
  it is large enough that the plan for our grid is never evicted, so each step
  is two cuFFT executions and no planning.

Both are batched: transforms act on the **last two axes**, so a stack of
``B`` independent runs (different flow speeds, different shapes, different noise
realizations) is one call, which is what actually saturates the GPU.
"""
from __future__ import annotations


def make_fft(xp, device, workers=-1, cache_size=32):
    """Return ``(fft2, ifft2)`` acting on the last two axes."""
    if device == "gpu":
        try:                                     # keep plans for all our shapes
            cache = xp.fft.config.get_plan_cache()
            cache.set_size(cache_size)
        except Exception:
            pass

        def fft2(a):
            return xp.fft.fft2(a, axes=(-2, -1))

        def ifft2(a):
            return xp.fft.ifft2(a, axes=(-2, -1))

        return fft2, ifft2

    try:
        from scipy import fft as sfft

        def fft2(a):
            return sfft.fft2(a, axes=(-2, -1), workers=workers)

        def ifft2(a):
            return sfft.ifft2(a, axes=(-2, -1), workers=workers)

        return fft2, ifft2
    except Exception:                            # SciPy absent: plain NumPy
        def fft2(a):
            return xp.fft.fft2(a, axes=(-2, -1))

        def ifft2(a):
            return xp.fft.ifft2(a, axes=(-2, -1))

        return fft2, ifft2
