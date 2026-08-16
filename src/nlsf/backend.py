"""Backend selection: run the exact same code on CPU (NumPy) or GPU (CuPy).

The whole solver is written against a single array module ``xp``. Swapping
NumPy for CuPy moves every operation to the GPU with no other code changes.

Notes for GPU users
-------------------
The RTX 2060 (Turing, compute 7.5) is *fast at FP32 and slow at FP64*. Its
double-precision throughput is roughly 1/32 of its single-precision throughput.
For this reason the default GPU dtype is ``float32``. If you need the extra
precision (e.g. tight energy-conservation studies) pass ``dtype="float64"``,
but expect a large slowdown on this card.
"""
from __future__ import annotations


def get_backend(device: str = "cpu"):
    """Return ``(xp, device)`` where ``xp`` is NumPy or CuPy.

    Parameters
    ----------
    device : {"cpu", "gpu", "auto"}
        "auto" uses the GPU if CuPy imports successfully, else falls back to CPU.
    """
    if device in ("gpu", "auto"):
        try:
            import cupy as xp  # type: ignore
            return xp, "gpu"
        except Exception:
            if device == "gpu":
                raise RuntimeError(
                    "device='gpu' requested but CuPy is not available. "
                    "Install the wheel matching your CUDA toolkit, e.g. "
                    "`pip install cupy-cuda12x`, or use device='cpu'."
                )
    import numpy as xp
    return xp, "cpu"


def to_numpy(a):
    """Copy an array back to host memory as a NumPy array (works for both)."""
    try:
        import cupy as cp  # type: ignore
        if isinstance(a, cp.ndarray):
            return cp.asnumpy(a)
    except Exception:
        pass
    import numpy as np
    return np.asarray(a)
