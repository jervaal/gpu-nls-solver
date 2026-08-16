#!/usr/bin/env python3
"""Example: spectral simulation + live vortex tracking.

Runs the spectral solver above the critical velocity, tracks the shed vortices,
and prints a short summary. Add ``--device gpu`` on a machine with CuPy.

    python examples/spectral_with_tracking.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from nlsf import NLSSpectral
from nlsf.vortex import VortexTracker


def main(device="cpu"):
    N, a = 256, 5.0
    sim = NLSSpectral(N=N, dt=0.02, v0=0.9, radius=a,
                      sponge_width=24, sponge_strength=0.6, device=device)

    # ignore spurious defects inside a dilated obstacle disk
    ii, kk = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    exclude = ((ii - N / 2) ** 2 + (kk - N / 2) ** 2) <= (a + 3) ** 2
    tracker = VortexTracker(max_link_dist=8.0, exclude_mask=exclude)

    sim.run(2000, record_every=4,
            on_record=lambda step, s: tracker.update(s.phase(), s.t))

    trajs = tracker.trajectories(min_len=10)
    print(f"device               : {sim.device}")
    print(f"vortices present now : {tracker.count()}  (net charge {tracker.net_charge()})")
    print(f"persistent tracks    : {len(trajs)}")
    if trajs:
        longest = max(trajs.values(), key=len)
        print(f"longest track        : {len(longest)} frames")


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    main(dev)
