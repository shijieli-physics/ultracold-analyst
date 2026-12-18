"""Controlled example of paired arrival times with identical one-body data."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from .batch_processing import set_max_workers
from .txy692 import G2Processor_t, XYProcessor_t

SEED = 72
WINDOW = dict(t_range=(.29, .31), x_range=(-.006, .006), y_range=(-.006, .006))
DELTA = (200e-6, .011, .011)
BINS = 20
SAMPLES = ("paired", "shuffled")


def make_shots(seed=SEED):
    """Move each partner by 100 shots for the control. All event rows survive."""
    rng = np.random.default_rng(seed)

    def events(n):
        return rng.uniform([.295, -.005, -.005], [.305, .005, .005], size=(200, n, 3))

    first = events(50)
    partner = first.copy()
    partner[:, :, 0] += rng.normal(0, 5e-6, partner.shape[:2])
    partner[:, :, 1:] = events(50)[:, :, 1:]
    noise = events(400)
    return {
        name: np.concatenate([noise, first, np.roll(partner, shift, axis=0)], axis=1)
        for name, shift in zip(SAMPLES, (0, 100))
    }


def write_demo(directory):
    """Write only to a new directory so no unrelated shots can enter the analysis."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    for name, shots in make_shots().items():
        folder = root / name
        folder.mkdir()
        for i, shot in enumerate(shots):
            np.save(folder / f"shot_{i:03}.npy", shot, allow_pickle=False)


def analyze(folder):
    """Run the application's normal event readers, histograms and pair counter."""
    xy = XYProcessor_t(path=folder, bins=[30, 30], bins_t=100, endwith=".npy", **WINDOW)
    histograms = xy.run()
    g2 = G2Processor_t(delta=DELTA, path=folder, bins=BINS, k=1, cutoff=0,
                       dim=0, endwith=".npy", **WINDOW)
    delay, values, _, _ = g2.run()
    return histograms, delay, values, g2.g2_error_jackknife


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep the synthetic NPY files in a new folder")
    args = parser.parse_args()
    set_max_workers(1)
    with tempfile.TemporaryDirectory() as temp:
        root = args.output or Path(temp) / "events"
        if root.exists():
            parser.error("output already exists, choose a new directory")
        write_demo(root)
        ref = None
        for name in SAMPLES:
            hist, _, y, err = analyze(root / name)
            if ref is not None:
                for a, b in zip(ref, hist):
                    np.testing.assert_array_equal(a, b)
            ref = hist
            print(f"{name:8}  g2 (0–10 µs) = {y[0]:.4f} ± {err[0]:.4f} (shot jackknife)")
        print("Identical XY and arrival-time histograms. Synthetic timing pairs only.")


if __name__ == "__main__":
    main()
