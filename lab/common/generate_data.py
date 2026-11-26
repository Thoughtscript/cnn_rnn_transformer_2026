"""Generate reproducible synthetic CSVs for the experiments."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def forecast_data(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(1200)
    values = (0.004 * t + 0.9 * np.sin(2 * np.pi * t / 24)
              + 0.4 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.12, len(t)))
    shifted = values.copy()
    shifted[960:] += 2.5
    return np.column_stack((t, values, shifted))


def image_data(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for task in ("shape", "position"):
        for split, count in (("train", 600), ("validation", 200), ("test", 200)):
            for i in range(count):
                label = i % 2
                image = np.zeros((16, 16), dtype=np.float32)
                if task == "shape":
                    # The test set moves the pattern to locations not seen in training.
                    center = rng.integers(3, 5) if split == "test" else rng.integers(7, 10)
                    if label == 0:
                        image[center - 2:center + 3, center] = 1
                    else:
                        image[center, center - 2:center + 3] = 1
                    image += rng.normal(0, 0.08, image.shape)
                else:
                    # All patterns remain away from the boundary, making global pooling
                    # invariant to their horizontal translation.
                    col = rng.integers(3, 6) if label == 0 else rng.integers(10, 13)
                    image[6:10, col] = 1
                rows.append([task, split, label, *image.ravel()])
    return rows


def sequence_data(seed=43):
    rng = np.random.default_rng(seed)
    rows = []
    for split, count, length in (("train", 1600, 16), ("validation", 400, 16),
                                 ("test", 400, 16), ("long_test", 400, 32)):
        for i in range(count):
            label = i % 2
            first, second = sorted(rng.choice(length, size=2, replace=False))
            values = rng.normal(0, 0.05, length)
            values[first], values[second] = (1, -1) if label else (-1, 1)
            rows.append([split, label, length, *values, *([""] * (32 - length))])
    return rows


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    np.savetxt(DATA / "sales.csv", forecast_data(), delimiter=",",
               header="time,value,shifted_value", comments="", fmt=["%d", "%.8f", "%.8f"])
    import csv

    with (DATA / "images.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "split", "label", *[f"pixel_{i}" for i in range(256)]])
        writer.writerows(image_data())
    with (DATA / "sequences.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "label", "length", *[f"value_{i}" for i in range(32)]])
        writer.writerows(sequence_data())
    print(f"Generated sales, images, and sequences CSVs in {DATA}")


if __name__ == "__main__":
    main()
