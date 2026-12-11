"""Rebuild one side of the Reynolds-number comparison from a native xyz cutout."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import fft

from reduce_cube import DATA, SPACING, accumulate, reduce

ETA = 1.3819e-3


def matched(velocity, pressure):
    n = len(pressure)
    step = 1.06 * ETA / SPACING
    margin = int(np.ceil(8 * step))
    interior = (slice(margin, -margin),) * 3
    k = np.arange(n) * np.pi / n
    band = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2) * (
        ETA / SPACING
    ) ** 2 <= 2.79**2
    first = (
        2
        * sum(c * np.sin(j * step * k) for j, c in enumerate((4 / 5, -1 / 5, 4 / 105, -1 / 280), 1))
        / (step * SPACING)
    )
    second = (
        -205 / 72
        + 2
        * sum(c * np.cos(j * step * k) for j, c in enumerate((8 / 5, -1 / 5, 8 / 315, -1 / 560), 1))
    ) / (step * SPACING) ** 2

    def derivative(coeff, orders):
        a = coeff
        for axis, order in enumerate(orders):
            if order:
                shape = [1] * 3
                shape[axis] = -1
                a = a * (first if order == 1 else second).reshape(shape)
        for axis, order in enumerate(orders):
            if order == 1:
                a = np.roll(-a, -1, axis=axis)
                last = [slice(None)] * 3
                last[axis] = -1
                a[tuple(last)] = 0
                a = fft.idst(a, type=2, norm="ortho", axis=axis)
            else:
                a = fft.idct(a, type=2, norm="ortho", axis=axis)
        return a[interior].ravel()

    count = (n - 2 * margin) ** 3
    axes = np.eye(3, dtype=int)
    gradient, hessian = (np.empty((count, 3, 3)) for _ in range(2))
    for i in range(3):
        low = fft.dctn(velocity[..., i].astype(float), norm="ortho") * band
        for j in range(3):
            gradient[:, i, j] = derivative(low, axes[j])
    low = fft.dctn(pressure.astype(float), norm="ortho") * band
    for i in range(3):
        for j in range(i, 3):
            hessian[:, i, j] = hessian[:, j, i] = derivative(low, axes[i] + axes[j])
    result = np.zeros((7, 42))
    for start in range(0, count, 50_000):
        part = slice(start, start + 50_000)
        result += accumulate(gradient[part], hessian[part])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--cube", required=True)
    args = parser.parse_args()
    with (DATA / "transfer.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["cube"] == args.cube]
    if len(rows) != 3:
        parser.error("Expected one of the 60 cube IDs in data/transfer.csv")
    with np.load(args.input, allow_pickle=False) as source:
        u, p = source["u"], source["p"]
    if (
        p.shape != (192,) * 3
        or u.shape != p.shape + (3,)
        or not np.isfinite(p).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Expected complete native 192-cubed fields")
    if rows[0]["sample"] == "target_2550":
        values = reduce(u, p, spacing=2 * np.pi / 32768, mean_energy=1.2739 / (4 * 1.10555e-5))
    else:
        values = matched(u, p)
    expected = np.array([[float(r[k]) for r in rows] for k in ("n", "T", "T_S2", "mP2")])
    values = values[[0, 4, 5, 6], 18:21]
    np.testing.assert_array_equal(values[0], expected[0])
    np.testing.assert_allclose(values[1:], expected[1:], rtol=1.0e-8, atol=1.0e-5)
    print(f"{args.cube}: verified counts and swing components in all three transfer cells")


if __name__ == "__main__":
    main()
