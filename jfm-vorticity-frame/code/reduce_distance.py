"""Check signed swing sums on the central 160³ sites of one native 320³ cutout."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import fft

import pressure_operators as op
from reduce_cube import MEAN_STRAIN_ENERGY
from source_reconstruction import hessian

CELLS = (18, 19, 20)
HALO = (slice(76, -76),) * 3
TRIM = (slice(4, -4),) * 3


def geometry(velocity):
    grad = np.empty((160**3, 3, 3))
    for i in range(3):
        values = velocity[HALO + (i,)].astype(float)
        for j in range(3):
            grad[:, i, j] = op.d1(values, j)[TRIM].ravel()
    cell = np.empty(len(grad), int)
    axis = np.empty((len(grad), 3))
    transverse = np.empty_like(axis)
    for start in range(0, len(grad), 100_000):
        sl = slice(start, start + 100_000)
        g = grad[sl]
        strain = (g + g.transpose(0, 2, 1)) / 2
        strain -= np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        w = np.column_stack(
            [g[:, j, i] - g[:, i, j] for i, j in ((1, 2), (2, 0), (0, 1))]
        )
        w2 = (w * w).sum(axis=1)
        e = w / np.sqrt(np.maximum(w2, 1e-300))[:, None]
        se = np.einsum("nij,nj->ni", strain, e)
        axis[sl] = e
        transverse[sl] = se - (se * e).sum(axis=1)[:, None] * e
        z = w2 / (4 * MEAN_STRAIN_ENERGY)
        k = np.sum(strain * strain, axis=(1, 2)) / (2 * MEAN_STRAIN_ENERGY)
        cell[sl] = 6 * np.digitize(z, [0.5, 1, 2, 4, 8, 16]) + np.digitize(
            k / np.maximum(z, 1e-30), [0.25, 0.5, 1, 2, 4]
        )
    return axis, transverse, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--cube", required=True)
    parser.add_argument(
        "--radii",
        nargs="+",
        type=int,
        help="Grid radii from data/swing_distance.csv; default all",
    )
    args = parser.parse_args()
    with (Path(__file__).resolve().parents[1] / "data/swing_distance.csv").open() as f:
        rows = {
            (int(r["radius_grid"]), int(r["cell"])): r
            for r in csv.DictReader(f)
            if r["cube"] == args.cube
        }
    radii = sorted({r for r, c in rows}) if args.radii is None else args.radii
    if not rows or any((r, CELLS[0]) not in rows for r in radii):
        parser.error("Choose a wide cube and radii from data/swing_distance.csv")
    with np.load(args.input, allow_pickle=False) as f:
        pressure = f["p"].astype(float)
        velocity = f["u"]
    if (
        pressure.shape != (320,) * 3
        or velocity.shape != pressure.shape + (3,)
        or not np.isfinite(velocity).all()
        or not np.isfinite(pressure).all()
    ):
        raise ValueError("Expected a complete 320³ native cube")
    axis, transverse, cell = geometry(velocity)
    del velocity

    def sums(field):
        h = hessian(field, TRIM).reshape(-1, 3, 3)
        swing = -2 * np.einsum("ni,nij,nj->n", transverse, h, axis)
        return np.bincount(cell, weights=swing, minlength=42)

    counts = np.bincount(cell, minlength=42)
    total = sums(pressure[HALO])
    spectrum = fft.rfftn(pressure - pressure.flat[0], workers=op.W)
    for r in radii:
        interior = fft.irfftn(
            spectrum * (1 - op.ball_kernel_hat(320, r)), s=pressure.shape, workers=op.W
        )
        result = sums(interior[HALO])
        del interior
        for c in CELLS:
            row = rows[r, c]
            assert counts[c] == int(row["n"])
            np.testing.assert_allclose(
                [total[c], result[c]],
                [float(row["total_sum"]), float(row["interior_sum"])],
                rtol=2e-7,
                atol=1e-4,
            )
    print(f"Verified {len(radii)} radii in all three primary cells for {args.cube}.")


if __name__ == "__main__":
    main()
