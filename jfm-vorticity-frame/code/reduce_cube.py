"""Compute native Re_lambda = 613 conditional sums from a JHTDB xyz cutout."""

import argparse
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
SPACING = 2 * np.pi / 8192
MEAN_STRAIN_ENERGY = 1.4245 / (4 * 1.732e-4)
HALO = 8
FIELDS = ("n", "Bp", "A", "I", "T", "T_S2", "mP2")


def derivative(field, axis, order, spacing):
    if order == 1:
        weights = (4 / 5, -1 / 5, 4 / 105, -1 / 280)
        return (
            sum(
                w * (np.roll(field, -k, axis) - np.roll(field, k, axis))
                for k, w in enumerate(weights, 1)
            )
            / spacing
        )
    weights = (8 / 5, -1 / 5, 8 / 315, -1 / 560)
    pairs = sum(
        w * (np.roll(field, -k, axis) + np.roll(field, k, axis)) for k, w in enumerate(weights, 1)
    )
    return ((-205 / 72) * field + pairs) / spacing**2


def tensors(velocity, pressure, spacing):
    inside = (slice(HALO, -HALO),) * 3
    n = pressure[inside].size
    gradient = np.empty((n, 3, 3))
    hessian = np.empty_like(gradient)
    for i in range(3):
        for j in range(3):
            gradient[:, i, j] = derivative(velocity[..., i], j, 1, spacing)[inside].ravel()
        hessian[:, i, i] = derivative(pressure, i, 2, spacing)[inside].ravel()
        first = derivative(pressure, i, 1, spacing)
        for j in range(i + 1, 3):
            mixed = derivative(first, j, 1, spacing)[inside].ravel()
            hessian[:, i, j] = hessian[:, j, i] = mixed
    return gradient, hessian


def deviator(tensor):
    return tensor - tensor.trace(axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3


def accumulate(gradient, hessian, mean_energy=MEAN_STRAIN_ENERGY):
    strain = deviator((gradient + gradient.transpose(0, 2, 1)) / 2)
    h = deviator(hessian)
    omega = np.column_stack(
        [gradient[:, j, i] - gradient[:, i, j] for i, j in ((1, 2), (2, 0), (0, 1))]
    )
    omega2 = np.maximum(np.sum(omega**2, axis=1), 1.0e-300)
    e = omega / np.sqrt(omega2)[:, None]
    times_e = lambda tensor: np.einsum("nij,nj->ni", tensor, e)
    dot = lambda a, b: np.einsum("ni,ni->n", a, b)
    se, he = times_e(strain), times_e(h)
    alpha = dot(e, se)
    off = se - alpha[:, None] * e
    project = np.eye(3) - e[:, :, None] * e[:, None, :]
    plane = project @ strain @ project
    plane -= plane.trace(axis1=1, axis2=2)[:, None, None] * project / 2
    bp = -np.einsum("nij,nij->n", strain, h)
    axial = -1.5 * alpha * dot(e, he)
    in_plane = -np.einsum("nij,nij->n", plane, h)
    swing = -2 * dot(off, he)
    swing_s2 = -2 * dot(off, times_e(deviator(strain @ strain)))
    k = 0.5 * np.einsum("nij,nij->n", strain, strain) / mean_energy
    z = omega2 / (4 * mean_energy)
    r = k / np.maximum(z, 1.0e-30)
    cell = 6 * np.digitize(z, (0.5, 1, 2, 4, 8, 16)) + np.digitize(r, (0.25, 0.5, 1, 2, 4))
    return np.stack(
        [
            np.bincount(cell, value, minlength=42)
            for value in (None, bp, axial, in_plane, swing, swing_s2, alpha * omega2 / 4)
        ]
    )


def reduce(velocity, pressure, slab=4, spacing=SPACING, mean_energy=MEAN_STRAIN_ENERGY):
    if (
        pressure.ndim != 3
        or min(pressure.shape) <= 2 * HALO
        or velocity.shape != pressure.shape + (3,)
    ):
        raise ValueError("Expected p[x,y,z] and u[x,y,z,3] with an eight-point halo on each face")
    if slab < 1 or not np.isfinite(pressure).all() or not np.isfinite(velocity).all():
        raise ValueError("A positive slab size and complete finite fields are required")
    total = np.zeros((len(FIELDS), 42))
    for start in range(HALO, pressure.shape[0] - HALO, slab):
        stop = min(start + slab, pressure.shape[0] - HALO)
        region = slice(start - HALO, stop + HALO)
        arrays = tensors(velocity[region].astype(float), pressure[region].astype(float), spacing)
        total += accumulate(*arrays, mean_energy=mean_energy)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cube", required=True, help="Identifier in data/native.csv")
    parser.add_argument("--output", type=Path, help="Write the 42 computed rows as CSV")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as source:
        values = reduce(source["u"], source["p"])
    if args.output:
        with args.output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["cube", "cell", *FIELDS])
            for c, col in enumerate(values.T):
                writer.writerow([args.cube, c, int(col[0]), *col[1:]])
    with (DATA / "native.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["cube"] == args.cube]
    if len(rows) != 42:
        raise ValueError("Cube missing from the published native table")
    reference = np.array([[float(r[f]) for r in rows] for f in FIELDS])
    np.testing.assert_array_equal(values[0], reference[0])
    np.testing.assert_allclose(values[1:], reference[1:], rtol=1.0e-8, atol=1.0e-5)
    print(
        f"{args.cube}: {int(values[0].sum()):,} points, all 42 cell counts and six forcing sums verified"
    )


if __name__ == "__main__":
    main()
