"""Score the two released local pressure-Hessian models on one Re_lambda = 613 cube."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from local_basis import features
from reduce_cube import DATA, HALO, SPACING, deviator, tensors

TAU = np.sqrt(1.732e-4 / 1.4245)
TRI = np.triu_indices(3)


def weights():
    result = []
    for version in ("original", "adjusted"):
        for seed in (104120, 104121, 104122):
            path = DATA.parent / "models" / version / f"dns_{seed}_best.npz"
            with np.load(path, allow_pickle=False) as packed:
                result.append({k: v.astype(float) for k, v in packed.items()})
    return result


def prediction(invariants, basis, model):
    q = (np.sign(invariants) * np.log1p(abs(invariants)) - model["mean"]) / model["std"]
    for layer in (0, 2, 4):
        q = q @ model[f"{layer}.weight"].T + model[f"{layer}.bias"]
        q *= expit(q)
    coeff = (q @ model["6.weight"].T + model["6.bias"]) / model["norm"]
    upper = np.einsum("nmb,nb->nm", basis, coeff)
    matrix = np.empty((len(q), 3, 3))
    matrix[:, TRI[0], TRI[1]] = matrix[:, TRI[1], TRI[0]] = upper
    return matrix


def score(velocity, pressure, models):
    sums = np.zeros((8, 42))
    for i in range(HALO, len(pressure) - HALO):
        sl = slice(i - HALO, i + HALO + 1)
        g, h = tensors(velocity[sl].astype(float), pressure[sl].astype(float), SPACING)
        # Model training and scoring use binary32 dimensionless inputs.
        g = deviator(g * TAU).astype("f4").astype(float)
        h = deviator(h * TAU**2).astype("f4").astype(float)
        strain = deviator((g + g.swapaxes(1, 2)) / 2)
        w = np.stack([g[:, j, k] - g[:, k, j] for j, k in ((2, 1), (0, 2), (1, 0))], axis=1)
        w2 = np.einsum("ni,ni->n", w, w)
        e = w / np.sqrt(np.maximum(w2, 1e-300))[:, None]
        se = np.einsum("nij,nj->ni", strain, e)
        alpha = np.einsum("ni,ni->n", se, e)
        off = se - alpha[:, None] * e
        z = w2  # 2 <Omega> tau_eta^2 = 1 for these DNS constants.
        r = 2 * np.einsum("nij,nij->n", strain, strain) / np.maximum(z, 1e-100)
        cell = 6 * np.digitize(z, (0.5, 1, 2, 4, 8, 16)) + np.digitize(r, (0.25, 0.5, 1, 2, 4))
        inv, basis = features(g)

        def swing(tensor):
            return -2 * np.einsum("ni,nij,nj->n", off, tensor, e)

        observed = swing(h)
        residuals = [observed - swing(prediction(inv, basis, model)) for model in models]
        for idx, values in enumerate([None, alpha * w2 / 4, *residuals]):
            sums[idx] += np.bincount(cell, values, minlength=42)
    return sums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cube", required=True)
    args = parser.parse_args()
    with (DATA / "calibration.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["cube"] == args.cube]
    if len(rows) != 42:
        parser.error("Expected one of the 20 cube IDs in data/calibration.csv")
    with np.load(args.input, allow_pickle=False) as f:
        u, p = f["u"], f["p"]
    if (
        p.shape != (192,) * 3
        or u.shape != p.shape + (3,)
        or not np.isfinite(p).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Expected complete native 192-cubed fields")
    actual = score(u, p, weights())
    names = [
        "n",
        "mP2",
        *[f"{v}_{s}" for v in ("original", "adjusted") for s in (104120, 104121, 104122)],
    ]
    expected = np.array([[float(r[field]) for r in rows] for field in names])
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1:], expected[1:], rtol=2e-6, atol=2e-6)
    print(f"{args.cube}: six predictor residuals and stretching verified in all 42 cells")


if __name__ == "__main__":
    main()
