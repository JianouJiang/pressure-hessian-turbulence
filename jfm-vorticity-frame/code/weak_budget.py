"""Raw-field reproduction of the two constant weak budgets using the gradient equation."""

from fractions import Fraction
from math import factorial
from pathlib import Path
import argparse
import csv
import json
from reduce_cube import MEAN_STRAIN_ENERGY, SPACING

import numpy as np
from scipy.ndimage import correlate1d

ORDERS = (8, 6, 12, 16)
TESTS = ((2.0, 4.0, 0.5, 1.0), (2.0, 8.0, 0.25, 1.0))


def weights(radius, deriv):
    nodes = list(range(-radius, radius + 1))
    result = []
    # Lagrange cardinal polynomials at unit spacing. All arithmetic here is exact.
    for i in nodes:
        poly = [Fraction(1)]
        for j in nodes:
            if j == i:
                continue
            nxt = [Fraction(0)] * (len(poly) + 1)
            for n, c in enumerate(poly):
                nxt[n] -= j * c / (i - j)
                nxt[n + 1] += c / (i - j)
            poly = nxt
        result.append(poly[deriv] * factorial(deriv))
    for deg in range(len(nodes)):
        assert sum(c * k**deg for c, k in zip(result, nodes)) == (
            factorial(deg) if deg == deriv else 0
        )
    return np.array(result, float)


def derivative(a, axis, c, h, power):
    return correlate1d(a, c, axis=axis, mode="wrap") / h**power


def drift_arrays(u, p, h, nu, order):
    rad = order // 2
    c1, c2, c3 = (weights(rad, m) for m in (1, 2, 3))

    def diff(a, j, c, n):
        return derivative(a, j, c, h, n)

    sl = (slice(8, -8),) * 3
    wide = (slice(6, -6),) * 3
    n = len(p) - 16
    G = np.empty((n + 4,) * 3 + (3, 3))
    linear = np.empty((n,) * 3 + (3, 3))
    for i in range(3):
        field = u[..., i].astype(float)
        second = [diff(field, j, c2, 2) for j in range(3)]
        for j in range(3):
            G[..., i, j] = diff(field, j, c1, 1)[wide]
            if order <= 8:
                dg = diff(sum(second), j, c1, 1)
            else:
                dg = diff(field, j, c3, 3) + diff(
                    sum(second[k] for k in range(3) if k != j), j, c1, 1
                )
            linear[..., i, j] = nu * dg[sl]
    field = p.astype(float)
    for i in range(3):
        linear[..., i, i] -= diff(field, i, c2, 2)[sl]
        for j in range(i):
            hij = diff(diff(field, i, c1, 1), j, c1, 1)[sl]
            linear[..., i, j] -= hij
            linear[..., j, i] -= hij
    return G, linear


def coords(a, om, ks):
    s = (a + a.swapaxes(-1, -2)) * 0.5
    s = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3
    w = np.stack(
        [
            a[..., 2, 1] - a[..., 1, 2],
            a[..., 0, 2] - a[..., 2, 0],
            a[..., 1, 0] - a[..., 0, 1],
        ],
        axis=-1,
    )
    z = np.einsum("...i,...i->...", w, w) / (2 * om)
    k = np.einsum("...ij,...ij->...", s, s) / (2 * ks)
    return z, k, w, s


def smooth(q, a, b):
    logwidth = np.log10(b) - np.log10(a)
    frac = np.clip((np.log10(np.maximum(q, 1e-80)) - np.log10(a)) / logwidth, 0, 1)
    return frac**2 * (3 - 2 * frac), 6 * frac * (1 - frac) / (logwidth * np.log(10))


def mask_and_logderivs(z, k, test):
    lo, hi, rl, rh = test
    v, dv = smooth(z, lo, hi)
    f, df = smooth(k / np.maximum(z, 1e-80), rh, rl)
    return v * f, dv * f, v * df


def face_flux(mask, u, h):
    # mask and velocity extend two cells on either side of all deciding centres.
    out = np.zeros(2)
    n = len(mask) - 4
    for axis in range(3):
        f = np.moveaxis(mask * u[..., axis], axis, 0)[:, 2:-2, 2:-2]
        low = f[:4].mean(axis=(1, 2))
        high = f[-4:].mean(axis=(1, 2))
        delta = high - low
        out[0] += np.mean(delta[1:3]) / (n * h)
        out[1] += np.dot([-1.0, 9.0, 9.0, -1.0], delta) / (16 * n * h)
    return out


def reduce(u, G, linear, h, om, ks, order, exact_rate=None):
    cut = (slice(2, -2),) * 3
    n = len(linear)
    count = n**3
    gc = G[cut]
    flux = np.zeros((2, 2))
    fd = np.zeros((2, 2))
    gdiv = np.zeros(2)
    metric_error = metric_ref = 0.0
    if order == 8:
        all_masks = np.zeros((2,) + (n + 4,) * 3)
    for lo in range(0, n, 6):
        sl = slice(lo, min(lo + 6, n))
        A = gc[sl]
        tr = np.trace(A, axis1=-2, axis2=-1)
        J = A - tr[..., None, None] * np.eye(3) / 3
        D = linear[sl] - J @ J
        if exact_rate is not None:
            metric_error += np.sum((D - exact_rate[sl]) ** 2)
            metric_ref += np.sum(exact_rate[sl] ** 2)
        z, k, w, s = coords(A, om, ks)
        dw = np.stack(
            [
                D[..., 2, 1] - D[..., 1, 2],
                D[..., 0, 2] - D[..., 2, 0],
                D[..., 1, 0] - D[..., 0, 1],
            ],
            axis=-1,
        )
        lz = np.einsum("...i,...i->...", w, dw) / (om * np.maximum(z, 1e-80))
        lk = np.einsum("...ij,...ij->...", s, D) / (ks * np.maximum(k, 1e-80))
        for j, test in enumerate(TESTS):
            weight, uz, ur = mask_and_logderivs(z, k, test)
            flux[j] += [(uz * lz).sum(), (ur * (lk - lz)).sum()]
            gdiv[j] += (weight * tr).sum()
        if order == 8:
            for t, dt in enumerate((2e-6, 1e-6)):
                zp, kp, _, _ = coords(A + dt * D, om, ks)
                zm, km, _, _ = coords(A - dt * D, om, ks)
                for j, test in enumerate(TESTS):
                    fp = mask_and_logderivs(zp, kp, test)[0]
                    fm = mask_and_logderivs(zm, km, test)[0]
                    fd[j, t] += np.sum(fp - fm) / (2 * dt)
    out = dict(
        coordinates=(flux / count).tolist(),
        divergence=(gdiv / count).tolist(),
        points=count,
    )
    if order == 8:
        for lo in range(0, n + 4, 6):
            sl = slice(lo, lo + 6)
            z, k, _, _ = coords(G[sl], om, ks)
            for j, test in enumerate(TESTS):
                all_masks[j, sl] = mask_and_logderivs(z, k, test)[0]
        out.update(
            face_flux=[
                face_flux(m, u[6:-6, 6:-6, 6:-6], h).tolist() for m in all_masks
            ],
            finite_difference=(fd / count).tolist(),
        )
    if exact_rate is not None:
        out["manufactured_rel_rms"] = float(np.sqrt(metric_error / metric_ref))
    return out


def manufactured():
    m = 48
    h = 2 * np.pi / m
    nu = 0.047
    x, y, z = np.meshgrid(*(np.arange(m) * h,) * 3, indexing="ij")
    sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    u = np.stack([sx * cy, -cx * sy, np.zeros_like(z)], -1)
    p = (np.cos(2 * x) + np.cos(2 * y)) / 4
    G = np.zeros(x.shape + (3, 3))
    G[..., 0, 0] = cx * cy
    G[..., 0, 1] = -sx * sy
    G[..., 1, 0] = sx * sy
    G[..., 1, 1] = -cx * cy
    Dt = -2 * nu * G
    a = -u[..., 0] * sx * cy - u[..., 1] * cx * sy
    b = -u[..., 0] * cx * sy - u[..., 1] * sx * cy
    Dt[..., 0, 0] += a
    Dt[..., 1, 1] -= a
    Dt[..., 0, 1] += b
    Dt[..., 1, 0] -= b
    result = {}
    for o in ORDERS:
        g, l = drift_arrays(u, p, h, nu, o)
        ref = Dt[8:-8, 8:-8, 8:-8]
        report = reduce(u, g, l, h, 0.5, 0.25, o, ref)
        assert report["manufactured_rel_rms"] < 5e-5
        if o == 8:
            badg, badl = drift_arrays(u, -p, h, nu, o)
            bad = reduce(u, badg, badl, h, 0.5, 0.25, o, ref)
            assert bad["manufactured_rel_rms"] > 0.5
            report["reversed_pressure_rel_rms"] = bad["manufactured_rel_rms"]
        result[str(o)] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--cube")
    parser.add_argument("--order", choices=ORDERS, default=8, type=int)
    args = parser.parse_args()
    if args.control:
        print(json.dumps(manufactured(), indent=2))
        return
    if not args.input or not args.cube:
        parser.error("Supply --input and --cube, or --control")
    with (Path(__file__).resolve().parents[1] / "data/budget_flux.csv").open() as f:
        rows = sorted(
            (
                r
                for r in csv.DictReader(f)
                if r["cube"] == args.cube and int(r["order"]) == args.order
            ),
            key=lambda r: int(r["test"]),
        )
    if len(rows) != 2:
        parser.error("Cube is absent from data/budget_flux.csv")
    with np.load(args.input, allow_pickle=False) as f:
        u, p = f["u"], f["p"]
    if (
        p.shape != (192,) * 3
        or u.shape != p.shape + (3,)
        or not np.isfinite(u).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected a complete native 192-cubed cutout")
    g, l = drift_arrays(u, p, SPACING, 1.732e-4, args.order)
    result = reduce(
        u, g, l, SPACING, 2 * MEAN_STRAIN_ENERGY, MEAN_STRAIN_ENERGY, args.order
    )
    np.testing.assert_allclose(
        result["coordinates"],
        [[float(r["enstrophy_flux"]), float(r["strain_ratio_flux"])] for r in rows],
        rtol=1e-7,
        atol=1e-10,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
