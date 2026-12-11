"""Reconstruct interior pressure forcing from velocity and compare it with stored pressure."""

import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np
from scipy import fft

import pressure_operators as op

N = 224
CUTOFF = 3862 / 8192


def contract(a, b):
    return np.einsum("...ij,...ij->...", a, b)


def symmat(fields, sl):
    a = np.empty(fields[0, 0][sl].shape + (3, 3))
    for (i, j), v in fields.items():
        a[..., i, j] = a[..., j, i] = v[sl]
    return a


def hessian(p, sl):
    fields = {
        (i, j): op.d2(p, i) if i == j else op.d1(op.d1(p, i), j)
        for i in range(3)
        for j in range(i, 3)
    }
    return symmat(fields, sl)


def inner(margin):
    return (slice(margin, -margin),) * 3


def ft(values):
    return fft.rfftn(values, workers=op.W)


def inv(hat, n):
    return fft.irfftn(hat, s=(n, n, n), workers=op.W)


def force(ph, ball_complement, strain, margin):
    n = ph.shape[0]
    d = inv(ph * ball_complement, n)[inner(margin - 4)]
    return -contract(strain, hessian(d, inner(4)))


def coefficients(order):
    half = order // 2
    shift = np.arange(1, half + 1)
    delta = np.array(
        [
            (-1) ** (j + 1) * comb(order, half - j) / (j * comb(order, half))
            for j in range(1, half + 1)
        ]
    )
    return shift, delta, 2 * delta / shift


def axis_view(values, axis):
    shape = [1, 1, 1]
    shape[axis] = -1
    return values.reshape(shape)


def gradient_sources(uh, order, margin):
    n = len(uh[0])
    shift, c, _ = coefficients(order)
    waves = []
    for axis in range(3):
        freq = np.fft.rfftfreq(n) if axis == 2 else np.fft.fftfreq(n)
        wave = 2 * np.sin(2 * np.pi * freq[:, None] * shift) @ c / op.H
        waves.append(axis_view(wave, axis))

    def gradient(i, j):
        return inv(1j * waves[j] * uh[i], n)

    diag = [gradient(i, i) for i in range(3)]
    mean = sum(diag) / 3
    strain_sq = np.zeros_like(mean)
    rotation_sq = np.zeros_like(mean)
    s = np.empty((n - 2 * margin,) * 3 + (3, 3)) if order == 8 else None
    for i, d in enumerate(diag):
        shear = d - mean
        strain_sq += shear**2
        if s is not None:
            s[..., i, i] = shear[inner(margin)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = gradient(i, j), gradient(j, i)
        shear = (a + b) / 2
        strain_sq += 2 * shear**2
        rotation_sq += 0.5 * (a - b) ** 2
        if s is not None:
            s[..., i, j] = s[..., j, i] = shear[inner(margin)]
    return rotation_sq - strain_sq, s


def wave_grid(n):
    return [
        axis_view(2 * np.pi * f(n) / op.H, i)
        for i, f in enumerate((np.fft.fftfreq, np.fft.fftfreq, np.fft.rfftfreq))
    ]


def weighted_sources(u, k, side):
    n = len(k[0])
    pad = (n - side) // 2
    sl = (slice(pad, n - pad),) * 3
    idx = np.arange(side)
    t = np.clip(np.minimum(idx, side - 1 - idx) / 16, 0, 1)
    # Septic smoothstep and analytic spatial derivative, including the falling side.
    w = t**4 * (35 - 84 * t + 70 * t**2 - 20 * t**3)
    dw = 140 * t**3 * (1 - t) ** 3 * np.sign((side - 1) / 2 - idx) / (16 * op.H)
    w3 = np.prod(np.broadcast_arrays(*[axis_view(w, i) for i in range(3)]), axis=0)
    grad_w = []
    for j in range(3):
        grad_w.append(axis_view(dw, j) * axis_view(w, (j + 1) % 3) * axis_view(w, (j + 2) % 3))
    sub = u[sl].astype(float)
    sub -= sub.mean(axis=(0, 1, 2), keepdims=True)
    uh = [ft(np.pad(w3 * sub[..., i], pad)) for i in range(3)]
    deriv = [np.where(np.isclose(abs(v) * op.H, np.pi, rtol=0, atol=1e-14), 0.0, v) for v in k]

    def g(i, j):
        return inv(1j * deriv[j] * uh[i], n)[sl] - sub[..., i] * grad_w[j]

    diag = [g(i, i) for i in range(3)]
    tr = sum(diag) / 3
    strain = sum((d - tr) ** 2 for d in diag)
    rotation = np.zeros_like(strain)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b = g(i, j), g(j, i)
        rotation += 0.5 * (a - b) ** 2
        strain += 0.5 * (a + b) ** 2
    return ft(np.pad(rotation, pad)), -ft(np.pad(strain, pad))


def candidate(velocity, canvas, cycles_per_step):
    side = len(velocity)
    if velocity.shape != (side, side, side, 3) or canvas < side or (canvas - side) % 2:
        raise ValueError("The velocity input must be cubic and centred in the FFT box")
    if not 0 < cycles_per_step <= 0.5:
        raise ValueError("Expected a physical cutoff in cycles per grid interval")
    halo = (canvas - side) // 2
    padded = np.pad(velocity, ((halo, halo),) * 3 + ((0, 0),))
    k = wave_grid(canvas)
    k2 = sum(v * v for v in k)
    keep = np.sqrt(k2) * op.H / (2 * np.pi) < cycles_per_step
    k2[0, 0, 0] = np.inf
    rotation, strain = weighted_sources(padded, k, side)
    return -rotation * keep / k2, -strain * keep / k2


def norm(x):
    return float(np.mean(x * x))


def window_terms(side, width):
    idx = np.arange(side)
    t = np.clip(np.minimum(idx, side - 1 - idx) / width, 0, 1)
    w = t**4 * (35 - 84 * t + 70 * t**2 - 20 * t**3)
    dw = 140 * t**3 * (1 - t) ** 3 * np.sign((side - 1) / 2 - idx) / (width * op.H)
    weights = [axis_view(w, j) for j in range(3)]
    window = weights[0] * weights[1] * weights[2]
    derivatives = [axis_view(dw, j) * weights[(j + 1) % 3] * weights[(j + 2) % 3] for j in range(3)]
    return window, derivatives


def stress_projection(u, window, k, k2, mask, phase):
    correction = np.zeros_like(mask, dtype=complex)
    pad = (N - len(u)) // 2
    for i in range(3):
        for j in range(i, 3):
            rounding = (u[..., i] * u[..., j]).astype(float) - u[..., i].astype(float) * u[..., j]
            correction -= (1 if i == j else 2) * k[i] * k[j] * ft(np.pad(window * rounding, pad))
    return correction * phase * mask / k2


def fields(u, cutoff):
    k = wave_grid(N)
    k2 = sum(z**2 for z in k)
    mask = np.sqrt(k2) * op.H / (2 * np.pi) < cutoff
    k2[0, 0, 0] = np.inf
    mean = u.mean(axis=(0, 1, 2), dtype=np.float64)
    window, dw = window_terms(192, 16)
    # Window evaluated at the shifted sampling locations on the old local canvas.
    i = np.arange(192, dtype=float) + 0.5
    t = np.clip(np.minimum(i, 191 - i) / 16, 0, 1)
    w = t**4 * (35 - 84 * t + 70 * t * t - 20 * t**3)
    wshift = w[:, None, None] * w[None, :, None] * w[None, None, :]
    dh = np.zeros_like(k2, dtype=complex)
    shifted = np.empty_like(u)
    shift = np.exp(0.5j * op.H * sum(k))
    no_nyquist = np.ones(mask.shape, dtype=bool)
    no_nyquist[N // 2, :, :] = False
    no_nyquist[:, N // 2, :] = False
    no_nyquist[:, :, N // 2] = False
    for j in range(3):
        fluct = u[..., j].astype(float) - mean[j]
        h = ft(np.pad(window * fluct, 16))
        deriv = np.where(np.isclose(abs(k[j]) * op.H, np.pi, rtol=0, atol=1e-14), 0.0, k[j])
        dh += ft(np.pad(inv(1j * deriv * h, N)[inner(16)] - fluct * dw[j], 16))
        shifted[..., j] = (inv(h * no_nyquist * shift, N)[inner(16)] + mean[j]).astype("float32")
    drift = 2j * sum(m * z for m, z in zip(mean, k)) * dh * mask / k2
    unshifted = stress_projection(u, window, k, k2, mask, 1.0)
    shifted_term = stress_projection(shifted, wshift, k, k2, mask, np.conj(shift))
    base = sum(candidate(u, N, cutoff))
    return [ft(inv(x, N)[inner(16)]) for x in (base, unshifted, drift, shifted_term)]


def run(u, p, cutoff=None, radii=range(1, 33)):
    if cutoff is None:
        cutoff = CUTOFF
    baseline, stress, bulk, shift = fields(u, cutoff)
    ph = ft(p.astype(float) - float(p.flat[0]))
    diff = ph - baseline
    _, s = gradient_sources([ft(u[..., i].astype(float)) for i in range(3)], 8, 40)
    rows = []
    for r in radii:
        ball = 1 - op.ball_kernel_hat(192, r)
        ref, res, un, drift, sh = [force(x, ball, s, 40) for x in (ph, diff, stress, bulk, shift)]
        remaining = res - 0.5 * un
        half_bulk = remaining - 0.125 * drift
        rows.append(
            dict(
                r_grid=r,
                ref_ms=norm(ref),
                base_ms=norm(res),
                half=norm(remaining),
                half_bulk=norm(half_bulk),
                paired_bulk=norm(half_bulk - 0.5 * sh),
                archive_gram=[
                    [float(np.mean(a * b)) for b in (un, drift, sh)] for a in (un, drift, sh)
                ],
                archive_cross=[float(np.mean(a * res)) for a in (un, drift, sh)],
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cube", required=True, help="Main cube ID")
    parser.add_argument("--radii", nargs="+", type=int, default=list(range(1, 33)))
    args = parser.parse_args()
    if any(r < 1 or r > 32 for r in args.radii):
        parser.error("Radius must be an integer from 1 to 32")
    with np.load(args.input, allow_pickle=False) as f:
        u, p = f["u"], f["p"]
    if p.shape != (192,) * 3 or u.shape != p.shape + (3,) or u.dtype != np.float32:
        raise ValueError("Expected a native 192-cubed cutout with binary32 velocity")
    if not np.isfinite(p).all() or not np.isfinite(u).all():
        raise ValueError("Incomplete cutout")
    archive = Path(__file__).resolve().parents[1] / "data/source_error.csv"
    with archive.open() as stream:
        records = {
            int(z["radius_grid"]): z for z in csv.DictReader(stream) if z["cube"] == args.cube
        }
    print("radius_grid,stored_interior_ms,physical_error_ms,adjusted_total_error_ms")
    for row in run(u, p, radii=args.radii):
        radius = row["r_grid"]
        computed = [row["ref_ms"], row["base_ms"], row["half_bulk"]]
        expected = [
            float(records[radius][k])
            for k in ("stored_interior_ms", "physical_error_ms", "adjusted_total_error_ms")
        ]
        np.testing.assert_allclose(computed, expected, rtol=1e-8)
        print(radius, *computed, sep=",")


if __name__ == "__main__":
    main()
