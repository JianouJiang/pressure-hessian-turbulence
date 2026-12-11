"""Free-space band-limited pressure potentials from the two physical Poisson sources."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy import fft, special
from source_reconstruction import (
    weighted_sources,
    wave_grid,
    gradient_sources,
    ft,
    inv,
    force,
    op,
)

CUTOFF = 3862 / 8192
RADII = [1, 2, 3, 4]


def crop(a, side):
    margin = (len(a) - side) // 2
    assert margin >= 0 and len(a) - side == 2 * margin
    return a if margin == 0 else a[margin:-margin, margin:-margin, margin:-margin]


def green_values(distance_in_steps, spacing, cutoff):
    radius = np.asarray(distance_in_steps, float)
    z = 2 * np.pi * cutoff * radius
    return np.divide(
        -(spacing**2) * special.sici(z)[0],
        2 * np.pi**2 * radius,
        out=np.full_like(radius, -(spacing**2) * cutoff / np.pi),
        where=radius != 0,
    )


def embedded_kernel(source_side, target_side, spacing, cutoff):
    # For even, centred inputs, the furthest Cartesian displacement is
    # (source_side+target_side)/2-1, strictly less than half the embedding width.
    width = fft.next_fast_len(source_side + target_side)
    if width % 2:
        width += 1
    coords = (
        np.minimum(np.arange(width), width - np.arange(width)).astype(np.int32) ** 2
    )
    lookup = green_values(
        np.sqrt(np.arange(3 * int(coords.max()) + 1)), spacing, cutoff
    )
    vals = lookup[coords[:, None, None] + coords[None, :, None] + coords[None, None, :]]
    return fft.rfftn(vals, workers=op.W).real.copy(), width


def convolve(source, kernel, width, target_side):
    pad = (width - len(source)) // 2
    assert 2 * pad + len(source) == width
    hat = fft.rfftn(np.pad(source, pad), workers=op.W)
    hat *= kernel
    return crop(fft.irfftn(hat, s=(width,) * 3, workers=op.W), target_side).copy()


def controls():
    side = 80
    target = 28
    n = 80
    k, width = embedded_kernel(side, target, 1.0, CUTOFF)
    x = np.arange(n) - n // 2
    rr = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    errors = {}
    for sig, amp in [(3.0, 1.0), (4.0, -0.6)]:
        q = amp * np.exp(-(rr**2) / (2 * sig**2))
        exact = (
            -amp
            * np.sqrt(np.pi / 2)
            * sig**3
            * np.divide(
                special.erf(rr / (np.sqrt(2) * sig)),
                rr,
                out=np.full_like(rr, np.sqrt(2 / np.pi) / sig),
                where=rr != 0,
            )
        )
        expected = crop(exact, target)
        predicted = convolve(q, k, width, target)
        errors[str(sig)] = float(
            np.linalg.norm(predicted - expected) / np.linalg.norm(expected)
        )
        assert errors[str(sig)] < 1.0e-9
        fault = float(
            np.linalg.norm(1.1 * predicted - expected) / np.linalg.norm(expected)
        )
        assert 0.09999 < fault < 0.10001
    charges = [((1, 2, 3), 1.0), ((73, 65, 78), -0.7), ((40, 45, 37), 0.3)]
    q = np.zeros((side,) * 3)
    for ix, a in charges:
        q[ix] = a
    pred = convolve(q, k, width, target)
    coords = np.indices((target,) * 3) + (side - target) // 2
    exact = np.zeros_like(pred)
    for ix, a in charges:
        exact += a * green_values(
            np.sqrt(sum((coords[j] - ix[j]) ** 2 for j in range(3))), 1.0, CUTOFF
        )
    errors["offcentre_max_abs"] = float(abs(exact - pred).max())
    assert errors["offcentre_max_abs"] < 2e-14
    errors["amplitude_fault_relative"] = fault
    return errors


def mean_square(x):
    return float(np.mean(x * x))


def run(velocity, pressure, sizes):
    core_velocity = crop(velocity, 192)
    _, strain = gradient_sources(
        [ft(core_velocity[..., i].astype(float)) for i in range(3)], 8, 40
    )
    target = crop(pressure, 192).astype(float)
    ph = ft(target - target.flat[0])
    balls = [1 - op.ball_kernel_hat(192, r) for r in RADII]
    truth = [force(ph, ball, strain, 40) for ball in balls]
    del ph
    out = {}
    for side in sizes:
        u = crop(velocity, side)
        n = side + 32
        wave = wave_grid(n)
        qh = weighted_sources(np.pad(u, ((16, 16),) * 3 + ((0, 0),)), wave, side)
        k2 = sum(k * k for k in wave)
        mask = np.sqrt(k2) * op.H / (2 * np.pi) < CUTOFF
        k2[0, 0, 0] = np.inf
        standard = ft(crop(inv(-sum(qh) * mask / k2, n), 192))
        periodic = [force(standard, ball, strain, 40) for ball in balls]
        del standard, wave, k2, mask
        isolated_kernel, width = embedded_kernel(side, 192, op.H, CUTOFF)
        parts = []
        for q in qh:
            source = crop(inv(q, n), side)
            p = convolve(source, isolated_kernel, width, 192)
            parts.append(ft(p - p.flat[0]))
        del qh, isolated_kernel
        rows = []
        for ir, (ball, ref, periodic_value) in enumerate(zip(balls, truth, periodic)):
            rotation = force(parts[0], ball, strain, 40)
            strain_value = force(parts[1], ball, strain, 40)
            both = rotation + strain_value
            rows.append(
                dict(
                    radius=RADII[ir],
                    reference_ms=mean_square(ref),
                    periodic_error_ms=mean_square(periodic_value - ref),
                    isolated_error_ms=mean_square(both - ref),
                    predicted_change_ms=mean_square(both - periodic_value),
                    rotation_ms=mean_square(rotation),
                    strain_ms=mean_square(strain_value),
                    sum_ms=mean_square(both),
                    cross=float(np.mean(rotation * strain_value)),
                )
            )
        out[str(side)] = rows
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--cube")
    args = parser.parse_args()
    if args.control:
        print(json.dumps(controls(), indent=2))
        return
    if not args.input or not args.cube:
        parser.error("Supply --input and --cube, or --control")
    with (Path(__file__).resolve().parents[1] / "data/open_space.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["cube"] == args.cube]
    if not rows:
        parser.error("Cube is absent from data/open_space.csv")
    sides = sorted({int(r["side"]) for r in rows})
    with np.load(args.input, allow_pickle=False) as f:
        u, p = f["u"], f["p"]
    if (
        p.shape != (max(sides),) * 3
        or u.shape != p.shape + (3,)
        or not np.isfinite(u).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Expected complete velocity and pressure at the declared native cube size"
        )
    calculated = run(u, p, sides)
    for r in rows:
        v = calculated[r["side"]][int(r["radius"]) - 1]
        for k in (
            "reference_ms",
            "periodic_error_ms",
            "isolated_error_ms",
            "rotation_ms",
            "strain_ms",
            "sum_ms",
        ):
            np.testing.assert_allclose(v[k], float(r[k]), rtol=2e-6)
    print(f"Verified {len(rows)} radius and input-size comparisons for {args.cube}.")


if __name__ == "__main__":
    main()
