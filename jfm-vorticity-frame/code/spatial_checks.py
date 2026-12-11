"""Reproduce the swing-distance curves and two numerical sensitivity checks."""

import csv
from pathlib import Path

import numpy as np

from intervals import estimate

ROOT = Path(__file__).resolve().parents[1]


def records(relative):
    with (ROOT / relative).open() as stream:
        return list(csv.DictReader(stream))


def swing_distance():
    rows = records("data/swing_distance.csv")
    plotted = records("displays/Fig4.csv")
    model = next(
        float(r["value"])
        for r in plotted
        if r["series"] == "twisted tube cumulative fraction T"
        and float(r["R_over_eta"]) == 4
    )
    print(
        f"Signed swing inside 4 Kolmogorov lengths (prescribed twisted tube {model:.4f})"
    )
    for cell in ("18", "19", "20"):
        cubes = {}
        for row in rows:
            if row["cell"] == cell and int(row["n"]) >= 20_000:
                cubes.setdefault(row["cube"], []).append(row)
        interior = []
        total = []
        for profile in cubes.values():
            profile.sort(key=lambda r: int(r["radius_grid"]))
            cube_radii = np.array([float(r["radius_eta"]) for r in profile])
            if interior:
                np.testing.assert_array_equal(radii, cube_radii)
            radii = cube_radii
            n = int(profile[0]["n"])
            assert len({(r["n"], r["total_sum"]) for r in profile}) == 1
            interior.append([float(r["interior_sum"]) / n for r in profile])
            total.append(float(profile[0]["total_sum"]) / n)
        interior = np.array(interior)
        points = sorted(
            (
                r
                for r in plotted
                if r["cell"] == cell
                and r["series"] == "DNS cumulative fraction of own total T"
            ),
            key=lambda r: float(r["R_over_eta"]),
        )
        np.testing.assert_allclose(
            radii, [float(r["R_over_eta"]) for r in points], rtol=1e-9
        )
        for values, point in zip(interior.T, points):
            fit = estimate(values, total)
            np.testing.assert_allclose(
                [fit["estimate"], *fit["interval"][0]],
                [float(point[k]) for k in ("value", "ci_low", "ci_high")],
                atol=1e-9,
            )
        at_four = [np.interp(4.0, radii, values) for values in interior]
        fit = estimate(at_four, total)
        point = next(
            r
            for r in plotted
            if r["cell"] == cell
            and r["series"] == "DNS fraction at matched radius 4 eta"
        )
        np.testing.assert_allclose(
            [fit["estimate"], *fit["interval"][0]],
            [float(point[k]) for k in ("value", "ci_low", "ci_high")],
            atol=1e-9,
        )
        print(
            f"  cell {cell}: {fit['estimate']:.4f}, 95% interval {np.round(fit['interval'][0], 4)}, {len(total)} cubes"
        )


def budget():
    rows = records("data/budget_flux.csv")
    for order, expected in [
        (6, [22.7629, 18.6691]),
        (8, [22.7381, 18.6425]),
        (12, [22.7325, 18.6364]),
        (16, [22.7317, 18.6338]),
    ]:
        percentages = []
        for test in ("1", "2"):
            sample = [r for r in rows if r["test"] == test and int(r["order"]) == order]
            assert len(sample) == len({r["cube"] for r in sample}) == 20
            fluxes = np.array(
                [
                    [float(r[k]) for k in ("enstrophy_flux", "strain_ratio_flux")]
                    for r in sample
                ]
            )
            means = fluxes.mean(axis=0)
            percentages.append(100 * abs(means.sum()) / np.max(np.abs(means)))
        np.testing.assert_allclose(percentages, expected, atol=0.00006, rtol=0)
        print(
            f"  derivative order {order}: weak-budget residuals {np.round(percentages, 4)}% (tolerance 10%)"
        )


def open_space():
    errors = records("data/open_space.csv")
    reference = records("data/source_error.csv")
    for radius, expected in enumerate([0.238245, 0.143713, 0.068992, 0.049660], 1):
        subset = [
            r
            for r in errors
            if r["cube"].startswith("cube_") and int(r["radius"]) == radius
        ]
        all_cubes = {r["cube"]: r for r in reference if int(r["radius_grid"]) == radius}
        assert (
            len(all_cubes) == 40
            and len(subset) == len({r["cube"] for r in subset}) == 4
        )
        for r in subset:
            np.testing.assert_allclose(
                float(r["reference_ms"]),
                float(all_cubes[r["cube"]]["stored_interior_ms"]),
                rtol=1e-8,
            )
        squared_error = sum(float(r["isolated_error_ms"]) for r in subset)
        reference_power = sum(
            float(r["stored_interior_ms"]) for r in all_cubes.values()
        )
        lower = 100 * np.sqrt(squared_error / reference_power)
        np.testing.assert_allclose(lower, expected, atol=0.0000006, rtol=0)
        print(
            f"  radius {radius}: open-space reconstruction error at least {lower:.6f}% on 40 cubes"
        )


def main():
    swing_distance()
    budget()
    open_space()


if __name__ == "__main__":
    main()
