"""Replay the released analyses and verify them against independently recorded results."""

import csv
import json
from pathlib import Path

import numpy as np

from intervals import estimate, three
from transfer import result as transfer_result
from spatial_checks import main as spatial_checks

DATA = Path(__file__).resolve().parents[1] / "data"
CELLS = (18, 19, 20)
MIN_POINTS = 20_000


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def same(actual, reference):
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-11)


def swing_test(reference):
    rows = read("native.csv")
    # Measure the residual relative to the overall component scale in each cell.
    sums = np.array([[float(r[k]) for k in ("Bp", "A", "I", "T")] for r in rows])
    np.testing.assert_allclose(sums[:, 0], sums[:, 1:].sum(axis=1), rtol=1e-9, atol=1e-5)
    print("Held-out swing excess (equal-cube estimate and one-sided 95% lower limit)")
    for c, expected in reference.items():
        eligible = [
            r
            for r in rows
            if r["cell"] == c and r["sample"] == "held_out" and int(r["n"]) >= MIN_POINTS
        ]
        x, y = np.array(
            [
                [
                    (float(r["T"]) + 0.61 * float(r["T_S2"])) / int(r["n"]),
                    float(r["mP2"]) / int(r["n"]),
                ]
                for r in eligible
            ]
        ).T
        fit = estimate(x, y, one=True)
        lower = fit["interval"][0][0]
        positive = fit["units"] >= 10 and lower is not None and lower > 0 and fit["median_x"] > 0
        same(
            [fit["estimate"], lower, fit["units"]],
            [expected["estimate"], expected["lower"], expected["units"]],
        )
        if positive != expected["positive"]:
            raise ValueError(f"Swing sign differs in cell {c}")
        role = "primary" if int(c) in CELLS else "secondary"
        print(f"  {role:9} cell {c}: {fit['estimate']:.6f}, lower {lower:.6f}, {len(x)} cubes")


def transfer_test(reference):
    rows = read("transfer.csv")

    def build(sample):
        blocks = {}
        for r in rows:
            if r["sample"] != sample:
                continue
            block = blocks.setdefault(r["cube"], np.full((3, 3), np.nan))
            n, swing = int(r["n"]), float(r["T"])
            if n >= MIN_POINTS:
                block[CELLS.index(int(r["cell"]))] = (
                    np.array([swing, swing + 0.61 * float(r["T_S2"]), float(r["mP2"])]) / n
                )
        return np.stack(list(blocks.values()))

    target, matched = build("target_2550"), build("matched_613")
    margins = [row["delta"] for row in reference["transfer"]]
    full, cells = transfer_result(target, matched, margins)
    print("Resolution-matched swing differences (2550 minus 613), 95% intervals")
    for record, expected in zip(cells, reference["transfer"]):
        same(record["ci"], expected["T_ci"][0])
        same(record["contrast"], expected["T_difference"])
        print(
            f"  cell {record['cell']}: {record['contrast']:.6f} {np.round(record['ci'], 6)}, margin ±{expected['delta']}"
        )
    changed = 0
    for side, data in enumerate((target, matched)):
        for i in range(len(data)):
            inputs = [target, matched]
            inputs[side] = np.delete(data, i, axis=0)
            omission, _ = transfer_result(*inputs, margins)
            changed += omission != full
    if full != "pass" or changed != reference["transfer_omissions_changed"]:
        raise ValueError("Unexpected equivalence or leave-one-cube result")
    print(
        f"  Full sample within margins; {changed}/{len(target) + len(matched)} whole-cube omissions change the decision"
    )


def source_test(reference):
    rows = read("source_error.csv")
    percentages = []
    for radius in range(1, 33):
        group = [r for r in rows if int(r["radius_grid"]) == radius]
        if len({r["cube"] for r in group}) != 40:
            raise ValueError(f"Missing cube at radius {radius}")
        denominator = sum(float(r["stored_interior_ms"]) for r in group)
        percentages.append(
            [
                100 * np.sqrt(sum(float(r[k]) for r in group) / denominator)
                for k in ("initial_error_ms", "physical_error_ms", "adjusted_total_error_ms")
            ]
        )
    percentages = np.array(percentages)
    same(percentages, np.array(reference)[:, 1:])
    print("Stored-interior pressure forcing, pooled relative RMS across 40 cubes")
    for name, curve in zip(
        ("Initial", "Physical source reconstruction", "Total-only adjustment"), percentages.T
    ):
        print(f"  {name}: max {curve.max():.6f}%, {sum(curve <= 0.1)}/32 radii meet 0.1%")


def calibration_test(reference):
    rows = read("calibration.csv")
    print("Held-out model calibration at 20 additional locations (three training seeds)")
    for label, model in (("original", "original"), ("selected", "adjusted")):
        counts = dict(
            groups=0, tests=0, point_misses=0, established_differences=0, established_equivalence=0
        )
        for c in range(42):
            group = [r for r in rows if int(r["cell"]) == c and int(r["n"]) >= MIN_POINTS]
            if len(group) < 2:
                continue
            counts["groups"] += 1
            for seed in (104120, 104121, 104122):
                x, y = np.array(
                    [
                        [float(r[f"{model}_{seed}"]) / int(r["n"]), float(r["mP2"]) / int(r["n"])]
                        for r in group
                    ]
                ).T
                fit = estimate(x, y)
                decision = three(fit["interval"], 0, 0.05)
                counts["point_misses"] += abs(fit["estimate"]) > 0.05
                counts["established_differences"] += decision == "differs"
                counts["established_equivalence"] += decision == "equals"
                counts["tests"] += 1
        if counts != reference[label]:
            raise ValueError((model, counts, reference[label]))
        print(
            f"  {model}: {counts['point_misses']}/{counts['tests']} point estimates outside ±5%, "
            f"{counts['established_differences']} intervals wholly outside"
        )


def main():
    reference = json.loads((DATA / "check_values.json").read_text())
    swing_test(reference["swing"])
    transfer_test(reference)
    source_test(reference["source_percent"])
    calibration_test(reference["calibration"])
    spatial_checks()


if __name__ == "__main__":
    main()
