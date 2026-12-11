# Reproducing the vorticity-frame analysis

Run commands from `jfm-vorticity-frame/` in a clone of the complete repository. The small-data replay works offline after installing the pinned dependencies.

## From the released tables

```sh
sha256sum -c SHA256SUMS.txt
python -m unittest discover -s tests
python code/reproduce.py
```

The following files are human-readable. Each row with a cube ID contributes one spatial sampling unit to the uncertainty calculation. Parent-cube means receive equal weight after the point-count cut. Do not pool all grid points across cubes to reproduce the reported ratios.

| File under `data/` | Meaning |
|---|---|
| `cutouts.csv` | Dataset, one-based service time index, zero-based origin in native grid points, cube side and block side. The prefixes identify 40 main cubes (`cube_`), 20 held-out cubes (`fresh_`), 20 additional model-test locations (`n_`), 20 independent 320³ cubes (`wide_`) and 20 higher-Reynolds-number targets (`acq_`). |
| `native.csv` | 42 cells for each of 60 native cubes at 613. `n` counts points. `Bp,A,I,T,T_S2,mP2` are sums in simulation units, with dimensions of inverse time cubed. |
| `transfer.csv` | Counts and sums in the three primary cells for the target at 2550 and the resolution-matched 613 reference. Counts reflect the valid interior and the classification at each resolution. |
| `source_error.csv` | One row per main cube and radius. Columns ending in `_ms` are spatial **mean squares** of either the stored interior forcing or its reconstruction error over the central 112³ points. |
| `calibration.csv` | For each additional location and cell, count, summed stretching, and summed observed-minus-predicted swing for the original and adjusted models across three seeds. These sums use Kolmogorov time units. |
| `check_values.json` | Reference results from the study records. The replay recomputes estimates from the CSV files and checks them against these values. |

## From velocity and pressure

Use a personal JHTDB token for bulk retrieval. The cutout service supplies pressure and velocity in blocks. A complete 192³ cutout has 1,728 blocks of 16³ points. The assembler writes `u[x,y,z,component]` and `p[x,y,z]`. A reused download folder must belong to the same cube. [JHTDB cutout service and access instructions](https://turbulence.idies.jhu.edu/database/cutout)

With `JHTDB_TOKEN` set in the environment, this example downloads the first main cube and compares freshly computed sums with the release.

```sh
cube=cube_00
dir="../work/jfm/$cube"
mkdir -p "$dir"
python code/cutout_design.py "$cube" > "$dir/design.json"
python code/acquire_cube.py --design "$dir/design.json" --out "$dir" --streams 4
python code/assemble_cube.py --design "$dir/design.json" --out "$dir"
python code/reduce_cube.py --input "$dir/cube.npz" --cube "$cube"
python code/source_reconstruction.py --input "$dir/cube.npz" --cube "$cube" --radii 1 2 32
python code/reduce_transfer.py --input "$dir/cube.npz" --cube "$cube"
```

The native reducer checks the point counts and six sums in all 42 cells. Omit `--radii` to check all 32 radii for the two improved reconstruction methods. The Fourier reconstruction needs a machine with several GB of available RAM.

For the 2550 side, repeat the acquisition commands with `cube=acq_cube_00` and run `reduce_transfer.py` on that cube. For calibration, acquire `n_00` using its listed crop coordinates and run

```sh
OPENBLAS_NUM_THREADS=2 python code/score_cube.py --input ../work/jfm/n_00/cube.npz --cube n_00
```

The score script loads the six DNS-trained checkpoints under `models/` and verifies per-cell residual sums for each. Repeat for the remaining IDs of the corresponding sample to regenerate each table. The offline replay also includes the original reconstruction errors as a historical comparison. The raw-source example implements the improved physical reconstruction and the total-only adjustment.

## Definitions and statistical choices

- **Cells.** Write `S` for the trace-free symmetric velocity gradient, `ω` for vorticity, `K_S = S:S/2` and `Ω = |ω|²/2`. Condition on `Z = Ω/mean(Ω)` and `r = (K_S/mean(K_S))/Z`. The seven Z-bin lower edges are 0, 0.5, 1, 2, 4, 8, 16. The six r-bin lower edges are 0, 0.25, 0.5, 1, 2, 4. An edge belongs to the bin beginning there. Cell ID is six times the zero-based Z-bin index plus the r-bin index. Cells 18–20 therefore have 2 ≤ Z < 4 and r < 1.
- **Native operator.** The gradients use centred eighth-order finite differences and an eight-point halo on each face. At 613, the grid spacing is 2π/8192, the viscosity is 0.0001732 and the dissipation is 1.4245. The normalization uses mean strain energy ε/(4ν) and mean enstrophy ε/(2ν).
- **Swing.** Put `e = ω/|ω|`, `α = e·S·e`, `v = Se − αe` and `H = dev(∇∇p)`. The total `Bp = −S:H` splits into axial, in-plane and swing terms `A + I + T`, with `T = −2 v·He`. The enhanced local model predicts `−0.61 T_S2`, where `T_S2` uses the deviator of S² in place of H. For each eligible cube-cell, divide the numerator sum `T + 0.61 T_S2` and the stretching sum `mP2 = Σ α|ω|²/4` by its count. The effect estimate is the ratio of their across-cube means. Each cube-cell needs 20,000 points. A positive result requires at least ten cubes, a positive median numerator and a positive one-sided 95% lower bound. The ratio interval switches from the delta method to Fieller inversion when the denominator's between-cube coefficient of variation exceeds one third.
- **Reynolds-number comparison.** At 613 the reference uses a reflected cosine expansion, cutoff kη = 2.79 and target spacing Δ/η = 1.06. It reclassifies every retained centre after filtering and changing the derivative spacing. The 2550 side uses native FD8. Compare normalized measured swing `T/mP2` at 2550 minus matched 613. The prespecified absolute margins in cells 18–20 are 0.17, 0.12 and 0.14. The replay forms a Welch interval when both denominators are stable and differences of 97.5% Fieller bounds otherwise. It repeats the decision after omitting each of 60 whole cubes.
- **Source agreement.** At each radius, compute `100 × sqrt(sum(error_ms)/sum(stored_interior_ms))` over the 40 cubes. The denominator describes pressure forcing sourced inside the ball. The physical method reconstructs pressure from the velocity-derived rotation and strain sources. The further adjustment tests a correction to the total. The 0.1% tolerance applies separately at each radius.
- **Calibration.** Compare mean swing residual divided by mean stretching with the interval [−0.05, 0.05]. Include a cell when at least two locations contribute 20,000 points each. Use a two-sided 95% paired ratio interval separately per seed. Across the 20 additional sites, 28 eligible cells times three seeds give 84 comparisons. These are per-comparison confidence intervals.

## Pressure sources, distance and evolution

Each row of `data/swing_distance.csv` gives the count, signed interior swing sum and signed total swing sum for one 320³ cube, cell and radius on the central 160³ sites. Retain cube-cells with at least 20,000 sites and weight the qualifying cube means equally. For the comparison at 4η, linearly interpolate each cube’s interior means between the two bracketing grid radii before estimating the ratio. The signed total for the same cube-cell is the denominator. These fractions need not be bounded between zero and one.

The two smooth test functions in `code/weak_budget.py` weight different enstrophy and relative strain ranges. In `data/budget_flux.csv` the two columns give the signed enstrophy and strain-ratio fluxes for each test, derivative order and held-out cube. Sum their means and divide its absolute value by the larger absolute mean to recover the unsplit residual. The registered derivative order is eight. Orders 6, 12 and 16 are sensitivity checks.

For `data/open_space.csv`, compare the sum of the two physical pressure-source solutions with the stored interior strain-energy forcing on identical 112³ sites. For the four original cubes the denominator of the reported lower bound includes all 40 original cubes in `data/source_error.csv`. For the two wider inputs compare input sides 192, 256 and 320 on identical sites within each cube. Their per-cube percentages have a different denominator.

Run the reduced checks or the two analytic controls independently:

```sh
python code/spatial_checks.py
python code/weak_budget.py --control
python code/open_space.py --control
```

After downloading and assembling each named cutout using the commands above, these examples check the new raw-field calculations against the published per-cube records. Full-size replays require several GB of memory.

```sh
python code/weak_budget.py --cube fresh_00 --input ../work/jfm/fresh_00/cube.npz --order 8
python code/open_space.py --cube cube_00 --input ../work/jfm/cube_00/cube.npz
python code/open_space.py --cube wide_00 --input ../work/jfm/wide_00/cube.npz
python code/reduce_distance.py --cube wide_00 --input ../work/jfm/wide_00/cube.npz --radii 7 8
```
