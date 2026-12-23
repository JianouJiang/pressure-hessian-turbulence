# Nearby pressure produces less lasting turning of vorticity than its persistence implies

**Jianou Jiang and Budimir Rosic**  
Department of Engineering Science, University of Oxford, Parks Road, Oxford OX1 3PJ, UK  
Corresponding author: Jianou Jiang (jianou.jiang@eng.ox.ac.uk)

Results of 23 December 2026. Work in progress: numbers and wording may still change.

Pressure turns vorticity relative to the strain through its Hessian. We follow fluid particles in direct numerical simulations of isotropic turbulence, split the pressure-Hessian term of the turning equation by the distance of its sources, and measure what the viscous and forcing terms do to each part afterwards.

## Notation

`e` is the direction of vorticity, `v = P S e` its turning rate by the strain, `f = -P H e` the pressure-Hessian term and `V` the viscous and forcing terms in the equation for `v`; `P` projects normal to `e`. `Z` is enstrophy over its mean and `r` the ratio of normalised squared strain to `Z`, so `r < 1` is dominated by rotation. The low, middle and high groups have `r` in 0–1/4, 1/4–1/2 and 1/2–1. `η` and `τ_η` are the Kolmogorov length and time. The *share opposed* is the fraction of the later `f` associated with the initial part from one shell of source distance that `V` offsets. Intervals are 95 %.

## Results

| Question | Result |
|---|---|
| Do viscous and forcing terms oppose nearby pressure more? (R_λ = 182, 2 ≤ Z < 4) | Yes. Over two Kolmogorov times the share opposed within 4η is 0.82 [0.80, 0.85], 0.75 [0.72, 0.77] and 0.71 [0.68, 0.73] in the low, middle and high groups; from 16–40η it is 0.03. All 18 predicted bounds held. |
| Does the opposition grow after selection? | In the selected groups, by a factor of 2.7 to 3.3 in half a Kolmogorov time. Part of this may reflect the selection. In random tracers the share within 4η is 0.93 [0.76, 1.09], with no clear growth: 1.61 [0.68, 2.54]. |
| Does the same hold in stronger vorticity? (4 ≤ Z < 16) | All 36 bounds held; we had expected 34. |
| Is the response faster there? | Yes. The time of largest opposition falls as Z^-a, with a = 0.36 [0.23, 0.48], 0.40 [0.34, 0.45] and 0.47 [0.35, 0.59]. One of the four predicted conditions failed: the low group's lower limit is below 0.25. |
| And with time in units of 1/ω(0)? | All 32 conditions that could be tested held. The high group at 2 ≤ Z < 4 is left out, because the equation of `v` closed only to 0.11 against a limit of 0.10. |
| Do shells scaled by a local length sort the sources better? | No clear difference, for the local Kolmogorov length or for three other lengths, two of them estimates of the radius of a vortex core. |
| Does distant pressure forecast the turning? | On two later runs of our code all ten predicted outcomes held. On public data at R_λ = 418 the test failed, with 15 of 18 outcomes: the direction of the result is reproduced and its size is not established. A repeat on 20 further fields is inconclusive. |

**Limits.** The runs at stronger vorticity continue the simulation at R_λ = 182: new data, not an independent flow. Above Z = 16 nothing was predicted. Only one set of fixed shell edges was used, and the viscous resolution was not varied.

[Every prediction and its outcome](predictions.md) · [Figures](figures/) · [Table by group](data/section64_groups.csv)

## Check the results offline

Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python code/reproduce.py
```

This repeats the test of section 6 from its 20 window files, rebuilds the tables at stronger vorticity and re-evaluates their bounds. The window files at stronger vorticity (188 MB) and the tracer records are too large for this repository; ask the corresponding author.

## Contents

| Path | What it holds |
|---|---|
| `figures/` | Figures 1–5 and S1–S3 as PDF, with captions (`.txt`) and plotted values (`.json`) |
| `data/section6_windows/`, `section6_test.json`, `section6_closure.json` | The test at 2 ≤ Z < 4: sums for each of the 20 windows, the result, and the closure of the equation of `v` |
| `data/section64_test.json`, `section64_bounds.json` | The test at stronger vorticity and its predicted bounds |
| `data/section64_groups.csv`, `section64_ranges.csv` | The same as tables |
| `data/section64_run119_later_windows.json` | Six further windows at R_λ = 119, analysed after the predictions were stated |
| `data/forecast_*.json` | Forecast tests on our later runs and on public fields, and the forecast by enstrophy; the conditions `P1`–`P10` are defined in `code/analysis/r4_predict_score.py` |
| `data/public_subvolumes.json`, `viscous_rate_613.json`, `selected_points_geometry.json` | Measurements on stored subvolumes of the public simulations |
| `data/strain_axis_and_tilting.json`, `two_scale_closure.json` | Strain-axis budget, viscous tilting, and the local and two-scale fits of `f` |
| `code/simulation/` | Pseudo-spectral solver with tracers (PyTorch, one GPU): `run.py` makes the runs, `run8.py` continues them with more groups and ball radii |
| `code/analysis/` | Reductions and tests, see below |

Groups in `section64_*.json`: `c18`, `c19`, `c20` are the low, middle and high groups at 2 ≤ Z < 4; `c24`–`c26` at 4 ≤ Z < 8; `c30`–`c32` at 8 ≤ Z < 16; `c36`–`c38` at Z ≥ 16; `c21`, `c27`, `c33` are controls with 1 ≤ r < 2. Shells: `in4`, `b4_8`, `b8_16`, `b16_40`, `out40`, in η. Shell variants: `fix` for fixed shells; `K8`, `K16` scaled by the local Kolmogorov length and `W8`, `W16` by a vorticity length, each from a ball of 8 or 16η, with `o` relative to the median of the group and `c` relative to one reference for all groups. Triples are estimate, lower and upper limit.

| Program | What it computes |
|---|---|
| `m5_mech.py`, `b10_window.py`, `n10_score.py` | Section 6: sums per window, closure of the equation of `v`, and the test |
| `s8_mech.py`, `s8_score.py`, `../section64_tables.py` | Section 6.4: the same for stronger vorticity, time in units of 1/ω(0) and scaled shells |
| `h3_reduce.py`, `a2_forecast.py`, `r4_predict_score.py`, `t5_tracers.py` | Budgets along paths, forecasts, and the forecast tests |
| `n6_local.py` | Local and two-scale fits of `f` |
| `r3_common.py`, `c5_cubes.py`, `c6_visc_fields.py`, `g8_geometry.py`, `test_c5.py` | Measurements on stored subvolumes |

The programs that download and process the public time series and those that draw the figures are not included yet. The solver is written for this study. The closest published codes are [TurTLE](https://gitlab.mpcdf.mpg.de/TurTLE/turtle) in method and [spectralDNS](https://github.com/spectralDNS/spectralDNS) in structure.

Public fields come from the [Johns Hopkins Turbulence Databases](https://turbulence.idies.jhu.edu); please acknowledge them and the dataset authors in derived work. Our code is under the [MIT license](../LICENSE).
