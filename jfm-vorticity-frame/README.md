# Pressure-Hessian forcing in the vorticity frame

> **Earlier version of the study (11 December 2026).** The current results are in [nearby-pressure](../nearby-pressure/README.md).

**Jianou Jiang and Budimir Rosic**  
Department of Engineering Science, University of Oxford, Parks Road, Oxford OX1 3PJ, UK  
Corresponding author: Jianou Jiang (jianou.jiang@eng.ox.ac.uk)

Does pressure increase the squared rate at which strain turns the vorticity direction? In three prespecified flow conditions with positive mean stretching, the measured pressure contribution is positive at Taylor-scale Reynolds numbers 613 and 2550. At 613 the held-out sample gives swing forcings of 0.42, 0.57 and 0.52 times conditional mean vortex stretching. A recent-fluid-deformation model also predicts the wrong sign of the in-plane pressure term in these groups. [Measured terms and model comparisons](displays/Fig2.pdf)

| Measurement | Result |
|---|---|
| Swing excess above the enhanced local model | On the 20 confirmatory subvolumes at 613, the excess is 0.405, 0.577 and 0.574 times conditional mean stretching. The one-sided 95% lower limits are 0.347, 0.513 and 0.504. |
| Total swing at 2550 versus resolution-matched 613 | The full-sample intervals fall inside the prespecified margins. In 34 of 60 single-cube omissions the comparison becomes inconclusive. |
| Spatial origin | Inside a sphere of radius four Kolmogorov lengths, three bins on the independent 320³ subvolumes recover 21.4%, 21.0% and 22.9% of their signed swing forcing. A prescribed twisted vortex gives 81.5% at its chosen scale. Which structures produce the remaining pressure is unresolved. |
| Reconstruction from velocity | The strain and rotation sources recover the stored interior pressure term to 0.1% at 28 of 32 radii. The worst relative RMS error is 0.5596%. An open-space calculation on four exploratory subvolumes gives a lower bound of 0.2382% for the 40-cube error at the smallest radius. |
| Evolution budget | The two constant-observable tests leave residuals of 22.74% and 18.64% on the unsplit flux scale, above the 10% tolerance. The instantaneous external force is unavailable. |
| Local model calibration | The adjusted model misses the 5% tolerance in 36 of 84 point estimates. One 95% interval lies wholly outside, compared with 14 for the original model. |

The 613 cutouts are spatial samples from one snapshot. Their intervals describe variation across cubes at that time. The reconstruction percentages refer to the interior pressure term in the strain-energy budget. The swing measurements use the archived pressure directly.

## Reproduce the results

From this directory, using Python 3.10 or 3.11, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python code/reproduce.py
```

The offline replay checks the held-out estimates, confidence limits, spatial curves, budget residuals and reconstruction bounds against the released records. Each figure and table has a PDF and its underlying values. [Browse the figures and tables](displays/README.md) · [Raw-field instructions and data dictionary](REPRODUCING.md) · [Data and software credits](NOTICE.md) · [Cite this release](CITATION.cff)
