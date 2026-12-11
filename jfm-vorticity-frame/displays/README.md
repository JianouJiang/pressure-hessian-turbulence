# Figures and tables

These are the study displays prepared in December 2026. Each PDF is accompanied by its caption and numerical records. Figure 1 uses a prescribed velocity field. Figures 2–4 use signed terms, so an interior fraction can have a different sign from its total. In Figure 4 the ball radius is expressed in units of the mean Kolmogorov length η. Its three bins have enstrophy between two and four times the mean and normalized strain-to-enstrophy ratios below 0.25, from 0.25 to 0.5, and from 0.5 to 1.

| Display | Measurements and definitions | Data |
|---|---|---|
| [Figure 1](Fig1.pdf) | [Stretching, turning and pressure forcing of an inclined vortex tube](Fig1.txt) | [Field parameters and computed directions](Fig1.json) |
| [Figure 2](Fig2.pdf) | [Axial, in-plane and swing forcing on matched gradients](Fig2.txt) | [Plotted values and intervals](Fig2.csv) |
| [Figure 3](Fig3.pdf) | [Measured evolution terms and residuals](Fig3.txt) | [Terms, normalizations and intervals](Fig3.csv) |
| [Figure 4](Fig4.pdf) | [Cumulative and shell contributions compared with prescribed vortices](Fig4.txt) | [DNS and model curves](Fig4.csv) · [Cube-level swing sums](../data/swing_distance.csv) |
| [Table 1](Table1.pdf) | [Closures and measured coefficients](Table1.txt) | [Numerical comparisons](Table1.csv) |
| [Table 2](Table2.pdf) | [Sampling and resolution](Table2.txt) | [Datasets and support](Table2.csv) |
| [Table 3](Table3.pdf) | [Published benchmarks on matched observables](Table3.txt) | [Reference values, measured values and uncertainty](Table3.csv) |

The spatial replay recomputes all 42 plotted total-swing fractions and confidence limits in each bin and the interpolated fractions at 4η. Use the [reproduction instructions](../REPRODUCING.md) to run it.

Terminology. The paper calls the 40 subvolumes at Rλ = 613 on which the estimators were specified the exploratory sample (`cube_` IDs, sample `main` or `original` in the data files) and the 20 subvolumes analysed afterwards the confirmatory sample (`fresh_` IDs, sample `further`). A `cell` in the data files is a bin of enstrophy Z and strain-to-enstrophy ratio r.
