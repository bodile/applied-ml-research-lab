# Classifier performance under sample scarcity, label noise and covariate shift

## Abstract

Across 20 paired worlds from an interaction-driven generator, histogram gradient boosting gained 0.0843 more AUROC than logistic regression from 250 to 4,000 training rows and lost 0.0962 more AUROC at 30% label noise. Under the strongest feature shift, boosting AUROC increased by 0.0806 using the same fitted models. Each primary interval used all 20 planned seed blocks. These effects describe the declared synthetic interventions.

## Methods

We generated eight-feature binary classification worlds with either additive or interaction-driven log odds. Each world had an independent 4,000-row source training pool, a 2,000-row clean validation split and 3,000 clean test rows per domain. Training sizes used nested prefixes. Uniform draws produced nested, class-independent masks for training label flips. Shift moved the first test feature by 0, +1 or +2 source standard deviations. The shifted domains reused source test latent draws and recomputed outcomes with the same conditional label equation.

Logistic regression, histogram gradient boosting and a CPU PyTorch MLP each had three candidates. Two disjoint clean pilot seeds selected settings by mean validation AUROC for each model and generator. The selected logistic regularisation parameters were 1 and 10 for the linear and nonlinear generators respectively. The corresponding boosting leaf caps were 7 and 31, and the MLP widths were 16 and 64. Preprocessing was fitted per training split. The clean 4,000-row fit supplied all three shift evaluations. The [frozen protocol](protocol.md) gives the generative equations, exact estimands and budgets.

We computed each primary AUROC contrast within seed, averaged over complete seeds and used 10,000 seed-block bootstrap draws for pointwise percentile intervals. Other comparisons are exploratory. Brier is mean squared probability error. Misclassification uses a probability threshold of 0.5.

## Primary results

Positive values mean a larger boosting gain or loss for the two model comparisons. The shift contrast subtracts target AUROC from source AUROC for boosting. A negative shift effect therefore indicates higher AUROC in the shifted domain.

| Nonlinear AUROC contrast | Estimate | Pointwise 95% interval | Complete seed blocks |
|---|---:|---:|---:|
| Boosting minus logistic gain from 250 to 4,000 rows | +0.0843 | [+0.0730, +0.0967] | 20 / 20 |
| Boosting minus logistic loss from 0% to 30% label noise | +0.0962 | [+0.0894, +0.1030] | 20 / 20 |
| Boosting loss from no shift to +2 | −0.0806 | [−0.0838, −0.0776] | 20 / 20 |

The nonlinear clean-source AUROC went from 0.7339 to 0.8458 for boosting and from 0.5888 to 0.6164 for logistic regression as training size increased. With 30% label noise, boosting fell to 0.7390 and logistic regression to 0.6057. When the test mean moved by +2, boosting rose from 0.8458 to 0.9264. Moving the first feature changes the distribution of the signal through the interaction term even though the conditional equation stays fixed.

## Exploratory results

The table gives mean AUROC and Brier, in that order, over 20 seeds per cell. Each column varies one factor relative to the 4,000-row clean source baseline.

| Generator | Model | 250 clean | 4,000 clean | 30% noise | +2 shift |
|---|---|---:|---:|---:|---:|
| Linear | Logistic | 0.8313 / 0.1690 | 0.8401 / 0.1633 | 0.8344 / 0.1969 | 0.8486 / 0.1000 |
| Linear | Boosting | 0.7831 / 0.1992 | 0.8305 / 0.1682 | 0.7939 / 0.2038 | 0.8231 / 0.1074 |
| Linear | MLP | 0.8176 / 0.1806 | 0.8371 / 0.1649 | 0.8110 / 0.1979 | 0.8444 / 0.1016 |
| Nonlinear | Logistic | 0.5888 / 0.2491 | 0.6164 / 0.2401 | 0.6057 / 0.2437 | 0.5581 / 0.2423 |
| Nonlinear | Boosting | 0.7339 / 0.2173 | 0.8458 / 0.1608 | 0.7390 / 0.2104 | 0.9264 / 0.1098 |
| Nonlinear | MLP | 0.7525 / 0.2040 | 0.8713 / 0.1470 | 0.8344 / 0.1877 | 0.9429 / 0.0960 |

![AUROC and Brier curves across sample size, noise and shift for both generators](evidence/performance.png)

Figure 1. Mean AUROC and Brier across all levels, including the 1,000-row, 10% noise, 20% noise and +1 shift conditions.

| Nonlinear boosting shift | Positive prevalence | All-row error | Below source p10 error | Above source p90 error | Mean rows below p10 | Mean rows above p90 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.5020 | 0.2391 | 0.1549 | 0.1470 | 307.5 | 298.8 |
| +1 | 0.5614 | 0.2047 | 0.1531 | 0.1398 | 34.8 | 1,168.0 |
| +2 | 0.5929 | 0.1519 | 0.1452 | 0.1258 | 1.9 | 2,298.85 |

The +2 lower-tail error averages over the 14 seeds that had at least one test row in that tail. Other error cells in this table use all 20 seeds. The mean row counts include seeds with empty tails. The lower tail becomes sparse under +2, limiting direct interpretation of its error.

![Shift misclassification rates for the full test domain and below and above source percentiles](evidence/shift-tails.png)

Figure 2. Mean misclassification across full test domains and the two tails defined by each world's full source training pool.

## Coverage, reproducibility and limitations

The study completed all 36 pilot trials, 720 study fits and 960 evaluations. The first run's pilot projected 84.28 seconds of study work. The study stage took 42.86 seconds and the full pipeline through figure generation took 46.74 seconds on one numerical thread using CPU PyTorch and Python 3.12.7 on macOS ARM64. The projection uses 4,000-row fit times and timing is hardware-dependent.

After setup, run `make study` and then `make rebuild`. The latter reads the saved plan, data audit and evaluation records to regenerate the tables and figures. The [reproducibility record](evidence/study-verification.json) includes the data and code fingerprints and cross-checkout repeat results. Both full runs yielded identical measured values within the declared absolute tolerance of 10⁻⁸. A separate clean checkout rebuilt all seven report artifacts byte for byte. The Ubuntu GitHub Actions run passed the network-isolated smoke repeat and byte-for-byte rebuild. [Hosted workflow run](https://github.com/bodile/applied-ml-research-lab/actions/runs/46908317083)

The intervals are conditional on model choices from two pilot worlds. They quantify variability across the declared seed worlds and are pointwise across the three contrasts. The study uses two generators, three finite model grids, symmetric noise and a single feature shift. Real distributions, other corruption mechanisms and simultaneous treatments can yield different effects. Class-imbalance interventions, detailed uncertainty scoring and model ablations are outside this study.
