# Study design decisions

- Reuse the clean 4,000-row fit across all three experiment families. Shift then changes only evaluation and the fit budget counts each trained model once.
- Tune each model and generator on two independent pilot worlds with three grid candidates. Keep the study conditional on those frozen choices and suppress selection for a group if any candidate lacks both scores.
- Resample complete seed blocks for the three nonlinear primary contrasts. Shared source and target draws, nested treatments and shared fits stay together inside each block. Report the denominator separately for every contrast.
- Treat outer tails as two distinct strata. A positive feature shift reduces the mass below the source p10 and increases it above p90. Record both denominators to make instability in sparsely represented tails visible.
