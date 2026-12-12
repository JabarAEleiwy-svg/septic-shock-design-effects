# Calibration of the registered inference (synthetic data, before the code freeze)

OSF https://osf.io/rbkyv. Synthetic projects built with the real feature builders and the Study 2 sampling; no patient data.
Metric: SD of the estimate across independent synthetic datasets versus the mean bootstrap SE (ratio 1 = calibrated),
and the share of datasets with p < 0.05.

| Scenario (Study 2, X - OD-ext) | A(-4), A(-1), A(+2) | Theta (AUROC scale) | SD / boot SE | p<0.05 |
|---|---|---|---|---|
| No signal at all, 60 trees, 1 seed (n events ~190) | ~0.5 | ~0 | 1.66 | 2/10 |
| No signal at all, 500 trees, 3 seeds (protocol) | ~0.5 | ~0 | 2.19 | 5/10 |
| Steady pre-onset rise, realistic AUROC | 0.59, 0.60, 0.62 | +0.006 | 1.01 | 1/10 |
| Jump at onset, realistic AUROC | 0.59, 0.60, 0.82 | +0.203 | 1.27 | 10/10 |
| Steady rise, AUROC near ceiling | 0.92, 0.99, 0.999 | -0.061 | 1.06 | 8/8 (negative) |
| Jump, AUROC near ceiling | 0.74, 0.87, 0.996 | -0.010 | 1.46 | 2/8 |

Conclusions
1. With models that carry real signal at realistic AUROC (0.6-0.85), the registered fixed-model bootstrap is calibrated
   for Theta and the test detects a jump at onset every time; a steady rise is not mistaken for a jump.
2. The bootstrap is anti-conservative only when the models learn nothing (pure noise): training variability then dominates.
   Diagnostic to report with the results: if A(delta) of the primary set is below 0.6 at every delta, the p-value of Theta
   is not interpreted.
3. Near the AUROC ceiling (> 0.95) the AUROC scale saturates: a steady rise gives a negative Theta and a real jump can be
   missed. On the d' scale (sqrt(2) * probit(AUROC)) the steady rise gives Theta about 0 and the jump is detected.
   Proposed EXPLORATORY addition (not a change to the primary): Theta on the d' scale, reported beside the primary.
   A negative Theta on the AUROC scale is not interpreted physiologically.
4. E1 (Study 1) under its null (a time-constant marker, so windows B and C hold the same information; temporal split,
   fixed-model bootstrap as registered; about 140 test events, AUROC B-PL 0.88): E1 mean +0.0001, SD across datasets
   0.0071 versus bootstrap SE 0.0086 (ratio 0.82, slightly conservative), p < 0.05 in 0 of 6.  The registered E1 test is
   calibrated.
These notes, and any addition they lead to, go in DEVIATIONS.md before the freeze.
