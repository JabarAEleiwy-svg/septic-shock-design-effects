# Septic shock prediction: design effects in MIMIC-IV and eICU-CRD

Code for the manuscript "Predictor-window timing and outcome overlap inflate apparent septic-shock prediction performance: a pre-registered analysis in MIMIC-IV and eICU-CRD" (Jabbar Abed Eleiwy and John Cosmas). The study measures how two design choices change apparent discrimination within one cohort: where the predictor window ends, and whether the predictors overlap the outcome. It does not show that any particular published result is inflated.

- **Pre-registration:** OSF, https://osf.io/rbkyv (registered 12 December 2026, 00:15 UTC; public since 14 December 2026).
- **Frozen analysis code:** release `v2.0.0-prereg`, commit `bb517e4`, https://doi.org/10.5281/zenodo.25137364.
- **Deviations and post-hoc analyses:** [`DEVIATIONS.md`](DEVIATIONS.md) (D1 to D15).
- **Authors:** Jabbar Abed Eleiwy (ORCID 0000-0002-7442-1719) and John Cosmas (ORCID 0000-0003-4378-5576). They are the only authors of this work ([`CITATION.cff`](CITATION.cff)). GitHub may list another account under "Contributors": one early commit by J.A.E. (`e3d52a5`, 14 November 2026) was made with a placeholder e-mail address that belongs to an unrelated user. That user took no part in this work. The history is left as it is, because changing it would change the commit of the frozen release.

The repository also holds the code of the earlier analysis (releases v1.0.0 to v1.3.3), which was not pre-registered. In the sections marked v1.x, "the manuscript" means the earlier manuscript, "Predictor timing, outcome overlap and lead time shape apparent septic-shock prediction performance: a controlled analysis in MIMIC-IV and eICU-CRD".

**No patient-level data, predictions or trained models are in this repository.** MIMIC-IV v3.1 and eICU-CRD v2.0 are available only to credentialed users through PhysioNet (https://physionet.org). Anyone who runs this code needs their own approved access.

## Contents of the earlier analysis (v1.x)

| File | Purpose |
|---|---|
| `notebook/ICUmodelprediction.ipynb` | Builds the cohorts, hourly SOFA, outcome and features from the raw tables (DuckDB). Outputs are stripped. |
| `scripts/extended_analysis_v3.py` | Primary model (random forest) and comparators, discrimination, calibration, decision curves, thresholds, heterogeneity, dataset shift, ablations, subgroups, lead-time analyses, SHAP. This is the version used for the manuscript. |
| `scripts/ladder_analysis.py` | Controlled experiment: only the end of the predictor window changes (designs B, C, C-P, C-L, C-PL; horizons 6 and 24 h), plus matched ablations of the predictive design (B-P, B-L, B-PL: B without the vasopressor-derived inputs / without lactate / without both) and the paired contrasts C-P minus B-P, C-L minus B-L and C-PL minus B-PL. `--model RF` (default) or `--model LightGBM` selects the learner. |
| `scripts/outcome_definitions.py`, `scripts/summarize_outcome_sensitivity.py` | Sensitivity analysis of the outcome definition. `ladder_analysis.py --outcome vaso_any` (vasopressor only) or `--outcome vaso_2h` (vasopressor for at least two consecutive hours) re-labels the SAME stays and uses the SAME predictors, so that lactate is not part of the outcome; stays with the alternative outcome already present at the index are removed. The run first re-derives the primary outcome from the hourly table and stops unless it reproduces the labels of the primary features exactly. `summarize_outcome_sensitivity.py` collects the primary and alternative runs into `outcome_sensitivity_summary.csv` and applies three decision rules that were fixed before the runs (see the docstring). |
| `scripts/sequence_analysis.py` | The controlled experiment repeated with a sequence model (GRU) that reads the hourly time course of the 24 h before the prediction time (designs B, C, B-PL, C-PL; same cohort, outcome, split, analysis set and paired cluster bootstrap as `ladder_analysis.py`). It first builds the hourly tensors and checks (self-check, k = 1) that they reproduce the `*_last` and SOFA columns of `features_mimic/eicu.parquet`. |
| `tests/test_outcomes.py` | Tests of the outcome definitions on synthetic tables (rules against an independent pandas implementation, relabelling, hourly-grid check, and an end-to-end run of the primary and both alternative outcomes; the landmark tables of the primary run must stay unchanged). No patient data. Run `python tests/test_outcomes.py`. |
| `tests/test_sequence.py`, `tests/synthetic_tables.py` | Tests of `sequence_analysis.py` on synthetic tables with the schema of the project files (bin edges, self-check, no use of records at or after the prediction time, whole pipeline). No patient data. Run `python tests/test_sequence.py`. |
| `scripts/zhou_design_analysis.py` | EMULATION (not replication) of the design of Zhou et al. (Int J Med Inform 2026) in this project's cohort: predictors from the first 24 h of ICU stay ("first" value or mean/min/max/last), outcome = septic shock at any time (E1) versus shock after the window only (E2), with and without the vasopressor-derived and lactate inputs (PL), plus the E1 model evaluated on early and on late events. MIMIC-IV out-of-fold and eICU-CRD external; paired cluster bootstrap. Self-checks S1-S3 against the primary tables (the run stops if they fail). Absolute AUROCs are not comparable with the published 0.785 (SAPS II, OASIS, comorbidities, several exclusions and the hyper-parameters are not available or not specified). |
| `tests/test_zhou.py`, `tests/synthetic_zhou.py` | Tests of `zhou_design_analysis.py` on synthetic tables: cohort rules, shock onset and every feature column against an independent pandas implementation, self-checks accept good and reject corrupted primary tables, no use of records at or after t0 + 24 h, whole pipeline and direction of the effects. No patient data. |
| `scripts/diagnose_sofa.py`, `diagnose_cns.py`, `diagnose_gcs_missing.py`, `diagnose_gcs_raw.py` | Diagnostics of why SOFA and qSOFA performed at or below chance in MIMIC-IV. |
| `scripts/sensitivity_future_info.py` | Re-evaluates saved predictions in stays whose infection criterion was already fulfilled at the prediction time. |
| `scripts/window_cumulative.py`, `tests/test_edges.py` | Window designs that separate the end of the predictor window from its length (B, B_wide, C, C_star, B_short, C_short, with and without the outcome-defining inputs), paired contrasts, and the lead-time analysis with symmetric conditioning. `--test_groups` and `--tag` restrict the test set to given anchor-year groups. |
| `scripts/lab_linkage_audit.py` | Audit of the linkage of MIMIC-IV laboratory rows to stays (same admission, no admission identifier, another admission) and its effect on the last-value laboratory predictors (aggregated outputs only). |
| `scripts/revision_audits.py` | Lactate measurement by outcome, AUROC by calendar period, and eICU-CRD hospital recording audit (aggregated outputs only). |
| `requirements.txt` | Package versions of the run reported in the manuscript. |

## Pre-registered analyses (release v2.0.0-prereg)

Studies 1 and 2 of the pre-registration on OSF (https://osf.io/rbkyv, public). This release is the **code freeze**: the
analyses of real outcome labels were run once, with this code only, after the release. Deviations and clarifications made
before the freeze (D1 to D8) and after the run (D9 to D12) are listed, with their reasons, in `DEVIATIONS.md`; the calibration of the bootstrap by simulation is in
`VALIDATION_simulations.md`. SHA-256 of `scripts/*.py` (file name and content, sorted by name; `colab/run_all.py` checks it):
`7de74a7ffe8363942b60ec8f2b3c15691603af07f9fd3341dbe00dfffabbad60`.

| File | Purpose |
|---|---|
| `scripts/rt_cohort.py` | Real-time cohort (protocol Section 4); `--variant SA2` builds the eMAR/MetaVision administration-time cohort. Stops unless the v1.3.3 cohort is reproduced exactly from the raw tables. |
| `scripts/rt_features_check.py` | Vital-sign and laboratory subsets for new stays; builder self-check against `features_mimic/eicu.parquet`; static predictors. |
| `scripts/prereg_common.py` | Per-row feature builders, input sets, learner, paired cluster bootstrap, two-sided p, TOST, Holm, cohort loader, `MIN_EVENTS`. |
| `scripts/study1_rt.py` | Study 1 (E1, ladder designs, S10 cross-fitting); `--cohort` selects a sensitivity cohort. |
| `scripts/study2_onset.py` | Study 2 (onset-anchored window ends, Theta, D1 floor rule, D2 d' scale); `--cohort`, `--win`, `--scheme`, `--model`, `--no_indicators`. |
| `scripts/prereg_primary.py` | Holm adjustment of H1 and H2 and the pre-registered wording of Section 9. |
| `scripts/sensitivity_cohorts.py` | SA1, SA3, SA4 cohorts and the SA9 status, with self-checks. |
| `scripts/get_mimic_code_tables.py`, `scripts/concordance_mimic_code.py` | Ancillary concordance with the MIMIC Code Repository concepts (MIMIC-IV v3.1). |
| `tests/test_rt_cohort*.py`, `tests/test_prereg*.py`, `tests/test_sensitivity.py` | Synthetic-data tests of every rule and of every script from the command line. No patient data. |
| `colab/` | Helpers used in Google Colab: data set-up, cohort build, permuted-label dry run, sensitivity cohorts, SA2, and `run_all.py`, which runs the single real run in a fixed order, refuses any other code version and records the code SHA-256 of every run in `run_manifest.csv`. |
| `colab/seed_range.py` | Added after the run (D9): range of E1 and Theta across training seeds 42 to 44. Leaves `scripts/*.py` unchanged. |
| `colab/posthoc_analyses.py`, `colab/run_posthoc.py` | Added after the run: registered estimand S7 (D10) and the post-hoc analyses (D11). Import the frozen modules unchanged and check their SHA-256. |
| `colab/final_checks.py`, `colab/test_final_checks.py` | Added after the run: the final checks (D13) and their synthetic test. |
| `colab/published_limits.py`, `colab/test_published_limits.py` | Added after the run: sensitivity analysis with the published antibiotic-culture limits (D15) and its synthetic test. |
| `colab/registered_counts.py` | Added after the run (D12): counts of stays with a vasopressor but no qualifying lactate, eICU-CRD hospitals without a recorded vasopressor, and eICU-CRD discharge status. No model is fitted. |

Order: `colab/setup_data.py` -> `colab/run_rt.py` -> `scripts/rt_features_check.py` -> `colab/run_sa_prep.py` -> `colab/run_sa2.py`
-> `scripts/get_mimic_code_tables.py` (all before the freeze; counts only) -> after the release: `colab/run_all.py --confirm_frozen v2.0.0-prereg`
-> `colab/seed_range.py` -> `colab/run_posthoc.py`.

## Order of execution (v1.x, manuscript version 1)

1. Run the notebook to produce, in the project folder, `cohort_final_mimic.parquet`, `features_mimic.parquet`, `features_eicu.parquet`, `sofa_hourly.parquet`, `sofa_hourly_eicu.parquet` and the other intermediate tables.
2. `python scripts/extended_analysis_v3.py --out <project folder> [--save_preds]`. The run flags a MISMATCH if the primary random forest does not give AUROC 0.778 (temporal test) and 0.783 (eICU-CRD) within 0.005. `--save_preds` writes patient-level predictions to `results/private/`; they must stay private.
3. `python scripts/ladder_analysis.py --out <project folder>` (random forest; outputs in `<project folder>/ladder/`), then `python scripts/ladder_analysis.py --out <project folder> --model LightGBM` (outputs in `<project folder>/ladder_lightgbm/`; the landmark feature tables in `ladder/` are reused). Designs B, C, C-P, C-L and C-PL must reproduce the values of the manuscript (for example, at H = 6 h in the MIMIC-IV test set, AUROC 0.849, 0.995, 0.889, 0.974 and 0.848); the run prints them first.
3a. `python scripts/ladder_analysis.py --out <project folder> --outcome vaso_any` and `--outcome vaso_2h` (after step 3; outputs in `<project folder>/ladder_outcome_vaso_any/` and `ladder_outcome_vaso_2h/`; the landmark tables of step 3 are reused and not changed), then `python scripts/summarize_outcome_sensitivity.py --out <project folder>`. Control for the stay selection: `--outcome primary_kept_vaso_any` and `--outcome primary_kept_vaso_2h` run the PRIMARY outcome on exactly the stays that remain under the alternative rule, so that the effect of removing stays can be separated from the effect of changing the outcome definition; the summary script includes them when their folders exist. At H = 6 h in the MIMIC-IV test set, design B should give AUROC 0.791 (`vaso_any`), 0.785 (`vaso_2h`), 0.856 (`primary_kept_vaso_any`) and 0.853 (`primary_kept_vaso_2h`); the summary script prints the rule check. Add `--model LightGBM` to the commands for the second learner.
3b. `python scripts/sequence_analysis.py --out <project folder> --only_build` (builds the tensors in `<project folder>/sequence/` and runs the self-check; they contain patient-level data and must stay private), then `python scripts/sequence_analysis.py --out <project folder>` (GPU runtime recommended; 4 designs x 2 horizons x 5 networks). Outputs: `sequence_results.csv`, `sequence_paired_differences.csv`, `sequence_training.csv`, `sequence_log.txt`.
3c. `python scripts/zhou_design_analysis.py --out <project folder> --only_build` (builds the emulated cohorts in `<project folder>/zhou_emulation/` and runs self-checks S1-S3; patient-level, keep private), then `python scripts/zhou_design_analysis.py --out <project folder>` (about 1 h on CPU; `--model LightGBM` for the sensitivity analysis). Then `python scripts/zhou_design_analysis.py --out <project folder> --variants full,L --tag L` adds the input set without lactate only (SOFA kept) to separate files; the shared `full` rows must reproduce the first run exactly (the log says so).
4. `python scripts/diagnose_sofa.py`, `diagnose_cns.py`, `diagnose_gcs_missing.py`, `diagnose_gcs_raw.py` (each with `--out <project folder>`).
5. `python scripts/sensitivity_future_info.py --out <project folder> --mimic_base <MIMIC-IV folder> --eicu_src <eICU-CRD folder> --preds_dir <project folder>/results/private`.

The scripts were run in Google Colab with the paths of the original project; adjust the `--out` and data paths to your environment. Random seed 42 is used throughout.

## Outputs

Aggregated tables and figures only (CSV, PNG, `results_summary.txt`, `results_status.json`). Every number in the manuscript is traced to an output file in its Evidence map.

## Data access, ethics and licence

- Data: PhysioNet credentialed data use agreements (MIMIC-IV, eICU-CRD).
- Licence: MIT (see `LICENSE`).
- Citation: cite the Zenodo record of the release you use. v1.0.0: 10.5281/zenodo.23823508; v1.1.0: 10.5281/zenodo.23966353; v1.2.0: 10.5281/zenodo.24053027; v1.3.0: 10.5281/zenodo.24221633; v1.3.2: 10.5281/zenodo.24368485; v1.3.3: 10.5281/zenodo.24380922; v2.0.0-prereg (the pre-registered code freeze): 10.5281/zenodo.25137364.
