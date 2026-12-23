# Changelog

## Published antibiotic-culture limits (2026-12-23, after v2.0.0-prereg)

- `DEVIATIONS.md`: D15 (plan and reading rules of a sensitivity analysis with the published limits, committed before the run; results).
- `colab/published_limits.py` and `colab/test_published_limits.py` (new): the analysis and its synthetic test. The frozen scripts are imported unchanged.
- No file in `scripts/` was changed (same SHA-256 as the frozen release).

## Post-hoc final checks (2026-12-22 and 2026-12-23, after v2.0.0-prereg)

- `DEVIATIONS.md`: D13 (plan and reading rules committed before the run; amendment before part theta was run again; results).
- `colab/final_checks.py` and `colab/test_final_checks.py` (new): the final checks and their synthetic test. The frozen scripts are imported unchanged.
- `DEVIATIONS.md`: D14 (limits for pairing antibiotics and cultures in MIMIC-IV are the reverse of the published rule).
- `README.md`: authorship note.
- No file in `scripts/` was changed (same SHA-256 as the frozen release).

## Documentation only (2026-12-21, after v2.0.0-prereg)

- `README.md`: title of the current manuscript, public status and date of the OSF registration, DOIs of releases v1.3.2, v1.3.3 and
  v2.0.0-prereg, and the scripts added after the run (`colab/seed_range.py`, `colab/posthoc_analyses.py`, `colab/run_posthoc.py`).
- `CITATION.cff`: title of the current manuscript.
- `DEVIATIONS.md`: title of D11 corrected ("in anticipation of peer review"), with a dated note; times of registration and
  code freeze added; OSF update of
  2026-12-21 recorded.
- `DEVIATIONS.md`: D12 (registered items missing from the report, after an item-by-item comparison with the protocol); `colab/registered_counts.py` (new): the counts reported in D12.
- No file in `scripts/` was changed: SHA-256 7de74a7ffe8363942b60ec8f2b3c15691603af07f9fd3341dbe00dfffabbad60, as in the frozen release.

## v2.0.0-prereg (2026-12-12): code freeze of the pre-registered analyses

Pre-registration: OSF https://osf.io/rbkyv (embargoed). At the freeze no analysis of real outcome labels had been run; only
the pre-freeze steps allowed by protocol Section 12 (synthetic tests, cohort counts, permuted-label dry run). Code SHA-256
(scripts/*.py): 7de74a7ffe8363942b60ec8f2b3c15691603af07f9fd3341dbe00dfffabbad60.

- `colab/` (new): Colab helpers, including `run_all.py` for the single real run.

- `scripts/rt_cohort.py` (new): real-time cohort of protocol Section 4. Cohort entry and the index hour t0 use only
  information charted by then: antibiotic-culture pairs enter at the later of the two known times; cultures are
  handled per specimen (earliest timed row; date-only specimens known at 23:59:59); midnight-timestamp audit for
  antibiotic orders and cultures; eICU-CRD known time = max(first antibiotic, earliest culture or sepsis diagnosis).
  Before any RT output, the same raw tables processed with the v1.3.3 rules must reproduce cohort_final_mimic.parquet
  and the eICU-CRD cohort of features_eicu.parquet exactly (the run stops otherwise). Hourly SOFA is extended to RT
  candidates not covered by v1.3.3 with a port of notebook cell 23 that must first reproduce sofa_hourly.parquet.
  Outputs: private cohort files and aggregated flow, overlap, index-shift, timestamp-audit and date-only tables.
- `tests/test_rt_cohort.py` (new): 31 rule tests on hand-made tables (culture after/before antibiotic, date-only and
  mixed specimens, SOFA never >= 2, several pairs, window, discharge, prevalent shock, first qualifying stay,
  v1.3.3 reproduction, midnight audit, eICU rules, SOFA port).
- `scripts/prereg_common.py`, `rt_features_check.py`, `study1_rt.py`, `study2_onset.py`, `prereg_primary.py` (new):
  per-row feature builders (self-checked against features_mimic/eicu.parquet), Study 1 (E1, S6, S8, S10), Study 2
  (incidence-density sampling, window-end curve, Theta, eICU replication, exploratory variants, SA5/6/7/8/10 switches),
  Holm across H1 and H2 with the Section 9 rules; `--permute_labels` dry run of protocol Section 12.
- `tests/test_prereg.py`, `test_prereg_e2e.py`, `test_prereg_main.py` (new): builder leakage, input-set sizes (77/71/62/46),
  sampling invariants, planted-signal tests (jump vs steady rise), command-line runs, Section 9 rules.
- `VALIDATION_simulations.md` (new): calibration of the registered bootstrap by simulation (Theta and E1).
- `scripts/sensitivity_cohorts.py` (new): cohort and label variants SA1 (prevalent-shock exclusion from data at or before t0),
  SA3 (eICU-CRD without the diagnosis route), SA4 (strict-lactate outcome); SA9 status; self-checks that stop the run.
- `scripts/rt_cohort.py`: `--variant SA2 --emar` (antibiotic time from eMAR administrations, drug and route filters inherited
  through pharmacy_id; eMAR-era admissions saved for the reference run SA2ref); eICU-CRD loading moved into
  `load_eicu_raw()` / `eicu_frame()` (no change of output, end-to-end tests unchanged).
- `scripts/rt_features_check.py`: `--variant SA2` (subsets and static predictors of the SA2 stays).
- `scripts/prereg_common.py`: `load_cohort()` and `COHORTS`; `load_sources(..., extra_dirs)`.
- `scripts/study1_rt.py`, `scripts/study2_onset.py`: `--cohort {primary,SA1,SA2,SA2ref,SA3,SA4}`; Study 2 refuses SA1; rows of
  non-primary runs are never labelled PRIMARY.
- `scripts/get_mimic_code_tables.py`, `scripts/concordance_mimic_code.py` (new): ancillary concordance with mimic-code
  (Sepsis-3 membership, suspected-infection time, hourly SOFA by component, vasopressor hours; SOFA AUROC after the freeze).
- D7: `MIN_EVENTS = 100` in prereg_common.py; study1_rt.py and study2_onset.py report a set with fewer events as not estimable.
- `tests/test_sensitivity.py` (new); `tests/test_prereg_main.py` extended to the `--cohort` runs.
- `DEVIATIONS.md` (new): D1 interpretability rule for Theta (A(-4), A(-1), A(+2) all < 0.60); D2 Theta on the d' scale
  (exploratory) and the reading of a negative Theta; D3 implementation clarifications; D4 sensitivity analyses still to
  implement before the freeze (SA1-SA4, concordance with mimic-code); D5 pre-freeze counts known to the authors.
- `tests/test_rt_cohort_e2e.py` (new): the whole script on synthetic raw files in the notebook layout, including the
  SOFA extension and a corrupted v1.3.3 file that must stop the run.

## v1.3.3 (DOI to be added after the release)

- `scripts/post_onset_exposure.py` (new): for event stays in the evaluation sets (MIMIC-IV temporal test, eICU-CRD external), computes how much of the design-C predictor window lies after shock onset (hours after onset, share of stays with a vital sign, laboratory value or lactate after the onset hour, SOFA input hour, vasopressor running at the last predictor hour), with design B as a check. It stops if the onset derived from the hourly tables does not match `outcome_definitions.onset_frame`. Only aggregated outputs are written (manuscript Table A21).
- `tests/test_post_onset.py` (new): compares the script with a brute-force computation on synthetic tables. No existing script or result changed.

## v1.3.2 (documentation and environment only; DOI 10.5281/zenodo.24368485)

- `README.md`: manuscript title updated to the current title and a scope sentence added.
- `requirements.txt`: all packages pinned to the Colab environment (`pip freeze`, Python 3.13.16), including pyarrow, matplotlib, joblib and torch; the 30 October run printed numpy 2.1.3. No code, script or result changed.
## v1.3.1 (DOI to be added after the release)

- `scripts/lab_linkage_audit.py` (new): audit of how MIMIC-IV laboratory measurements were linked to ICU stays. The extraction links `labevents` by `subject_id` and time window, not by `hadm_id`; the script counts the rows and stays whose laboratory row has the admission identifier of the stay, no admission identifier, or the identifier of another admission, in the hourly-SOFA/outcome window and in the predictor window, and the stays in which the last lactate and last creatinine would change if rows of another admission were removed. Only aggregated outputs are written.

## v1.3.0 (DOI 10.5281/zenodo.24221633)

- `scripts/window_cumulative.py` (new): window designs that separate the end of the predictor window from its length (B, B_wide, C, C_star, B_short, C_short, each also without vasopressor-derived and lactate inputs), paired cluster-bootstrap contrasts, three random-forest seeds, data-availability table, and the lead-time analysis with symmetric conditioning of non-events (evaluation only). The rebuilt features are checked against the primary and ladder feature tables before any model is fitted. Options `--test_groups` and `--tag` restrict the MIMIC-IV test set to given anchor-year groups (calendar-period sensitivity).
- `scripts/revision_audits.py` (new): (1) lactate measurement by outcome and the stays with a vasopressor after the index hour but no lactate within +-6 h of any vasopressor hour (cannot be classified as shock); (2) AUROC of the primary models by anchor-year group; (3) eICU-CRD recording of vasopressors and lactate by hospital and AUROC in hospital subsets. The primary outcome is re-derived from the hourly tables and must reproduce the labels, otherwise the run stops. Only aggregated outputs are written.
- `scripts/outcome_definitions.py`, `scripts/ladder_analysis.py`: new outcome rule `--outcome primary_post` (and the control `primary_kept_primary_post`): a vasopressor hour after the index hour and a lactate >2 mmol/L within +-6 h of it charted after the index hour, so that no lactate in the predictor window of design B can contribute to the label. Same stays, predictors and models; only the label differs. Existing rules and outputs are unchanged.
- `tests/test_edges.py` (new): records placed exactly at the window edges are in or out as intended in both builders. `tests/test_outcomes.py`: end-to-end test of `primary_post` added.

## v1.2.0 (DOI 10.5281/zenodo.24053027)

- `scripts/outcome_definitions.py` (new) and `scripts/ladder_analysis.py --outcome {primary,vaso_any,vaso_2h}`: sensitivity analysis of the outcome definition without any lactate criterion (vasopressor only, or vasopressor for at least two consecutive hours). Same stays and predictors; only the label changes; stays with the alternative outcome present at the index are removed. The default (`primary`) is unchanged. The run stops unless the primary outcome re-derived from the hourly table reproduces the primary labels exactly.
- `--outcome primary_kept_vaso_any|primary_kept_vaso_2h`: control that keeps the primary labels on the stays retained under the alternative definition (separates stay selection from outcome definition).
- `scripts/summarize_outcome_sensitivity.py` (new): one summary table and three decision rules fixed before the runs.
- `tests/test_outcomes.py` (new): synthetic-data tests, including an end-to-end run.

## v1.1.0 (DOI 10.5281/zenodo.23966353)

- `scripts/ladder_analysis.py`: added the matched ablations B-P, B-L and B-PL (design B without the vasopressor-derived inputs, without lactate, without both) and the paired contrasts C-P minus B-P, C-L minus B-L and C-PL minus B-PL (`ladder_paired_differences.csv`, comparisons labelled "(matched inputs)").
- `scripts/ladder_analysis.py`: added `--model {RF,LightGBM}`. LightGBM uses the fixed hyper-parameters of `extended_analysis_v3.py` and handles missing values natively; its outputs go to `ladder_lightgbm/`. The landmark feature tables are shared (`ladder/`).
- The results of designs B, C, C-P, C-L and C-PL are unchanged (each design is fitted independently with the same seed).
- `scripts/sequence_analysis.py` (new): the controlled experiment with a GRU on the hourly 24-h time course (designs B, C, B-PL, C-PL), with a self-check against the primary feature tables; `tests/` with synthetic-data tests (bin edges, self-check, absence of look-ahead, pipeline).
- `scripts/zhou_design_analysis.py` (new): emulation of the design of Zhou et al. (first-24-h predictors, shock at any time during the stay) inside the project cohort, with the decomposition into early and late events, the vasopressor/lactate ablation, and self-checks S1-S3 against the primary tables; `tests/test_zhou.py` and `tests/synthetic_zhou.py` (cohort rules, shock onset and all features against an independent implementation, leakage, pipeline).
- `scripts/zhou_design_analysis.py`: `--variants` (full, PL, L = without lactate only) and `--tag` (separate result files); a second run reports whether it reproduces the shared `full` rows of the first run exactly.
- `requirements.txt`: added torch.

## v1.0.0

First release (DOI 10.5281/zenodo.23823508).
