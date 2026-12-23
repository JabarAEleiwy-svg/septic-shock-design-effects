# Deviations and clarifications relative to the registered protocol

Registration: OSF https://osf.io/rbkyv (embargoed at registration; public since 2026-12-14), registered 2026-12-12 at 00:15 UTC; code freeze 2026-12-12 at 21:51 UTC (commit f2b818b).
Entries D1 to D8 were made **before the code freeze and before any analysis of real outcome labels for Studies 1 and 2**.
Entries D9 to D15 were made **after the single run**, when the primary results were known; each says so.
At the time of entries D1 to D8 the authors had seen only the pre-freeze outputs the protocol permits (Section 12): cohort
counts of the real-time cohort (rt_log.txt, rt_counts.csv), the continuity checks and the builder self-checks. No AUROC,
contrast or Theta from real labels existed.

Each entry states what changed, why, and what it does NOT change.

---

## D1. Interpretability rule for Theta (addition)

**What.** The p-value of Theta (primary H2, and S1, S2, S5) is not interpreted when A(-4), A(-1) and A(+2) of that input set
are **all** below 0.60. The estimate and its interval are still reported. In prereg_primary.py the pattern is then
`not_interpretable`, with a fixed sentence.

**Why.** Simulation with the real feature builders and the registered sampling (VALIDATION_simulations.md) showed that the
registered fixed-model bootstrap is calibrated when the models carry real signal (SD of Theta across datasets / bootstrap SE
= 1.01 under a steady pre-onset rise; Theta detected in 10/10 datasets with a jump at onset), but anti-conservative when the
models learn nothing (ratio 1.66 to 2.19; p < 0.05 in 2/10 to 5/10 datasets). In that situation most of the variability comes
from model training, which a bootstrap with fixed models does not see (Bengio and Grandvalet, J Mach Learn Res 2004;
Nadeau and Bengio, Mach Learn 2003).

**Why this form of the rule.** The rule is applied to the three window ends that define Theta and requires all three to be
below the floor. A rule on the pre-onset window ends alone would have excluded the scenario H2 is designed to detect: in the
simulated jump, A(-4) = 0.59 and A(-1) = 0.60 while A(+2) = 0.82. The floor 0.60 lies between the miscalibrated scenarios
(all A about 0.50) and the lowest calibrated one (maximum A 0.62).

**What it does not change.** The primary estimand, its test and the Holm family. The p-value of H2 stays in the Holm
adjustment even when Theta is not interpreted, because removing it after the data are seen would inflate the error rate for
H1. The rule cannot turn a non-significant result into a significant one.

## D2. Theta on the d' scale (exploratory addition) and the reading of a negative Theta

**What.** Theta is also reported on the d' scale, d' = sqrt(2) * probit(AUROC), with the same bootstrap resamples, for every
input set and database, labelled "exploratory (D2)". AUROC is bounded to [0.001, 0.999] before the transform, because a
bootstrap AUROC can reach 1.0. In prereg_primary.py the sentence for a significantly negative Theta on the AUROC scale now
states that it is not interpreted as slower accrual at onset and points to the d' scale.

**Why.** AUROC saturates: an equal gain in separation gives a smaller gain in AUROC as AUROC rises. In simulation near the
AUROC ceiling, a steady pre-onset rise with no jump gave Theta = -0.061 on the AUROC scale (significant in 8/8 datasets) and
a real jump gave Theta = -0.010 (detected in 1/8). On the d' scale the same data gave about 0 for the steady rise and +1.48 for
the jump (10/10). At realistic AUROC (0.59 to 0.82) both scales behaved correctly. Under an equal-variance binormal model,
d' is linear in the separation of the score distributions; this assumption is the reason the d' result stays exploratory.

**What it does not change.** The primary estimand stays on the AUROC scale, as registered. The d' result is never used to
reverse a primary conclusion (protocol Section 9, wording commitments).

## D3. Clarifications of the implementation (no change of intent)

1. **First ICU stay of the admission** (Section 4): selected among the stays whose infection window contains a qualifying
   pair, i.e. the window rule first and the first-stay rule second. This is the order of the v1.3.3 notebook, which the
   protocol says is kept ("as before"); the continuity check reproduces the v1.3.3 cohort exactly (29,566 of 29,566 stays).
2. **Midnight audit** (Section 4, records without a time, rule 4): ratios 0.74 (prescriptions.starttime) and 1.01
   (microbiologyevents.charttime), both below 3, so no timestamp is treated as date-only. The data contain 0 date-only and 0
   mixed culture specimens, so the date-only rules of Section 4 affect no stay; SA9 is therefore reported as not applicable.
3. **Random-time controls** (Section 7, exploratory): "a reference hour drawn uniformly over their stay" is implemented as an
   integer hour uniform over [7, ICU hours - 4], further limited to at most onset - 5 for controls that later develop shock,
   so that the risk-set condition of the primary design still holds.
4. **S10** (cross-fitted E1) uses one training seed (42), as Study 1; the protocol did not specify the seeds of S10.
5. **eICU-CRD in Study 2**: events and controls are sampled within the whole eICU-CRD cohort (no folds), and models are
   fitted on all MIMIC-IV sampled rows for the same window end and input set, as Section 7 states.
6. **File names.** Section 13 lists scripts/feature_builder.py, onset_anchored.py and a `--cohort` option of
   ladder_analysis.py. The same content is in scripts/prereg_common.py (builders, input sets, learner, bootstrap), study1_rt.py
   (Study 1 in the RT cohort; ladder_analysis.py is left unchanged so the published v1.3.3 results stay reproducible),
   study2_onset.py (Study 2), sensitivity_cohorts.py (SA1, SA3, SA4) and prereg_primary.py (Holm and the Section 9 wording).
   The tests are tests/test_rt_cohort*.py, test_prereg*.py and test_sensitivity.py. run_all.py runs the single real run in a
   fixed order after the freeze, refuses any other code version and records the SHA-256 of the code for every run.
7. **Bootstrap resamples**: 2,000 for every Study 1 and Study 2 contrast (the protocol fixed 2,000 for the primary tests and
   did not specify the number for secondary contrasts).

## D4. How the registered sensitivity and ancillary analyses are implemented

All of them are implemented and tested on synthetic data before the freeze (tests/test_sensitivity.py, tests/test_prereg_main.py).
None is dropped. Each changes one choice of the primary analysis and is run with the same scripts (`--cohort <name>`), so the
models, sampling, bootstrap and outputs are those of the primary runs; output folders carry the variant's name and no row of a
sensitivity run is labelled PRIMARY.

* **SA1** (Study 1; `sensitivity_cohorts.py`, `--cohort SA1`). A stay is excluded only if the shock rule is already met using
  hours at or before t0 alone: a vasopressor hour h <= t0 with lactate > 2 in rows h-6 .. h+6 restricted to hours <= t0 (the
  same row window as the outcome rule). Stays whose labelled onset is at or before t0 but not knowable there are kept, with
  hours_to_shock <= 0, and so count as events for every horizon, as the protocol states. Lactate is placed at its charttime
  hour, as everywhere else in the study. Self-checks: every stay excluded under SA1 is excluded in the primary cohort; SA1 only
  adds stays; the added stays have the same data coverage.
* **SA2** (`rt_cohort.py --variant SA2 --emar emar.csv.gz`, then `rt_features_check.py --variant SA2`; `--cohort SA2`).
  The antibiotic definition is unchanged: an eMAR row counts if its pharmacy order (pharmacy_id) is a prescriptions row that
  passes the v1.3.3 drug and route filters, and if event_txt records a dose given (Administered, Delayed Administered, Partial
  Administered, Started, Delayed Started, New Bag, Delayed New Bag, Restarted). Its charttime replaces prescriptions.starttime in
  every rule (pairing, def(p), known(p), midnight audit). **Clarification needed by the data:** eMAR was introduced at the
  hospital during 2011-2013, so admissions before it have no administration time and leave the SA2 cohort. To keep SA2 an
  analysis of the time source and not of a different population, the primary analysis is also re-run on the primary cohort
  restricted to the same eMAR-era admissions (**SA2ref**, `--cohort SA2ref`); SA2 is read against SA2ref, and both are
  reported. eICU-CRD is unchanged in SA2 and SA2ref. The emar table of MIMIC-IV v3.1 is downloaded from PhysioNet under the
  same credentialed access; its file name, size and SHA-256 are recorded before use.
* **SA3** (`sensitivity_cohorts.py`, `--cohort SA3`). eICU-CRD infection from antibiotic plus culture only: the diagnosis
  route is emptied and every other rule, including t0, is recomputed. Before that, the same code with the diagnosis route must
  reproduce cohort_rt_eicu.parquet exactly from the raw tables, or the script stops. MIMIC-IV is unchanged.
* **SA4** (`sensitivity_cohorts.py`, `--cohort SA4`). primary_post of v1.3.3 (outcome_definitions.py): the onset hour must be
  after t0 and only lactate from hours after t0 can satisfy lactate > 2. The cohort is the primary cohort; only onsets change
  (later, or none). Self-checks: the primary onset re-derived from the hourly tables equals the cohort labels for every stay;
  the hourly grids have no gaps; no SA4 onset precedes the primary onset.
* **SA9**: not applicable (D3, item 2); sensitivity_cohorts.py re-reads the audit files and states it.
* **SA5-SA8, SA10**: switches of the study scripts (`--win 6`, `--model LightGBM`, `--scheme temporal`, per-fold AUROC
  always reported, `--no_indicators`), unchanged.
* **Concordance with mimic-code** (`get_mimic_code_tables.py`, `concordance_mimic_code.py`). The protocol says the concepts
  are "built locally from the same MIMIC-IV v3.1 release". They are taken instead from the official BigQuery dataset
  physionet-data.mimiciv_3_1_derived, the version-specific dataset that PhysioNet grants with credentialed access to v3.1 (the
  account of this study can query mimiciv_3_1_* but not the unversioned mimiciv_* datasets); the script records the release
  from its _metadata table when readable, otherwise from the dataset name, and stops unless it is 3.1.
  The result is the same code applied to the same release, without a local rebuild of every concept from the raw files.
  Pre-specified details: membership is compared at the admission level among adult admissions with an ICU stay (this study:
  an RT candidate stay; mimic-code: a sepsis3 stay); the suspected-infection time compared is def(p) of the pair that sets t0;
  hourly SOFA is compared on ICU hours of RT candidate stays, matching this study's hour hr to the mimic-code row whose
  starttime falls in hr (alignment 0; the -1 h and +1 h alignments are shown, not chosen); vasopressor hours count
  norepinephrine, epinephrine, dopamine, phenylephrine or vasopressin at a non-zero rate during the hour (dobutamine and
  milrinone are excluded, as in this study's any_pressor). The "effect on SOFA AUROC" is the AUROC of the SOFA total at t0 for
  shock within 6 h in the MIMIC-IV temporal test (Study 1 analysis set at H = 6 h), with this study's SOFA, with mimic-code's
  sofa_24hours, and with each component whose exact agreement is below 90% replaced by mimic-code's. This part uses outcome
  labels and is run only after the freeze (`--sofa_auroc`); the label-free parts are run at the same time.

## D5. Pre-freeze facts known to the authors (supplement to protocol Section 1)

From the permitted dry runs: real-time cohort 31,026 MIMIC-IV stays (2,734 events after t0) and 5,308 eICU-CRD stays
(362 events, 111 hospitals); 8,374 MIMIC-IV stays excluded because shock began at or before t0; Study 1 test events at
H = 6 h: 275 (eICU-CRD 212); Study 2 events: 1,339 (eICU-CRD 147). These counts were seen before the freeze. They fix the
precision expected for E1 (MDE about 0.034 in the temporal test; about 0.015 for S10) and for Theta (about 0.018 to 0.027).

## D6. Permuted-label dry run

Run with lighter settings (100 trees, 200 resamples, one seed) because it tests the code on the real files and measures run
time; it is not an analysis. Study 1 under permutation is a clean null (the analysis sets do not depend on the label). Study 2
is not: a permuted onset hour still has to fit each stay's own ICU length through the sampling rules (onset >= 7 h, in the ICU
at onset + 4 h), so labels and data stay linked; on synthetic data this gave AUROCs below 0.60 with some p < 0.05, all flagged
by D1. The Study 2 dry run is therefore a check of the code and of run time only; calibration of the Study 2 bootstrap rests on
the simulations of VALIDATION_simulations.md. Only aggregated outputs of the dry run (dryrun_summary.csv) were seen.

Result of the dry run on the real files (2026-12-12, code of this commit; aggregated output only): both scripts finished
(Study 1 6.8 min, Study 2 10.3 min at the light settings). Study 1: 40 AUROCs between 0.477 and 0.528, none with a 95% CI
excluding 0.5, 0 of 21 contrasts with p < 0.05. Study 2: 64 curve points between 0.471 and 0.561; 3 of 32 rows with p < 0.05;
rule D1 flagged all 32 Theta rows as not interpretable, as intended.

## D7. Minimum number of events for an estimate, and SA3 not estimable

**What.** An AUROC, a contrast or a Theta is estimated only in an evaluation set with at least 100 events; otherwise the set is
reported with its counts as "not estimable (fewer than 100 events)" and no model output is shown for it. Implemented as
`MIN_EVENTS = 100` in prereg_common.py (study1_rt.py, study2_onset.py; the `--min_events` switch exists only for the synthetic
tests). The threshold follows the usual minimum for validating a prediction model (at least 100 events; Vergouwe et al.,
J Clin Epidemiol 2005; Collins et al., Stat Med 2016).

**Why now.** The counts of the sensitivity cohorts (sensitivity_cohorts.py, 2026-12-12; counts only, no model) showed that
removing the diagnosis route in eICU-CRD (SA3) leaves 125 of 5,308 stays, 7 events after t0 and 8 hospitals: microLab is
recorded in few eICU-CRD hospitals, so nearly every eICU-CRD stay enters through the diagnosis route. With 7 events neither an
AUROC nor a contrast is estimable, and a model fitted there would only add noise. **SA3 is therefore reported as not estimable,
with its counts.** Its question (do retrospective diagnosis entries matter?) is addressed in part by the primary rule itself,
which already takes the time of the diagnosis entry as the time the infection is known. Every primary and secondary set of the
primary analysis has more than 100 events (Study 1 at H = 6 h: MIMIC-IV test 275, eICU-CRD 212; Study 2: MIMIC-IV 1,339,
eICU-CRD 147), so the rule changes nothing there.

**Other counts of the sensitivity cohorts (seen before the freeze).**
SA1: of the 8,374 MIMIC-IV stays excluded for shock at or before t0, 7,991 (95.4%) were already knowable from data at or
before t0; 383 are added back as events (eICU-CRD: 601 of 644; 43 added). SA4: 300 of 2,734 MIMIC-IV events (11.0%) disappear
and 60 move later when only lactate after t0 may qualify (eICU-CRD: 45 of 362 lost, 21 later); events within 6 h fall from
1,392 to 1,055. SA9: no record would change. The primary onset was reproduced from the hourly tables for every stay
(0 differences) and the eICU-CRD RT cohort from the raw tables (0 differences).


## D8. SA2 uses every administration record: eMAR plus MetaVision ICU antibiotics

**What.** In SA2 the antibiotic time is the time of an administration recorded either in eMAR (as in D4) or in the ICU
clinical information system (MetaVision, inputevents rows whose ordercategoryname contains "Antibiotics", rows with
statusdescription "Rewritten" excluded), both restricted to the eMAR-era admissions. `rt_cohort.py --sa2_source emar+icu`
(default); `--sa2_source emar` keeps the eMAR-only build for description.

**Why.** The first SA2 build with eMAR alone (2026-12-12, counts only; SHA-256 of emar.csv.gz
1c147c152c8cc12dfb22bd2b26328ec7817100bbcc4e84dd8fcb92960a01fdec, 811,305,629 bytes) kept 13,326 stays against 16,492 for
the primary cohort of the same eMAR-era admissions (SA2ref): 3,786 SA2ref stays had no qualifying pair once only eMAR
administrations counted, and 126,303 admissions had an antibiotic administration in eMAR against 234,669 with an
antibiotic order. MIMIC-IV records ICU medication inputs in the ICU module (MetaVision), so an eMAR-only SA2 would mix the
question it is meant to answer (order time vs administration time) with a different one (which documentation system holds
the dose). Using both administration records keeps SA2 on its question. The change was made from these counts, before
any model was fitted to an SA2 cohort. Of the 12,706 stays in both SA2 (eMAR only) and SA2ref, t0 was unchanged in 8,442,
later in 2,829 and earlier in 1,435 (median 0 h; 90th percentile 3 h), and 0 records were date-only; the eMAR midnight audit
ratio was 1.98 (no date-only treatment).

Second SA2 build, eMAR plus MetaVision (2026-12-12, counts only): 128,262 eMAR-era admissions with an antibiotic
administration (eMAR 126,303; MetaVision 26,200; both 24,241). SA2 cohort 15,991 stays (1,312 with shock after t0) against
SA2ref 16,492 (1,530); 15,371 in both, 1,121 in SA2ref only (6.8%, against 23% with eMAR alone), 620 in SA2 only. Among
stays in both, t0 unchanged in 9,623, later in 3,882, earlier in 1,866 (median 0 h, 75th percentile 1 h, 90th percentile
4 h, maximum 78 h). eMAR midnight audit ratio 2.55, below the limit of 3 (no date-only treatment); 0 date-only cultures.

mimic-code tables (2026-12-12): physionet-data.mimiciv_3_1_derived, _metadata readable: MIMIC-IV 3.1, mimic-code v3.0.0,
commit f968e7a9ea660351cfbc784e902e39c67da2b92a. Downloaded: sepsis3 32,899 stays; sofa 4,353,889 stay-hours for 40,855 of
the 40,862 RT candidate stays; vasoactive_agent 580,258 rows for 18,004 stays. No comparison has been run.

## D9. Training-seed range of E1 and Theta (registered reporting item added after the freeze)

**What.** Section 8 registers that training variability of the primary estimates is reported "as the range across training
seeds 42-44". The frozen code (v2.0.0-prereg) estimates E1 with seed 42 (the Study 1 settings) and Theta from predictions
averaged over seeds 42-44, as registered, but does not output the per-seed estimates. This omission was found on 2026-12-13,
after the freeze and after the primary results were seen. It is corrected by `colab/seed_range.py`, which changes no
character of the frozen code (it checks the SHA-256 of scripts/*.py): Study 1 runs the frozen study1_rt.py once per seed,
replacing only the seed list passed to prereg_common.fit_predict; Study 2 runs the frozen study2_onset.py with its existing
`--seeds` option, one seed at a time (primary input set, MIMIC-IV). The seed-42 Study 1 run must reproduce the registered E1
within 0.002 or the script stops; on synthetic data it reproduced it exactly.

**Run-to-run numerical variation (found 2026-12-14).** study2_SA10 was interrupted (the laptop went to sleep) and re-run by
run_all.py from the start with the same frozen code and data: the primary-set Theta was +0.0135 (95% CI +0.0030 to +0.0240)
in the interrupted run and +0.0138 (+0.0035 to +0.0239) in the completed one. The feature builders aggregate in DuckDB,
which runs in parallel threads, so floating-point sums can differ in their last digits between runs and move a few tree
splits. Re-runs therefore agree to about 1e-4 in AUROC differences, not bit for bit. This is far below every interval width
and the SESOI and changes no conclusion; it is reported so that a reader who re-runs the release knows what agreement to
expect. The reported results are those of the completed runs recorded in run_manifest.csv.

**Result (run 2026-12-14, colab/seed_range.py; aggregated output seed_range/seed_range.csv).** The seed-42 Study 1 run
reproduced the registered E1 (difference 8.3e-17). Per seed (42 / 43 / 44): E1 (MIMIC-IV temporal test, H = 6 h)
0.0301 / 0.0332 / 0.0316; S10 0.0438 / 0.0456 / 0.0424; Theta (X-OD-ext, MIMIC-IV, one seed per run) 0.0130 / 0.0127 / 0.0100.
Range: E1 0.030 to 0.033; S10 0.042 to 0.046; Theta 0.010 to 0.013. With 200 resamples (descriptive only), the 95% interval
of E1 excluded zero for every seed; that of Theta excluded zero for seeds 42 and 43 but not for seed 44 (-0.0007 to 0.0190).

**What it does not change.** The registered estimates, intervals, p-values, Holm adjustment and Section 9 conclusions are
those of the frozen run. The seed range is reported next to them as registered and is not used to revise any conclusion.

## D10. Secondary estimand S7 not implemented (omission found after the run)

**What.** Protocol Section 3 registers S7: "Landmark random-forest AUROC, AUPRC and comparators (seven-variable logistic,
lactate, SOFA) in the real-time cohort". The frozen code (v2.0.0-prereg) does not compute S7, and no earlier entry of this log
records the omission. It was found on 2026-12-14 while the table mapping every registered estimand to its reported result
(protocol Section 12, Reporting) was prepared, after the primary and sensitivity results had been seen.

**What is reported instead.** S7 is reported as not computed. Two of its parts are available from other registered outputs and
are cited only as such: the random-forest AUROC of design B with all inputs at H = 6 h in the MIMIC-IV temporal test set
(0.862; study1_auroc.csv), and the AUROC of SOFA at t0 for shock within 6 h (0.510; concordance analysis). AUPRC and the
logistic-regression and lactate comparators are not reported.

**What it does not change.** S7 describes baseline performance and enters neither primary hypothesis nor any Section 9
conclusion. No primary or other secondary result changes.

**Completion (planned 2026-12-14, before it was run).** S7 is computed after all by colab/posthoc_analyses.py --part s7, which
imports the frozen modules unchanged (SHA-256 checked) and uses exactly the registered definition: design B with all 77 inputs at
H = 6 h (and 24 h), the seven-variable logistic model of v1.3.3 (age, male, SOFA total, last lactate, minimum MAP, last creatinine,
vasopressor; median imputation with indicators, standardised, C = 1), lactate alone (development median imputed) and SOFA alone
(missing = 0); AUROC and AUPRC with 2,000 cluster-bootstrap resamples. The random forest must reproduce the registered design-B
AUROC (study1_auroc.csv) within 0.002 in every evaluation set, or the script stops and nothing is reported. S7 is then reported
as "registered, computed after the run (D10)".

**Result (run 2026-12-14; aggregated output posthoc_s7/).** All four checks passed: the random forest reproduced the registered design-B AUROC (MIMIC-IV test 0.8616 at H = 6 h and 0.8082 at 24 h; eICU-CRD 0.8481 and 0.8301). MIMIC-IV temporal test, H = 6 h (6,330 stays, 275 events): random forest AUROC 0.8616 (0.8378 to 0.8838), AUPRC 0.3216 (0.2663 to 0.3823); seven-variable logistic 0.7864 / 0.1713; lactate alone 0.7824 / 0.1205; SOFA alone 0.4329 / 0.0381 (AUROC / AUPRC); eICU-CRD external, H = 6 h (5,098 stays, 212 events): random forest AUROC 0.8481 (0.8096 to 0.8804), AUPRC 0.1825 (0.1277 to 0.2524); seven-variable logistic 0.8040 / 0.1400; lactate alone 0.8030 / 0.1404; SOFA alone 0.6471 / 0.0646 (AUROC / AUPRC); MIMIC-IV temporal test, H = 24 h (5,322 stays, 399 events): random forest AUROC 0.8082 (0.7855 to 0.8290), AUPRC 0.3130 (0.2704 to 0.3630); seven-variable logistic 0.7512 / 0.2044; lactate alone 0.7302 / 0.1656; SOFA alone 0.4865 / 0.0782 (AUROC / AUPRC); eICU-CRD external, H = 24 h (4,145 stays, 262 events): random forest AUROC 0.8301 (0.7910 to 0.8599), AUPRC 0.2527 (0.1820 to 0.3407); seven-variable logistic 0.7954 / 0.1939; lactate alone 0.7748 / 0.1847; SOFA alone 0.6219 / 0.0898 (AUROC / AUPRC). Random forest minus seven-variable logistic, AUROC: 0.0752 (0.0543 to 0.0984) in MIMIC-IV and 0.0442 (0.0178 to 0.0721) in eICU-CRD at H = 6 h. SOFA alone uses the registered rule that a missing SOFA scores 0; on the 6,067 MIMIC-IV test stays with a SOFA from both derivations the concordance analysis gave 0.510, and the 263 other stays included 80 events (30%).


## D11. Post-hoc analyses added in anticipation of peer review (planned 2026-12-14, recorded BEFORE they were run)

**Status.** Post hoc. Decided after the primary and sensitivity results were known, in response to anticipated referee questions.
Every table, figure and sentence that uses them carries the label "post hoc (D11)". None can change a registered estimate,
test or Section 9 conclusion (protocol Section 12). This entry and the code are committed before the analyses are run.

**Code.** colab/posthoc_analyses.py, run once by colab/run_posthoc.py. Both import the frozen modules (scripts/*.py) unchanged and
stop unless their SHA-256 equals the frozen release. Tested on the synthetic project of tests/test_prereg_main.py (all checks
reproduced the frozen outputs exactly; restart after interruption gave identical results). Outputs are aggregated only.

**1. Repeated-landmark ("continuous") evaluation of E1.** Question: does the window effect depend on evaluating one prediction
time per stay? Landmarks j = 0, 4, ..., 48 h after t0. At landmark j a stay is at risk if it has no onset up to t0 + j h and is in
the ICU at t0 + j + H + 1 h (H = 6 h); it is an event if onset falls in (t0 + j, t0 + j + H]. Design B: window ends at t0 + j + 1 h;
design C: at t0 + j + H + 1 h; -PL as in Study 1. Random forest with the Study 1 settings, fitted on development-year rows and
evaluated on temporal-test rows and on eICU-CRD; AUROC pooled over landmarks; paired cluster bootstrap (2,000; patient, or
hospital in eICU-CRD). Reported: C - B and C-PL - B-PL (the E1 analogue) with 95% CI, and point estimates by landmark where a
landmark has >= 100 events (D7). Check: landmark 0 must contain exactly the registered Study 1 test-set stays.
Pre-stated reading: an E1 analogue with a 95% CI excluding 0 means the window effect is not an artefact of single-time-point
evaluation; one whose CI includes 0 is reported as such and qualifies, but does not replace, the registered E1.

**2. Theta with training and partition variability.** Question: how uncertain is Theta once model training is part of the
uncertainty? The registered estimator (five patient-grouped folds, incidence-density sampling, random forests averaged over three
seeds; X - OD-ext; window ends -4, -1, +2 h) is repeated 10 times with new fold partitions (fold seeds 1000-1009) and new seed
triples (100-102, ..., 127-129). Within-repetition variance: cluster bootstrap by patient (2,000); between-repetition variance:
spread of the 10 estimates; combined by Rubin's rules (T = W + (1 + 1/R) B; t reference with Rubin's degrees of freedom).
Reported: mean, range, 95% and 90% intervals, TOST within +/-0.02, the share of variance due to training and partition, and the
number of repetitions whose bootstrap interval excludes 0. Check: a first run with the registered folds (seed 42) and seeds 42-44
must reproduce the registered Theta within 0.002.
Pre-stated reading: the registered Theta and its registered conclusion stand as reported; this interval describes how much of
that result depends on one partition and seed set.

**3. Software versions.** The frozen run did not record package versions. posthoc_analyses.py --part versions records the
Python and package versions of the runtime in which the post-hoc analyses run (posthoc_versions/versions.json); they are reported
as the versions of that runtime, not as those of the earlier run.

**Runtime reset during the run (2026-12-14).** The queue finished 'versions' and 's7'; the Colab runtime was then reset while
'continuous' was building its features, before any 'continuous' result existed. The queue was restarted with the same committed
code: 'versions' and 's7' were not rerun (their outputs are kept as produced), and 'continuous' and 'theta_cv' ran from the start.

**Result (run 2026-12-14; aggregated outputs posthoc_continuous/, posthoc_theta_cv/, posthoc_versions/).** Every check passed. (1) Repeated landmarks: landmark 0 contained the 6,330 registered Study 1 test stays; MIMIC-IV 265,748 rows from 30,134 stays (test: 60,015 rows, 6,330 stays, 679 event rows), eICU-CRD 47,221 rows from 5,098 stays (418 event rows). C-PL minus B-PL (E1 analogue): 0.0459 (0.0342 to 0.0576) in MIMIC-IV and 0.0431 (0.0288 to 0.0589) in eICU-CRD; C minus B 0.1191 and 0.0882. Only landmark 0 had at least 100 events, so no later landmark is estimated separately (D7). Under the pre-stated reading, the window effect is not an artefact of single-time-point evaluation. (2) Theta: the check run with the registered folds and seeds gave 0.0121 (registered 0.0121); the ten repetitions gave 0.0101 to 0.0170 (mean 0.0140), each with a bootstrap interval excluding 0. Rubin's rules: 95% CI 0.0027 to 0.0253, 90% CI 0.0045 to 0.0235 (not equivalent within +/-0.02), 19.2% of the total variance from training and partition, df 244. Under the pre-stated reading, the registered Theta stands as reported and does not depend on one partition or seed set; its dependence on the learner, window length and evaluation scheme (SA5-SA7) is unchanged. (3) Versions of the post-hoc runtime: Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, lightgbm 4.6.0, duckdb 1.3.2, pyarrow 23.0.1; frozen scripts SHA-256 7de74a7f...bbad60.

## D12. Registered items missing from the report (found 2026-12-21, after the run)

**What.** On 2026-12-21 the manuscript was compared, item by item, with the registration form and the registered protocol. Some registered items had not been reported, and no earlier entry of this log mentioned them. Supplementary Table S21 sets every commitment against what was done.

**Now reported.** (1) Stays with a vasopressor but no qualifying lactate, counted from the cohort files and hourly tables of the frozen run by colab/registered_counts.py; no model was fitted, and the count reproduced the cohort sizes (31,026 and 5,308) and the events after t0 (2,734 and 362). MIMIC-IV: 8,143 stays had a vasopressor after t0; 5,409 of them (17.4% of the cohort) had no qualifying lactate, 1,194 with no lactate within 6 h of a vasopressor hour and 4,215 with no value above 2 mmol/L in that window. eICU-CRD: 1,200, 838 (15.8%), 401 and 437. (2) Events within 6 h among the stays excluded from the Study 1 analysis set: 0 of 275 in the MIMIC-IV test set and 3 of 215 in eICU-CRD. (3) The end of follow-up: ICU discharge or 168 h after ICU admission. (4) The PROBAST+AI self-assessment, by domain (Table S22). The script also counted the eICU-CRD hospitals with no recorded vasopressor in any candidate stay (40 of 111, with 1,264 of the 5,308 stays) and the eICU-CRD stays without a recorded hospital discharge status (41).

**Not carried out.** (1) The conditional replication in a third, non-US database (protocol Section 11): it was not pursued, all analyses used MIMIC-IV and eICU-CRD only, and no result of the feasibility gates is reported. (2) AUPRC for Study 2 at the sampled ratio (Section 7), a secondary measure that the frozen code does not compute. (3) The Study 1 continuity check of AUROC on the v1.3.3 cohort (Section 6): the frozen scripts verified that the v1.3.3 cohorts and predictors were reproduced, but the repository holds no script or log of the AUROC step.

**Correction to D3, item 7.** The protocol does give a number of resamples for Study 1: 1,000 in the table of Section 6, against 2,000 for both primary tests in Section 8. The frozen code used 2,000 for every contrast.

**What it does not change.** No estimate, interval, p-value or Section 9 conclusion.

## D13. Final checks, planned before they were run (post hoc; plan written 2026-12-22)

**Why.** A critical reading of the manuscript, made with all registered and earlier post-hoc results known, left objections that the data can answer. This plan, the script (colab/final_checks.py) and its synthetic test (colab/test_final_checks.py) are committed before the script is run on real data. These analyses are post hoc. They cannot change a registered conclusion (Section 9 of the protocol), and they are reported whatever they show.

**Common rules.** The frozen scripts are imported unchanged and their SHA-256 is checked. H = 6 h; random forest with the registered settings and seed 42 (seeds 42 to 44 for Theta); 2,000 paired cluster-bootstrap resamples, by patient in MIMIC-IV and by hospital in eICU-CRD; no estimate with fewer than 100 events (D7); no adjustment for multiplicity. Each part first reproduces the registered estimates within 0.002, and stops if it cannot.

**(a) E1 without haemodynamic inputs.** E1 is repeated after also removing the 16 heart-rate and blood-pressure summaries from both designs (-PL -HD), and with the registered set X-OD-ext-HD. Sets: MIMIC-IV temporal test (main), all years cross-fitted, eICU-CRD. The change in E1 is reported with its interval. Question: is the residual window effect only the response of the circulation to a vasopressor already started?

**(b) eICU-CRD hospitals that recorded a vasopressor.** E1 is repeated in the hospitals with at least one vasopressor hour in any candidate stay (71 of 111, D12). The models are not refitted. Theta (S5) is repeated with events and controls sampled in these hospitals.

**(c) Laboratory values at their release time.** In MIMIC-IV, laboratory values, and the SOFA components computed from them, are placed at the time the result was released (storetime) instead of the time the specimen was taken. A value without a release time keeps its specimen time. Cohort, index hour and outcome stay as registered. E1 is repeated in the temporal test set and cross-fitted, with and without haemodynamic inputs, and Theta is repeated. First, the same code with specimen times must reproduce the frozen inputs (at least 99.9% equal values; 99% for last values, where two results can share a time). eICU-CRD is not included.

**(d) Calibration and net benefit.** For design B (all inputs, and -PL) in the temporal test set and eICU-CRD: observed-to-expected ratio, intercept, slope, Brier and scaled Brier score, observed risk by risk group (at least 10 events per group), and net benefit at thresholds of 2, 5, 10 and 20% against treating all or none. The forests use balanced class weights, so raw outputs are expected to be too high; they are reported raw and after logistic recalibration fitted on cross-fitted development predictions only.

**(e) Vasopressor without a qualifying lactate.** Non-events with a vasopressor hour in (t0, t0 + 6 h] are left out of training and evaluation, and E1 is repeated. Question: do these stays, which the definition counts as non-events, drive E1?

**(f) Sex and age.** E1 and the contrast with all inputs are reported in women, men, and patients under 65 and 65 or over, with the same models, where there are at least 100 events.

**How the results will be read (fixed now).** For (a), (b), (c) and (e): if the 95% interval of E1 lies above 0, the text says that the window effect persists under that check; if it includes 0, the text says that the effect was not shown under that check, and the abstract and conclusion are narrowed accordingly. In MIMIC-IV the temporal test set decides, and the cross-fitted estimate is supporting. For (a), if the interval of -PL -HD includes 0 in the temporal test set, the residual effect is described as carried mainly by haemodynamic inputs, which may reflect treatment. For Theta, an interval that includes 0 is stated as such. Parts (d) and (f) are descriptive.

**First run (2026-12-22, started at 22:03 UTC).** Parts labs, study1 and release finished and passed every reproduction check. Part theta reproduced the registered Theta in MIMIC-IV (0.0121) and Theta with all inputs in eICU-CRD (0.0711), and then stopped by its own rule: the repeated eICU-CRD Theta with X-OD-ext was 0.0030, and the registered value is 0.0051 (difference 0.0021, tolerance 0.002). No result for the recording hospitals had been computed, and Theta with release times had been computed but neither printed nor saved.

**Amendment (written 2026-12-23, before part theta was run again).** The tolerance of 0.002 was set from MIMIC-IV, where re-runs agree to about 0.0001 (D9). The eICU-CRD Theta rests on 147 events. The frozen code takes the "last" value of a predictor, and when two values share the same time the choice between them is not fixed; about 0.01 to 0.03% of values of single predictors differ between builds (reproduction checks of the first run). In a simulation with the same numbers of rows and events, resolving 0.03% of values differently moved Theta over a range of 0.018 in five repeats. Part theta therefore no longer stops at 0.002 for this one estimate. It rebuilds the inputs and refits the models five times and reports every repeat next to the registered value. The estimate for the recording hospitals comes from the first repeat, with its bootstrap interval, and its range over the repeats is given. The registered eICU-CRD Theta stays the reported value of S5. All other checks and reading rules are unchanged.

**Second run (2026-12-23, started at 00:29 UTC).** Part theta finished. Theta in MIMIC-IV was reproduced (0.0122; registered 0.0121). In eICU-CRD, Theta with X-OD-ext was 0.0051 to 0.0055 over the five repeats (registered 0.0051). The five repeats therefore agree with the registered value and do not reach the 0.0030 of the first run. The cause of that one value was not established; tied measurement times remain the likely one. Both values are far inside the bootstrap interval (-0.020 to 0.034), and S5 is unchanged.

**Result.** Estimates are design C minus design B at H = 6 h with 95% intervals; full tables in Supplementary Tables S23 to S28.
(a) Without haemodynamic inputs (-PL -HD), E1 was 0.0051 (-0.0163 to 0.0269) in the temporal test set, 0.0250 (0.0093 to 0.0405) less than with them. The interval includes 0. By the rule above, the effect was not shown under this check, and the residual effect in that set is described as carried mainly by haemodynamic inputs, which may reflect treatment; the abstract, discussion and conclusion were narrowed. The same contrast was 0.0323 (0.0238 to 0.0412) cross-fitted over all years and 0.1079 (0.0765 to 0.1450) in eICU-CRD.
(b) In the 71 recording hospitals, E1 was 0.0704 (0.0405 to 0.1014): it persists. Theta was 0.0071 (-0.0224 to 0.0354), range over five repeats 0.0061 to 0.0071: it includes 0.
(c) With release times, E1 was 0.0345 (0.0137 to 0.0572) in the temporal test set and 0.0454 (0.0356 to 0.0544) cross-fitted: it persists. Without haemodynamic inputs it was 0.0038 (-0.0161 to 0.0259) and 0.0350 (0.0262 to 0.0434). Theta was 0.0114 (0.0014 to 0.0221). The median delay from specimen to result was 43 min (95th percentile 116 min).
(d) Design B, all inputs, after recalibration: observed-to-expected ratio 0.72 (0.65 to 0.81) in MIMIC-IV and 0.56 (0.42 to 0.70) in eICU-CRD; slope 0.84 and 1.57.
(e) Without the unlabelled vasopressor stays, E1 was 0.0381 (0.0168 to 0.0598) in the temporal test set, 0.0493 (0.0405 to 0.0579) cross-fitted and 0.0747 (0.0444 to 0.1068) in eICU-CRD: it persists.
(f) E1 in the temporal test set: women 0.0308 (-0.0054 to 0.0681), men 0.0300 (0.0021 to 0.0583), under 65 years 0.0193 (-0.0139 to 0.0534), 65 or over 0.0362 (0.0100 to 0.0635). In eICU-CRD, women (85 events) and patients under 65 (86 events) were not estimated (D7).

**What it changes.** No registered estimate, test or Section 9 conclusion. The interpretation of E1 is narrowed as stated in (a).

## D14. Limits for pairing antibiotics and cultures in MIMIC-IV (clarification; found 2026-12-23, after the run)

**What.** The code pairs a culture taken within 72 h after an antibiotic, or an antibiotic given within 24 h after a culture (scripts/rt_cohort.py, mimic_pairs). The published rule (Seymour et al., JAMA 2016;315:762-774) is the reverse: a culture within 24 h after an antibiotic, or an antibiotic within 72 h after a culture. The limits were carried over from release v1.3.3. The manuscript described the code correctly but cited the published rule without saying that the limits differ. This was found while the text was checked against the code.

**What it may affect.** Cohort membership and t0 in MIMIC-IV. Stays whose only pair is an antibiotic followed by a culture after 24 to 72 h are included, and would not be under the published rule. Stays whose only pair is a culture followed by an antibiotic after 24 to 72 h are missing. The eICU-CRD rule does not use these limits. The outcome, the predictors and the designs are not affected, and both designs use the same stays.

**What was done.** The difference is now stated in the Methods, the Discussion and the Limitations. Its effect on the estimates had not been measured when this entry was written; it was measured later (D15).

**What it does not change.** No registered estimate, interval, p-value or Section 9 conclusion.

## D15. Sensitivity analysis with the published antibiotic-culture limits (post hoc; plan written 2026-12-23, before the run)

**Status.** Post hoc. The registered results, and the difference described in D14, were known when this plan was written. How the estimates behave under the published limits was not known. The registered analysis remains the primary analysis.

**Question.** Do E1 and Theta depend on the limits used to pair antibiotics and cultures in MIMIC-IV?

**What changes.** Two numbers in one query (mimic_pairs). Registered code: a culture within 72 h after the antibiotic, or an antibiotic within 24 h after the culture. This analysis: a culture within 24 h after the antibiotic, or an antibiotic within 72 h after the culture. The infection window around ICU admission, the SOFA rule, t0, the outcome, the predictors, the designs, the models, the seeds and the bootstrap are unchanged. eICU-CRD is unchanged, because its rule does not use these limits; the models trained on the new MIMIC-IV cohort are applied to it.

**How.** `colab/published_limits.py` imports the frozen scripts without editing them, after checking their SHA-256. It must first rebuild the registered MIMIC-IV cohort exactly (same stays, same t0, same shock time), and it stops if it cannot. It must also rebuild the hourly SOFA of 200 known stays exactly and reproduce the registered AUROC of B-PL and C-PL in the temporal test set within 0.002. The estimates then come from the frozen Study 1 and Study 2 functions. `colab/test_published_limits.py` tests the script on synthetic data.

**What is reported, whatever it shows.**
(a) The size of the new cohort, the number of shock events, how many stays leave and enter, and how t0 changes in the stays that remain.
(b) E1 (H = 6 h) in the temporal test set, cross-fitted over all years (S10), and in eICU-CRD, with the other contrasts of the design ladder at 6 h.
(c) E1 without haemodynamic inputs in the same three evaluation sets (as in D13 a).
(d) Theta and its two components for the four input sets, in MIMIC-IV and eICU-CRD. The eICU-CRD values are read with the run-to-run range given in D13.

**Reading rules, fixed before the run.** They apply to E1 in the temporal test set and to Theta for X-OD-ext in MIMIC-IV, each on its own.
- 95% interval above 0: the conclusion does not depend on the limits, and the text says so.
- 95% interval includes 0: the effect is not shown under the published limits. The conclusion is limited to the registered cohort definition in the abstract, the discussion and the conclusions.
- 95% interval below 0: the sign depends on the limits, and the conclusion is withdrawn for the published rule.
- Fewer than 100 events: not estimated (D7).

The other estimates are secondary. No p-value of this analysis replaces a registered one, and no further choice of limits will be tried.

**Results (added after the run on 2026-12-23; aggregated output of `colab/published_limits.py`).** The registered cohort was rebuilt exactly (31,026 stays, 2,734 with shock), the hourly SOFA of 200 known stays was identical, and the AUROC of B-PL and C-PL agreed with the registered values to four decimals. Estimates are given with 95% intervals; full tables are in Supplementary Tables S29 to S32.
(a) The cohort with the published limits had 31,413 stays, 2,770 with shock after t0. Of the registered cohort, 29,845 stays remained and 1,181 left (66 with shock); 1,568 stays entered (102 with shock). Among the stays that remained, t0 was unchanged in 29,682, later in 83 and earlier in 80.
(b) E1 was 0.0318 (0.0112 to 0.0527) in the temporal test set (6,247 stays, 283 events), 0.0440 (0.0347 to 0.0535) cross-fitted and 0.0823 (0.0478 to 0.1181) in eICU-CRD.
(c) Without haemodynamic inputs, E1 was 0.0061 (-0.0140 to 0.0278) in the temporal test set, 0.0319 (0.0230 to 0.0410) cross-fitted and 0.1158 (0.0837 to 0.1511) in eICU-CRD.
(d) Theta for X-OD-ext was 0.0177 (0.0079 to 0.0275) in MIMIC-IV and -0.0036 (-0.0304 to 0.0274) in eICU-CRD.

**Reading by the rules above.** Both intervals in MIMIC-IV lie above 0, so neither primary conclusion depends on the limits. Two earlier findings are unchanged as well: E1 without haemodynamic inputs is not shown in the temporal test set, and Theta is not shown in eICU-CRD.

**What it changes.** No registered estimate, test or Section 9 conclusion.

## Note on the registration text (added 2026-12-20)

**Not a deviation.** The "Access Date" field of the OSF registration (osf.io/rbkyv) states that the MIMIC-IV prescriptions and microbiologyevents tables "were downloaded separately on [DATE]". The placeholder was not filled in before submission, so the dates are recorded here. The registration was corrected by a formal OSF update on 2026-12-21, which filled in these dates and removed a drafting note left by mistake under "Prior Publication/Dissemination"; no hypothesis, design, outcome or analysis was changed. The files used in the analyses were saved to the Google Drive used for the runs on 8 October 2026 (microbiologyevents.csv.gz) and 9 October 2026 (prescriptions.csv.gz), according to the Google Drive creation dates. Both dates precede the registration (2026-12-12) and the code freeze. No analysis, file or result is affected.

## Note on the title of D11 (added 2026-12-21)

**Not a deviation.** The title of D11 read "Post-hoc analyses requested in review". The Status paragraph of the same entry has always
stated that the analyses answered questions *anticipated* from referees. The title now agrees with it. The plan, the code, the results and the date of the entry are unchanged.
