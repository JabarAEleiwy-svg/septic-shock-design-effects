"""run_dryrun.py -- permuted-label dry run of Studies 1 and 2 on the real cohort (protocol Section 12, permitted before the freeze).
Usage in Colab (one line):   !python /content/run_dryrun.py
Shock labels are permuted within each database (seed 2026), so no result here says anything about the study questions.
What it checks: (1) both scripts run end to end on the real files; (2) Study 1: every AUROC near 0.5 and about 5% of contrasts
with p < 0.05 (a clean null: the analysis sets do not depend on the label); (3) how long each step takes, to plan the real run.
Study 2 is NOT a clean null under permutation: a permuted onset hour still has to fit the stay's own ICU length (onset >= 7 h,
in ICU at onset + 4 h), so labels and data stay linked through the sampling rules.  For Study 2 the dry run checks the code and
the run time only; its p-values are not a calibration check (calibration was checked by simulation, VALIDATION_simulations.md).
Settings are lighter than the registered ones (100 trees, 200 bootstrap resamples, one seed): this is a test of the code, not an analysis.
Writes dryrun_summary.csv (aggregated, safe to share) and prints it."""
import glob, os, subprocess, sys, time
import pandas as pd

REPO = os.environ.get("RT_REPO", "/content/repo")
OUT = os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project")
for f in ["rt_cohort/cohort_rt_mimic.parquet", "rt_cohort/cohort_rt_eicu.parquet", "rt_cohort/static_rt_mimic.parquet",
          "rt_cohort/static_rt_eicu.parquet", "features_mimic.parquet"]:
    if not os.path.exists(os.path.join(OUT, f)):
        sys.exit(f"STOP: {f} not found in {OUT}. Run run_rt.py and rt_features_check.py first.")

def run(name, args):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
    t = time.time()
    p = subprocess.Popen([sys.executable, "-u"] + args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    mins = (time.time() - t) / 60
    print(f"--> {name}: exit code {code} (0 = finished), {mins:.1f} min", flush=True)
    return code, mins

rows = []
c1, t1 = run("STUDY 1, permuted labels", ["scripts/study1_rt.py", "--out", OUT, "--permute_labels", "--trees", "100", "--nboot", "200"])
c2, t2 = run("STUDY 2, permuted labels", ["scripts/study2_onset.py", "--out", OUT, "--permute_labels", "--trees", "100",
                                          "--nboot", "200", "--seeds", "42"])
rows += [dict(item="Study 1 exit code", value=c1), dict(item="Study 1 minutes (100 trees, 200 resamples)", value=round(t1, 1)),
         dict(item="Study 2 exit code", value=c2), dict(item="Study 2 minutes (100 trees, 200 resamples, 1 seed)", value=round(t2, 1))]

f1 = os.path.join(OUT, "study1_dryrun_permuted", "study1_auroc.csv")
if os.path.exists(f1):
    a = pd.read_csv(f1)
    rows += [dict(item="Study 1 number of AUROCs", value=len(a)),
             dict(item="Study 1 lowest AUROC", value=round(a.auroc.min(), 3)),
             dict(item="Study 1 highest AUROC", value=round(a.auroc.max(), 3)),
             dict(item="Study 1 AUROCs whose 95% CI excludes 0.5", value=int(((a.ci95_lo > .5) | (a.ci95_hi < .5)).sum()))]
    c = pd.read_csv(os.path.join(OUT, "study1_dryrun_permuted", "study1_contrasts.csv"))
    rows += [dict(item="Study 1 contrasts with p < 0.05 (expected about 5%)", value=f"{int((c.p_two_sided < .05).sum())} of {len(c)}")]
f2 = os.path.join(OUT, "study2_dryrun_permuted", "study2_curve.csv")
if os.path.exists(f2):
    a = pd.read_csv(f2)
    col = "auroc" if "auroc" in a.columns else [x for x in a.columns if x.lower().startswith("a") and "auroc" in x.lower()][0]
    rows += [dict(item="Study 2 number of curve points", value=len(a)),
             dict(item="Study 2 lowest AUROC", value=round(a[col].min(), 3)),
             dict(item="Study 2 highest AUROC", value=round(a[col].max(), 3))]
    t = pd.read_csv(os.path.join(OUT, "study2_dryrun_permuted", "study2_theta.csv"))
    rows += [dict(item="Study 2 rows with p < 0.05 (not a calibration check, see header)", value=f"{int((t.p_two_sided < .05).sum())} of {int(t.p_two_sided.notna().sum())}")]
    if "theta_interpretable" in t.columns:
        rows += [dict(item="Study 2 Theta rows flagged not interpretable by rule D1 (expected: all)",
                      value=f"{int((~t.theta_interpretable.astype(str).str.lower().eq('true')).sum())} of {int(t.theta_interpretable.notna().sum())}")]

s = pd.DataFrame(rows)
s.to_csv(os.path.join(OUT, "dryrun_summary.csv"), index=False)
print("\n" + "=" * 70 + "\nDRY-RUN SUMMARY (aggregated; copy this table to Claude)\n" + "=" * 70)
print(s.to_string(index=False))
