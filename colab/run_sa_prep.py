"""run_sa_prep.py -- builds the cohort variants of the sensitivity analyses SA1, SA3, SA4 (protocol Section 10) and states SA9.
Counts only; no model is fitted (permitted before the freeze, protocol Section 12).
Needs: Drive mounted, /content/repo, and the eICU-CRD tables unpacked (run setup_data.py first if the session was reset).
Usage in Colab (one line):   !python /content/run_sa_prep.py
Prints sa_flow.csv (aggregated, safe to share)."""
import os, subprocess, sys
import pandas as pd
REPO = os.environ.get("RT_REPO", "/content/repo")
OUT = os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project")
EICU = os.environ.get("RT_EICU", "/content/eicu/eicu-collaborative-research-database-2.0/eicu-collaborative-research-database-2.0")
need = [os.path.join(OUT, "rt_cohort", f) for f in ("cohort_rt_mimic.parquet", "cohort_rt_eicu.parquet", "static_rt_mimic.parquet",
                                                   "static_rt_eicu.parquet")] + \
       [os.path.join(EICU, f) for f in ("patient.csv.gz", "medication.csv.gz", "microLab.csv.gz", "diagnosis.csv.gz")] + \
       [os.path.join(REPO, "scripts", "sensitivity_cohorts.py")]
miss = [p for p in need if not os.path.exists(p)]
for p in need: print(("OK      " if p not in miss else "MISSING ") + p)
if miss: sys.exit("STOP: missing inputs (eICU tables: run setup_data.py; scripts: unpack the new sepsis_bundle.zip into /content/repo)")
p = subprocess.Popen([sys.executable, "-u", "scripts/sensitivity_cohorts.py", "--out", OUT, "--eicu_src", EICU], cwd=REPO,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout: print(line, end="", flush=True)
code = p.wait()
print("\nEXIT CODE:", code, "(0 = finished)")
f = os.path.join(OUT, "rt_cohort", "sa_flow.csv")
if code == 0 and os.path.exists(f):
    print("\n" + "=" * 70 + "\nSA FLOW (aggregated; copy this table to Claude)\n" + "=" * 70)
    print(pd.read_csv(f).to_string(index=False))
sys.exit(code)
