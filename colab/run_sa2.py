"""run_sa2.py -- sensitivity analysis SA2 (antibiotic time from eMAR administrations; protocol Section 10, DEVIATIONS.md D4).
Counts only; no model is fitted (permitted before the freeze, protocol Section 12).
Needs: Drive mounted; MIMIC-IV unpacked under /content/mimic (setup_data.py); emar.csv.gz of MIMIC-IV v3.1 (hosp module)
downloaded from PhysioNet and placed in My Drive (or set RT_EMAR); prescriptions and microbiologyevents as for run_rt.py.
Usage in Colab (one line):   !python /content/run_sa2.py
Steps: SHA-256 of emar.csv.gz (checked against SHA256SUMS.txt when that file is present) -> rt_cohort.py --variant SA2 ->
rt_features_check.py --variant SA2.  Prints the SA2 flow (aggregated, safe to share)."""
import glob, hashlib, os, subprocess, sys
import pandas as pd
DRIVE = os.environ.get("RT_DRIVE", "/content/drive/MyDrive")
MIMIC_ROOT = os.environ.get("RT_MIMIC_ROOT", "/content/mimic")
EICU = os.environ.get("RT_EICU", "/content/eicu/eicu-collaborative-research-database-2.0/eicu-collaborative-research-database-2.0")
REPO = os.environ.get("RT_REPO", "/content/repo")
PROJECT = os.environ.get("RT_OUT", os.path.join(DRIVE, "sepsis_project"))
EMAR = os.environ.get("RT_EMAR", os.path.join(DRIVE, "emar.csv.gz"))
hits = glob.glob(os.path.join(MIMIC_ROOT, "**", "icustays.csv.gz"), recursive=True)
if len(hits) != 1: sys.exit(f"STOP: expected one icustays.csv.gz under {MIMIC_ROOT}, found {hits}. Run setup_data.py first.")
base = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
presc = os.path.join(DRIVE, "prescriptions.csv.gz"); micro = os.path.join(DRIVE, "microbiologyevents.csv.gz")
for n, p in [("emar", EMAR), ("prescriptions", presc), ("microbiologyevents", micro),
             ("primary RT cohort", os.path.join(PROJECT, "rt_cohort", "cohort_rt_mimic.parquet"))]:
    print(("OK      " if os.path.exists(p) else "MISSING ") + n + "  " + p)
    if not os.path.exists(p): sys.exit(f"STOP: {n} not found.")
h = hashlib.sha256()
with open(EMAR, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
sha = h.hexdigest(); print(f"emar.csv.gz: {os.path.getsize(EMAR):,} bytes, SHA-256 {sha}")
sums = glob.glob(os.path.join(MIMIC_ROOT, "**", "SHA256SUMS.txt"), recursive=True)
ref = [l.split()[0] for s in sums for l in open(s) if l.strip().endswith("emar.csv.gz") and "detail" not in l]
if ref:
    print("checksum in SHA256SUMS.txt:", "MATCH" if sha in ref else "DIFFERENT")
    if sha not in ref: sys.exit("STOP: emar.csv.gz does not match the official checksum (download it again).")
else:
    print("no SHA256SUMS.txt entry found here: compare the SHA-256 above with the one on the PhysioNet page and keep it for the record")
R2 = os.path.join(PROJECT, "rt_cohort_SA2")
if os.path.exists(R2):                      # derived folder: rebuilt from scratch so no file of an earlier SA2 build is reused
    import shutil; shutil.rmtree(R2); print("removed the earlier", R2)
def run(args):
    p = subprocess.Popen([sys.executable, "-u"] + args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="", flush=True)
    return p.wait()
c = run(["scripts/rt_cohort.py", "--out", PROJECT, "--mimic_base", base, "--prescriptions", presc, "--microbiology", micro,
         "--eicu_src", EICU, "--variant", "SA2", "--emar", EMAR])
print("rt_cohort.py --variant SA2: EXIT CODE", c, "(0 = finished)")
if c: sys.exit(c)
c = run(["scripts/rt_features_check.py", "--out", PROJECT, "--mimic_root", MIMIC_ROOT, "--eicu_src", EICU, "--variant", "SA2"])
print("rt_features_check.py --variant SA2: EXIT CODE", c, "(0 = finished)")
R2 = os.path.join(PROJECT, "rt_cohort_SA2")
open(os.path.join(R2, "emar_sha256.txt"), "w").write(f"{sha}  emar.csv.gz  {os.path.getsize(EMAR)} bytes\n")
if os.path.exists(os.path.join(R2, "rt_flow.csv")):
    print("\n" + "=" * 70 + "\nSA2 FLOW (aggregated; copy these tables to Claude)\n" + "=" * 70)
    for f in ("rt_flow.csv", "rt_overlap.csv", "rt_index_shift.csv"):
        print(pd.read_csv(os.path.join(R2, f)).to_string(index=False)); print()
sys.exit(c)
