"""run_rt.py -- runs scripts/rt_cohort.py in Colab with the paths of this project.
Usage in Colab (one line):   !python /content/run_rt.py
It (1) finds the MIMIC-IV folder wherever the zip was unpacked, (2) checks every input file,
(3) runs rt_cohort.py and prints its output live, (4) prints rt_log.txt at the end."""
import glob, os, subprocess, sys

DRIVE = os.environ.get("RT_DRIVE", "/content/drive/MyDrive")
MIMIC_ROOT = os.environ.get("RT_MIMIC_ROOT", "/content/mimic")
EICU = os.environ.get("RT_EICU", "/content/eicu/eicu-collaborative-research-database-2.0"
                                 "/eicu-collaborative-research-database-2.0")
REPO = os.environ.get("RT_REPO", "/content/repo")
PROJECT = os.path.join(DRIVE, "sepsis_project")

# 1. MIMIC-IV folder: <base>/ICU/icustays.csv/icustays.csv.gz
hits = glob.glob(os.path.join(MIMIC_ROOT, "**", "icustays.csv.gz"), recursive=True)
if len(hits) != 1:
    sys.exit(f"STOP: expected one icustays.csv.gz under {MIMIC_ROOT}, found {len(hits)}: {hits}. "
             "Unpack 'MIMIC IV.zip' first (cell A).")
base = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
print("MIMIC base:", base)

# 2. inputs
need = [("v1.3.3 cohort", os.path.join(PROJECT, "cohort_final_mimic.parquet")),
        ("v1.3.3 SOFA", os.path.join(PROJECT, "sofa_hourly.parquet")),
        ("eICU SOFA", os.path.join(PROJECT, "sofa_hourly_eicu.parquet")),
        ("eICU features", os.path.join(PROJECT, "features_eicu.parquet")),
        ("prescriptions", os.path.join(DRIVE, "prescriptions.csv.gz")),
        ("microbiologyevents", os.path.join(DRIVE, "microbiologyevents.csv.gz")),
        ("MIMIC admissions", os.path.join(base, "Hosp", "admissions.csv", "admissions.csv.gz")),
        ("MIMIC patients", os.path.join(base, "Hosp", "patients.csv", "patients.csv.gz")),
        ("MIMIC labevents", os.path.join(base, "Hosp", "labevents.csv", "labevents.csv.gz")),
        ("MIMIC chartevents", os.path.join(base, "ICU", "chartevents.csv", "chartevents.csv.gz")),
        ("MIMIC inputevents", os.path.join(base, "ICU", "inputevents.csv", "inputevents.csv.gz")),
        ("eICU patient", os.path.join(EICU, "patient.csv.gz")),
        ("eICU medication", os.path.join(EICU, "medication.csv.gz")),
        ("eICU microLab", os.path.join(EICU, "microLab.csv.gz")),
        ("eICU diagnosis", os.path.join(EICU, "diagnosis.csv.gz")),
        ("script", os.path.join(REPO, "scripts", "rt_cohort.py"))]
missing = [n for n, p in need if not os.path.exists(p)]
for n, p in need:
    print(("OK      " if os.path.exists(p) else "MISSING ") + n)
if missing:
    sys.exit("STOP: missing inputs: " + ", ".join(missing))

# 3. run, printing output as it comes
args = [sys.executable, "-u", os.path.join(REPO, "scripts", "rt_cohort.py"),
        "--out", PROJECT, "--mimic_base", base,
        "--prescriptions", os.path.join(DRIVE, "prescriptions.csv.gz"),
        "--microbiology", os.path.join(DRIVE, "microbiologyevents.csv.gz"),
        "--eicu_src", EICU]
print("\nRunning rt_cohort.py (20-40 min; progress lines appear below)\n", flush=True)
proc = subprocess.Popen(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
code = proc.wait()

# 4. summary
log = os.path.join(PROJECT, "rt_cohort", "rt_log.txt")
print("\n" + "=" * 70)
print("EXIT CODE:", code, "(0 = finished)")
if os.path.exists(log):
    print("rt_log.txt is saved at", log)
sys.exit(code)
