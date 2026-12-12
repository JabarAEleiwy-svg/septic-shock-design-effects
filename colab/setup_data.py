"""setup_data.py -- unpacks MIMIC-IV and eICU-CRD in a fresh Colab session (cells A-D of the notebook in one step).
Usage in Colab (one line):   !python /content/setup_data.py
Needs Google Drive to be mounted first (drive.mount).  Skips any step that is already done.  Prints a final check."""
import glob, os, shutil, subprocess, sys

DRIVE = os.environ.get("RT_DRIVE", "/content/drive/MyDrive")
CONTENT = os.environ.get("RT_CONTENT", "/content")
MIMIC_ZIP = os.path.join(DRIVE, "MIMIC IV.zip")
EICU_RAR = os.path.join(DRIVE, "eicu-collaborative-research-database-2.0.rar")
MIMIC_ROOT = os.path.join(CONTENT, "mimic")
EICU_ROOT = os.path.join(CONTENT, "eicu")
E1 = os.path.join(EICU_ROOT, "eicu-collaborative-research-database-2.0")
SRC = os.path.join(E1, "eicu-collaborative-research-database-2.0")
INNER_ZIP = os.path.join(E1, "eicu-collaborative-research-database-2.0.zip")
EXTRA = os.path.join(CONTENT, "eicu_extra", "eicu-collaborative-research-database-2.0")


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit(f"STOP: command failed: {' '.join(cmd)}")
    return r


if not os.path.isdir(DRIVE):
    sys.exit("STOP: Google Drive is not mounted. Run in a cell:  from google.colab import drive; drive.mount('/content/drive')")
for p in (MIMIC_ZIP, EICU_RAR):
    if not os.path.exists(p):
        sys.exit(f"STOP: not found on Drive: {p}  (is the right Google account mounted?)")
free_gb = shutil.disk_usage(CONTENT).free / 1e9
print(f"Free disk: {free_gb:.0f} GB")

# A. MIMIC-IV
if glob.glob(os.path.join(MIMIC_ROOT, "**", "icustays.csv.gz"), recursive=True):
    print("A. MIMIC-IV already unpacked")
else:
    print("A. unpacking MIMIC-IV (5-10 min) ...", flush=True)
    tmp = os.path.join(CONTENT, "mimic_iv.zip")
    shutil.copy(MIMIC_ZIP, tmp)
    sh(["unzip", "-q", "-o", tmp, "-d", MIMIC_ROOT])
    os.remove(tmp)

# B. eICU-CRD main archive
if os.path.exists(os.path.join(SRC, "medication.csv.gz")):
    print("B. eICU-CRD already unpacked")
else:
    print("B. unpacking eICU-CRD (5-10 min) ...", flush=True)
    if shutil.which("unrar") is None:
        sh(["apt-get", "-qq", "install", "-y", "unrar"])
    tmp = os.path.join(CONTENT, "eicu.rar")
    shutil.copy(EICU_RAR, tmp)
    os.makedirs(EICU_ROOT, exist_ok=True)
    sh(["unrar", "x", "-idq", "-o+", tmp, EICU_ROOT + "/"])
    os.remove(tmp)

# C-D. patient.csv.gz from the inner zip, verified against SHA256SUMS.txt
if os.path.exists(os.path.join(SRC, "patient.csv.gz")):
    print("C-D. eICU patient.csv.gz already in place")
else:
    print("C. extracting patient.csv.gz ...", flush=True)
    sh(["unzip", "-n", "-q", INNER_ZIP, "*/patient.csv.gz", "-d", os.path.join(CONTENT, "eicu_extra")])
    line = [l for l in open(os.path.join(SRC, "SHA256SUMS.txt")) if l.rstrip().endswith(" patient.csv.gz")]
    if len(line) != 1:
        sys.exit("STOP: patient.csv.gz not listed in SHA256SUMS.txt")
    r = subprocess.run(["sha256sum", "-c"], input=line[0], capture_output=True, text=True, cwd=EXTRA)
    print("D.", r.stdout.strip(), r.stderr.strip())
    if ": OK" not in r.stdout:
        sys.exit("STOP: checksum of patient.csv.gz does not match; nothing was moved")
    shutil.move(os.path.join(EXTRA, "patient.csv.gz"), os.path.join(SRC, "patient.csv.gz"))
    print("D. patient.csv.gz verified and moved")

# final check
hits = glob.glob(os.path.join(MIMIC_ROOT, "**", "icustays.csv.gz"), recursive=True)
base = os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))) if len(hits) == 1 else None
need = [("MIMIC folder found", base is not None)]
if base:
    for f, n in [("Hosp", "patients"), ("Hosp", "admissions"), ("Hosp", "labevents"), ("ICU", "chartevents"), ("ICU", "inputevents")]:
        need.append((f"MIMIC {n}", os.path.exists(os.path.join(base, f, f"{n}.csv", f"{n}.csv.gz"))))
for n in ("patient", "medication", "microLab", "diagnosis"):
    need.append((f"eICU {n}", os.path.exists(os.path.join(SRC, f"{n}.csv.gz"))))
print("\nMIMIC base:", base)
for n, ok in need:
    print(("OK      " if ok else "MISSING ") + n)
print("\nREADY" if all(ok for _, ok in need) else "\nNOT READY: see MISSING above")
