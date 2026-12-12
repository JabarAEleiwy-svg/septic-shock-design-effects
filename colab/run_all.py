"""run_all.py -- the single real run of the pre-registered analyses (OSF https://osf.io/rbkyv), AFTER the code freeze only.
Usage in Colab (one line, repeat it after any disconnection; finished runs are skipped):
    !python /content/repo/run_all.py --confirm_frozen v2.0.0-prereg
Order: Study 1 and Study 2 primary -> Holm and Section 9 wording (prereg_primary.py) -> concordance with mimic-code (if its
tables are present) -> registered sensitivity analyses (protocol Section 10, DEVIATIONS.md D4, D7, D8).
SA3 is not run: it is not estimable (DEVIATIONS.md D7); SA8 is reported inside every Study 2 run; SA9 is not applicable.
Each run writes into its own folder in sepsis_project and is marked finished by RUN_DONE.txt only when its exit code is 0;
an unfinished folder is deleted and the run is repeated.  run_manifest.csv records, for every run, the command, the start and
end times, the exit code and the SHA-256 of the code in /content/repo/scripts, so the report can show that one frozen version
produced every result."""
import argparse, datetime, glob, hashlib, os, shutil, subprocess, sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--confirm_frozen", required=True, help="the release tag of the frozen code, e.g. v2.0.0-prereg")
ap.add_argument("--out", default=os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project"))
ap.add_argument("--repo", default=os.environ.get("RT_REPO", "/content/repo"))
ap.add_argument("--mimic_root", default="/content/mimic")
ap.add_argument("--only", default="", help="comma-separated run names to run (default: all)")
ap.add_argument("--list", action="store_true", help="show the queue and what is finished, run nothing")
ap.add_argument("--test_mode", action="store_true", help="SYNTHETIC TESTS ONLY: light settings")
a = ap.parse_args()
if not a.test_mode and not a.confirm_frozen.startswith("v2.0.0-prereg"):
    sys.exit("STOP: real-label analyses run only on the frozen release v2.0.0-prereg (protocol Section 12).")

S = lambda f: os.path.join("scripts", f)
fast = ["--trees", "40", "--nboot", "100", "--min_events", "0"] if a.test_mode else []
s2fast = ["--seeds", "42"] if a.test_mode else []
Q = [  # name, output folder (relative to out), command
    ("study1_primary", "study1", [S("study1_rt.py")] + fast),
    ("study2_primary", "study2", [S("study2_onset.py")] + fast + s2fast),
    ("prereg_primary", None, [S("prereg_primary.py")]),
    ("concordance", "concordance", [S("concordance_mimic_code.py"), "--mimic_root", a.mimic_root, "--sofa_auroc"]),
]
for c in ["SA1", "SA2", "SA2ref", "SA4"]:
    Q.append((f"study1_{c}", f"study1_{c}", [S("study1_rt.py"), "--cohort", c] + fast))
Q += [("study1_SA6", "study1_SA6", [S("study1_rt.py"), "--model", "LightGBM", "--tag", "SA6"] + fast),
      ("study1_SA10", "study1_SA10", [S("study1_rt.py"), "--no_indicators", "--tag", "SA10"] + fast)]
for c in ["SA2", "SA2ref", "SA4"]:
    Q.append((f"study2_{c}", f"study2_{c}", [S("study2_onset.py"), "--cohort", c, "--no_exploratory"] + fast + s2fast))
Q += [("study2_SA5", "study2_SA5", [S("study2_onset.py"), "--win", "6", "--no_exploratory", "--tag", "SA5"] + fast + s2fast),
      ("study2_SA6", "study2_SA6", [S("study2_onset.py"), "--model", "LightGBM", "--no_exploratory", "--tag", "SA6"] + fast + s2fast),
      ("study2_SA7", "study2_SA7", [S("study2_onset.py"), "--scheme", "temporal", "--no_exploratory", "--tag", "SA7"] + fast + s2fast),
      ("study2_SA10", "study2_SA10", [S("study2_onset.py"), "--no_indicators", "--no_exploratory", "--tag", "SA10"] + fast + s2fast)]
if a.only:
    keep = set(a.only.split(",")); Q = [q for q in Q if q[0] in keep]

h = hashlib.sha256()
for f in sorted(glob.glob(os.path.join(a.repo, "scripts", "*.py"))):
    h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
code_sha = h.hexdigest()
man_path = os.path.join(a.out, "run_manifest.csv")
man = pd.read_csv(man_path) if os.path.exists(man_path) else pd.DataFrame()
if len(man) and "code_sha256" in man and (man.code_sha256 != code_sha).any() and not a.test_mode:
    sys.exit("STOP: earlier runs used different code (SHA-256 in run_manifest.csv). Every result must come from one frozen version.")
print(f"code SHA-256 {code_sha}  release {a.confirm_frozen}")

def done(name, folder):
    if folder is None:
        return os.path.exists(os.path.join(a.out, "prereg_primary_results.csv")) and name in set(man.get("name", []))
    return os.path.exists(os.path.join(a.out, folder, "RUN_DONE.txt"))

for name, folder, _ in Q:
    print(f"  {'finished' if done(name, folder) else 'to run  '}  {name}")
if a.list:
    sys.exit(0)

def needs(name):
    if name == "concordance" and not os.path.exists(os.path.join(a.out, "mimic_code", "sofa.parquet")):
        return "mimic-code tables not downloaded (get_mimic_code_tables.py)"
    if name.endswith(("_SA2", "_SA2ref")) and not os.path.exists(os.path.join(a.out, "rt_cohort_SA2", "static_rt_mimic.parquet")):
        return "SA2 cohort not built (run_sa2.py)"
    if name.endswith("_SA1") or name.endswith("_SA4"):
        if not os.path.exists(os.path.join(a.out, "rt_cohort", f"cohort_rt_mimic_{name[-3:]}.parquet")):
            return "sensitivity cohorts not built (run_sa_prep.py)"
    if "SA6" in name:
        try:
            import lightgbm  # noqa
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"])
    return None

for name, folder, cmd in Q:
    if done(name, folder):
        continue
    why = needs(name)
    if why:
        print(f"SKIPPED {name}: {why}"); continue
    if folder and os.path.exists(os.path.join(a.out, folder)):
        shutil.rmtree(os.path.join(a.out, folder))          # unfinished output of an interrupted run
    full = [sys.executable, "-u", "-W", "ignore"] + cmd + ["--out", a.out]
    print(f"\n{'=' * 70}\n{name}: {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t0 = datetime.datetime.now()
    p = subprocess.Popen(full, cwd=a.repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait(); t1 = datetime.datetime.now()
    row = dict(name=name, command=" ".join(cmd), start=t0.isoformat(timespec="seconds"), end=t1.isoformat(timespec="seconds"),
               minutes=round((t1 - t0).total_seconds() / 60, 1), exit_code=code, code_sha256=code_sha, release=a.confirm_frozen)
    man = pd.concat([man, pd.DataFrame([row])], ignore_index=True); man.to_csv(man_path, index=False)
    if code == 0 and folder:
        open(os.path.join(a.out, folder, "RUN_DONE.txt"), "w").write(f"{row}\n")
    print(f"--> {name}: exit code {code}, {row['minutes']} min", flush=True)
    if code != 0:
        sys.exit(f"STOP: {name} failed (exit code {code}). Send the last lines above to Claude; nothing after it was run.")

print("\nQUEUE FINISHED.  Aggregated files to share: run_manifest.csv, prereg_primary_results.csv, the *_log.txt and *.csv files of each folder.")
