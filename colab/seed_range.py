"""seed_range.py -- training-seed range of E1 and Theta (protocol Section 8; DEVIATIONS.md D9).  Run AFTER run_all.py.
Usage in Colab:   !python /content/repo/seed_range.py
Section 8 registers that training variability of the primary estimates is "reported separately as the range across training
seeds 42-44".  The frozen code reports E1 with seed 42 (Study 1 settings) and Theta averaged over seeds 42-44, but not the
per-seed estimates.  This script adds them WITHOUT changing a character of the frozen code (scripts/*.py, SHA-256 checked):
  Study 1: the frozen study1_rt.py, run once per seed; the seed is set by replacing prereg_common.fit_predict's seed list
           for that run only.  The seed-42 run must reproduce the registered E1 within 0.002 (check below; parallel floating-point
           aggregation makes re-runs agree to about 1e-4, not bit for bit), which shows that only the seed changed.  Settings as registered (500 trees, H = 6 h, S10 included); 200 bootstrap resamples, because only
           the point estimates are used here.
  Study 2: the frozen study2_onset.py with --seeds <one seed> (an existing option), primary set and MIMIC-IV only
           (--no_exploratory --skip_eicu), 200 resamples.
Output (aggregated): sepsis_project/seed_range/seed_range.csv and seed_range_log.txt.  Finished runs are skipped on restart."""
import glob, hashlib, json, os, shutil, subprocess, sys
import pandas as pd

REPO = os.environ.get("RT_REPO", "/content/repo")
OUT = os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project")
TEST = "--test_mode" in sys.argv
FROZEN = "7de74a7ffe8363942b60ec8f2b3c15691603af07f9fd3341dbe00dfffabbad60"
h = hashlib.sha256()
for f in sorted(glob.glob(os.path.join(REPO, "scripts", "*.py"))):
    h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
if h.hexdigest() != FROZEN and not TEST:
    sys.exit(f"STOP: scripts/*.py are not the frozen release (SHA-256 {h.hexdigest()}).")
SR = os.path.join(OUT, "seed_range"); os.makedirs(SR, exist_ok=True)
log = open(os.path.join(SR, "seed_range_log.txt"), "a")
def say(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
fast = ["--trees", "40", "--min_events", "0"] if TEST else []

S1 = r"""
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import prereg_common as pc
SEED = int(os.environ["SEED_RANGE_SEED"])
_orig = pc.fit_predict
def fit_predict(Xtr, ytr, Xtests, model="RF", seeds=(42,), indicators=True, trees=500):
    return _orig(Xtr, ytr, Xtests, model=model, seeds=(SEED,), indicators=indicators, trees=trees)
pc.fit_predict = fit_predict
import study1_rt
sys.argv = ["study1_rt.py"] + sys.argv[1:]
study1_rt.main()
"""

def run(name, cmd, env=None):
    folder = os.path.join(OUT, name)
    if os.path.exists(os.path.join(folder, "RUN_DONE.txt")):
        say(f"finished  {name}"); return
    if os.path.exists(folder): shutil.rmtree(folder)
    say(f"\n=== {name}")
    p = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if any(k in line for k in ("PRIMARY", "S10", "events", "STOP", "Error", "error")): say(line.rstrip())
    if p.wait() != 0: sys.exit(f"STOP: {name} failed; send the lines above to Claude.")
    open(os.path.join(folder, "RUN_DONE.txt"), "w").write("ok\n")

for s in (42, 43, 44):
    run(f"study1_seed{s}", [sys.executable, "-u", "-W", "ignore", "-c", S1, "--out", OUT, "--horizons", "6", "--nboot", "200",
                            "--tag", f"seed{s}"] + fast, {"SEED_RANGE_SEED": str(s)})
for s in (42, 43, 44):
    run(f"study2_seed{s}", [sys.executable, "-u", "-W", "ignore", "scripts/study2_onset.py", "--out", OUT, "--seeds", str(s),
                            "--no_exploratory", "--skip_eicu", "--nboot", "200", "--tag", f"seed{s}"] + fast)

rows = []
for s in (42, 43, 44):
    c = pd.read_csv(os.path.join(OUT, f"study1_seed{s}", "study1_contrasts.csv"))
    mi = c[(c.H == 6) & (c.dataset == "MIMIC-IV temporal test") & (c.contrast == "C-PL minus B-PL")].estimate.iloc[0]
    s10 = c[c.role == "S10"].estimate.iloc[0]
    th = json.load(open(os.path.join(OUT, f"study2_seed{s}", "study2_primary.json")))["estimate"]
    rows.append(dict(seed=s, E1=mi, S10=s10, Theta=th))
r = pd.DataFrame(rows)
reg = json.load(open(os.path.join(OUT, "study1", "study1_primary.json")))["estimate"]
d = abs(r.loc[r.seed == 42, "E1"].iloc[0] - reg)
say(f"\ncheck: seed-42 E1 {r.loc[r.seed == 42, 'E1'].iloc[0]:.6f} vs registered E1 {reg:.6f} (difference {d:.2e}; must be < 0.002)")
# Feature aggregation runs in parallel in DuckDB, so floating-point sums can differ in the last digits between runs and move a
# few tree splits: a re-run reproduces an AUROC to about 1e-4, not bit for bit (observed: Theta 0.0135 vs 0.0138 for SA10).
# The tolerance 0.002 is one tenth of the SESOI: a larger difference would mean something other than the seed changed.
if d > 0.002 and not TEST:
    sys.exit("STOP: the seed-42 run does not reproduce the registered E1 within 0.002.")
summ = pd.DataFrame([dict(seed="range (min to max)", E1=f"{r.E1.min():.4f} to {r.E1.max():.4f}",
                          S10=f"{r.S10.min():.4f} to {r.S10.max():.4f}", Theta=f"{r.Theta.min():.4f} to {r.Theta.max():.4f}")])
out = pd.concat([r.round(4).astype(str), summ], ignore_index=True)
out.to_csv(os.path.join(SR, "seed_range.csv"), index=False)
say("\nSEED RANGE (aggregated; copy this table to Claude)\n" + out.to_string(index=False))
