"""run_posthoc.py -- runs every post-hoc part of colab/posthoc_analyses.py in ONE queue (DEVIATIONS.md D10, D11).

Usage in Colab:   !cd /content/repo && python colab/run_posthoc.py
Order: versions (seconds) -> s7 (~30 min) -> continuous (~1.5-2 h) -> theta_cv (~2 h).  Times are estimates from the registered run.
Restart-safe: a part that finished leaves RUN_DONE.txt in its folder and is skipped; theta_cv also resumes inside the part.
Stops at the first part that fails or whose reproduction check fails, and prints the lines to send to Claude.
At the end it prints POSTHOC SUMMARY (aggregated numbers only; copy it to Claude).  No patient-level data are written."""
import os, subprocess, sys, time
import pandas as pd

REPO = os.environ.get("RT_REPO", "/content/repo")
OUT = os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project")
extra = [x for x in sys.argv[1:]]                     # pass-through (synthetic tests only: --test_mode --trees ...)
PARTS = ["versions", "s7", "continuous", "theta_cv"]

for part in PARTS:
    od = os.path.join(OUT, "posthoc_" + part); done = os.path.join(od, "RUN_DONE.txt")
    if os.path.exists(done):
        print(f"finished  {part}", flush=True); continue
    print(f"\n=== {part}  (started {time.strftime('%H:%M')})", flush=True); t0 = time.time()
    cmd = [sys.executable, "-u", "-W", "ignore", os.path.join(REPO, "colab", "posthoc_analyses.py"), "--part", part, "--out", OUT] + extra
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-25:]
        if any(k in line for k in ("CHECK", "STOP", "rep", "registered:", "landmarks", "fitted", "done", "VERSIONS", "  ", "Error")):
            print(line.rstrip(), flush=True)
    if p.wait() != 0:
        print("\n".join(tail)); sys.exit(f"STOP: part '{part}' failed. Send the lines above to Claude; finished parts are kept.")
    os.makedirs(od, exist_ok=True); open(done, "w").write("ok\n")
    print(f"=== {part} finished in {(time.time() - t0) / 60:.1f} min", flush=True)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
R = lambda part, f: pd.read_csv(os.path.join(OUT, "posthoc_" + part, f))
print("\n" + "=" * 100 + "\nPOSTHOC SUMMARY (aggregated; copy everything below to Claude)\n" + "=" * 100)
print(open(os.path.join(OUT, "posthoc_versions", "versions.json")).read())
for part, files in (("s7", ("s7_checks.csv", "s7_performance.csv", "s7_differences.csv")),
                    ("continuous", ("continuous_auroc.csv", "continuous_contrasts.csv", "continuous_by_landmark.csv")),
                    ("theta_cv", ("theta_cv_reps.csv", "theta_cv_summary.csv"))):
    for f in files:
        print(f"\n--- {part}/{f}\n" + R(part, f).round(4).to_string(index=False))
print("\nPOSTHOC QUEUE FINISHED.")
