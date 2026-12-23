"""Synthetic test of colab/final_checks.py (no patient data).  Run:  RT_REPO=<repo> python colab/test_final_checks.py"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd
REPO = os.environ.setdefault("RT_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("scripts", "tests", "colab"): sys.path.insert(0, os.path.join(REPO, p))
sys.path.insert(0, HERE)
import prereg_common as pc, rt_cohort, final_checks as fc, test_prereg_main as tm
FAIL = []
def check(n, ok, d=""):
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f" -> {d}"), flush=True); FAIL.extend([] if ok else [n])

# ---- units
rng = np.random.default_rng(1); x = rng.normal(-2, 1.2, 60000); y = (rng.random(60000) < fc.expit(0.4 + 0.7 * x)).astype(float); s = fc.cal_stats(y, fc.expit(x), np.ones(len(y)))
check("calibration slope recovers 0.7", abs(s["slope"] - 0.7) < 0.03, s)
from sklearn.linear_model import LogisticRegression
b = fc.wlogit(np.c_[np.ones(len(x)), x], y, np.ones(len(x))); l = LogisticRegression(C=1e9).fit(x[:, None], y)
check("weighted logistic fit agrees with scikit-learn", abs(b[1] - l.coef_[0, 0]) < 1e-3 and abs(b[0] - l.intercept_[0]) < 1e-3)
w = rng.integers(0, 3, len(x)).astype(float); b2 = fc.wlogit(np.c_[np.ones(len(x)), x], y, w); r = np.repeat(np.arange(len(x)), w.astype(int)); b3 = fc.wlogit(np.c_[np.ones(len(r)), x[r]], y[r], np.ones(len(r)))
check("weights equal repeated rows", np.allclose(b2, b3, atol=1e-6))
g = fc.groups(y[:3000], fc.expit(x[:3000])); check("risk groups hold every stay once and at least 10 events", sum(k["stays"] for k in g) == 3000 and min(k["events"] for k in g) >= 10)

# ---- whole script
root = tempfile.mkdtemp()
try:
    out = tm.project(root, n=700, ne=350); rt = f"{out}/rt_cohort"; st = pd.read_parquet(f"{rt}/static_rt_eicu.parquet"); ce = pd.read_parquet(f"{rt}/cohort_rt_eicu.parquet")
    es = pd.read_parquet(f"{out}/sofa_hourly_eicu.parquet"); st["hospitalid"] = np.where(ce.shock == 1, st.hospitalid % 12 + 1, st.hospitalid); st.to_parquet(f"{rt}/static_rt_eicu.parquet", index=False)
    ce["hospitalid"] = st.hospitalid.values; ce.to_parquet(f"{rt}/cohort_rt_eicu.parquet", index=False)
    cm = pd.read_parquet(f"{rt}/cohort_rt_mimic.parquet"); L = pd.read_parquet(f"{out}/lab_sub.parquet"); rng = np.random.default_rng(2)
    L = pd.concat([L] + [L.assign(itemid=i, valuenum=rng.normal(m, sd, len(L))) for i, m, sd in ((50912, 1.4, .6), (50885, 1.0, .5), (50821, 90, 20), (50813, 1.2, .3))])
    L.to_parquet(f"{out}/lab_sub.parquet", index=False)
    con = pc.newcon(); con.execute(f"CREATE TABLE chart_sub AS SELECT * FROM read_parquet('{out}/chart_sub.parquet'); CREATE TABLE lab_sub AS SELECT * FROM read_parquet('{out}/lab_sub.parquet')")
    con.execute("CREATE TABLE vaso_sub (stay_id BIGINT, starttime TIMESTAMP, endtime TIMESTAMP, itemid BIGINT, rate DOUBLE)"); con.register("c", cm[["stay_id", "subject_id", "intime", "outtime"]]); con.execute("CREATE TABLE cohort AS SELECT * FROM c")
    rt_cohort.sofa_from_subsets(con); S = con.execute("SELECT * FROM sofa_new").df(); o = pd.read_parquet(f"{out}/sofa_hourly.parquet")[["stay_id", "hr", "any_pressor", "lactate"]]
    S = S.drop(columns=["any_pressor", "lactate"]).merge(o, on=["stay_id", "hr"], how="left"); S["any_pressor"] = S.any_pressor.fillna(0).astype(int)
    amb = cm[(cm.shock == 0)].stay_id.values[:40]; t0 = cm.set_index("stay_id").index_time; q = S.stay_id.isin(amb) & (S.hr == S.stay_id.map(t0) + pd.Timedelta(hours=3)); S.loc[q, "any_pressor"] = 1
    S["s_cv"] = np.where(S.any_pressor == 1, 4, 0); S.to_parquet(f"{out}/sofa_hourly.parquet", index=False)
    lab = L.assign(labevent_id=np.arange(len(L)), storetime=L.charttime + pd.to_timedelta(rng.integers(20, 180, len(L)), unit="m")); lab.loc[lab.labevent_id % 50 == 0, "storetime"] = pd.NaT
    lab.to_csv(f"{root}/labevents.csv.gz", index=False)
    fast = ["--nboot", "200", "--trees", "60", "--min_events", "0"]
    for sc in (["study1_rt.py", "--horizons", "6"], ["study2_onset.py", "--no_exploratory"]):
        c, so, se = tm.run([os.path.join(REPO, "scripts", sc[0]), "--out", out] + sc[1:] + fast); check(sc[0] + " ran", c == 0, se[-1500:])
    before = {f: os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs}
    cmd = [os.path.join(HERE, "final_checks.py"), "--out", out, "--labevents", f"{root}/labevents.csv.gz", "--test_mode"] + fast[:4] + ["--min_events", "20"]
    c, so, se = tm.run(cmd); print(so[-14000:]); print(se[-3000:]); check("final_checks.py ran to the end", c == 0 and "FINAL CHECKS FINISHED" in so, c)
    mis = [z for z in so.splitlines() if z.startswith("CHECK MISMATCH")]; check("every reproduction check passed, except the real hospital counts", len(mis) == 1 and "hospitals" in mis[0], mis)
    check("40 planted unlabelled vasopressor stays minus early leavers are found", "non-events left out" in so)
    R = pd.read_csv(f"{out}/final_checks/study1/contrasts.csv"); p1 = pd.read_csv(f"{out}/study1/study1_contrasts.csv")
    a = R[(R.dataset == fc.TEST) & (R.analysis == "-PL (E1)") & R.block.str.startswith("a.")].estimate.iloc[0]; check("E1 equals the frozen script", abs(a - p1[(p1.dataset == fc.TEST) & (p1.contrast == "C-PL minus B-PL")].estimate.iloc[0]) < 1e-6)
    check("the change in E1 is reported for both reduced sets in all three evaluation sets", R.analysis.str.startswith("E1 minus").sum() == 6, R.analysis.tolist())
    h = R[(R.dataset == fc.TEST) & (R.analysis == "-PL -HD") & R.block.str.startswith("a.")].estimate.iloc[0]; check("the planted heart-rate signal disappears without haemodynamic inputs", a > 0.05 and abs(h) < 0.09 and h < a / 2, (a, h))
    V = pd.read_csv(f"{out}/final_checks/theta/theta_eicu_repeats.csv"); T = pd.read_csv(f"{out}/study2/study2_theta.csv"); T = T[(T.database == "eICU-CRD") & (T.quantity == "Theta") & (T.input_set == "X-OD-ext")].estimate.iloc[0]
    v = V[(V.hospitals.str.startswith("all")) & (V.input_set == "X-OD-ext")].theta; check("eICU-CRD Theta equals the frozen script when no values are tied, in every repeat", len(v) == 5 and np.allclose(v, T, atol=1e-6), (v.tolist(), T))
    Q = pd.read_csv(f"{out}/final_checks/theta/theta.csv"); check("Theta table: registered, release time, all and recording hospitals", set(Q.analysis) == {"registered, repeated", "release time", "all hospitals, repeated", "recording hospitals"}, Q.analysis.unique())
    check("no earlier file was changed", all(os.path.getmtime(os.path.join(d, f)) == before[f] for d, _, fs in os.walk(out) for f in fs if "final_checks" not in d and f in before))
    c, so2, _ = tm.run(cmd); check("a second start skips finished parts and prints the summary", c == 0 and so2.count("already finished") == 4 and "FINAL SUMMARY" in so2)
finally: shutil.rmtree(root, ignore_errors=True)
print("\nALL TESTS PASSED" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}"); sys.exit(bool(FAIL))
