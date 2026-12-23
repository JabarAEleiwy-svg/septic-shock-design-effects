"""Synthetic test of colab/published_limits.py (no patient data).  Run:  python colab/test_published_limits.py"""
import os, shutil, subprocess, sys, tempfile, zipfile
import numpy as np, pandas as pd, duckdb
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.environ.setdefault("RT_REPO", os.path.join(HERE, ".."))
for p in ("scripts", "tests", "colab"): sys.path.insert(0, os.path.join(REPO, p))
import rt_cohort as rc, published_limits as pl, final_checks as fc, test_rt_cohort_e2e as e2e, test_prereg_main as tm
FAIL = []; T = pd.Timestamp; h = lambda x: pd.Timedelta(hours=x)
def check(n, ok, d=""):
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f" -> {d}"), flush=True); FAIL.extend([] if ok else [n])

# ---- 1. the pair rule, worked out by hand
con = duckdb.connect(); Z = T("2150-01-01 00:30")
cases = {1: (0, 24, 1, 1), 2: (0, 25, 1, 0), 3: (0, 72, 1, 0), 4: (0, 73, 0, 0), 5: (24, 0, 1, 1), 6: (25, 0, 0, 1), 7: (72, 0, 0, 1), 8: (73, 0, 0, 0), 9: (5, 5, 1, 1)}   # antibiotic h, culture h, registered, published
con.register("a_df", pd.DataFrame([dict(hadm_id=k, abx_time=Z + h(v[0]), abx_known=Z + h(v[0])) for k, v in cases.items()])); con.register("c_df", pd.DataFrame([dict(hadm_id=k, cx_time=Z + h(v[1]), cx_known=Z + h(v[1]), date_only=False) for k, v in cases.items()]))
con.execute("CREATE TABLE abx AS SELECT * FROM a_df; CREATE TABLE cx AS SELECT * FROM c_df")
rc.mimic_pairs(con); r = con.execute("SELECT hadm_id, def_time, known_time FROM pairs").df(); pl.published_pairs(con); q = con.execute("SELECT hadm_id, def_time, known_time FROM pairs").df()
check("registered limits 72/24", set(r.hadm_id) == {k for k, v in cases.items() if v[2]}, r); check("published limits 24/72", set(q.hadm_id) == {k for k, v in cases.items() if v[3]}, q)
check("onset of suspicion is the earlier, known time the later of the two", all(x.def_time == Z + h(min(cases[x.hadm_id][:2])) and x.known_time == Z + h(max(cases[x.hadm_id][:2])) for x in q.itertuples()))

# ---- 2. cohort part on synthetic raw tables
base_tables = e2e.mimic_tables
def tables():
    icu, abx, mic, s = base_tables(); I, A, M = [], [], []
    def stay(i, t, ax, cx):
        t = T(t); I.append(dict(subject_id=i, hadm_id=i * 10, stay_id=i, intime=t, outtime=t + h(120), age=60)); A.extend((i * 10, t + h(x)) for x in ax); M.extend((i * 10, i * 100 + k, t + h(x), (t + h(x)).date()) for k, x in enumerate(cx))
    stay(13, "2150-11-01 10:00", [49], [1])          # culture, antibiotic 48 h later: enters, t0 = +49 h; no hourly SOFA yet
    stay(14, "2150-11-10 10:00", [1], [49])          # antibiotic, culture 48 h later: leaves
    stay(15, "2150-11-20 10:00", [-40, 20], [1])     # registered t0 = +1 h (antibiotic at -40 h); published t0 = +20 h
    return pd.concat([icu, pd.DataFrame(I)], ignore_index=True), pd.concat([abx, pd.DataFrame(A, columns=["hadm_id", "abx_time"])], ignore_index=True), pd.concat([mic, pd.DataFrame(M, columns=["hadm_id", "micro_specimen_id", "charttime", "chartdate"])], ignore_index=True), s
e2e.mimic_tables = tables; root = tempfile.mkdtemp()
try:
    base, out, esrc = e2e.build(root); P = lambda f, n: os.path.join(base, f, n + ".csv", n + ".csv.gz"); pt = pd.read_csv(P("Hosp", "patients")); pt["gender"] = "M"; pt["anchor_year_group"] = "2008 - 2010"; pt.to_csv(P("Hosp", "patients"), index=False)
    for n in ("prescriptions", "microbiologyevents"): shutil.move(P("Hosp", n), f"{root}/{n}.csv.gz")
    c, so, se = tm.run([f"{REPO}/scripts/rt_cohort.py", "--out", out, "--mimic_base", base, "--eicu_src", esrc, "--prescriptions", f"{root}/prescriptions.csv.gz", "--microbiology", f"{root}/microbiologyevents.csv.gz"]); check("frozen rt_cohort.py ran", c == 0, so[-800:] + se[-800:])
    m0 = pd.read_parquet(f"{out}/rt_cohort/cohort_rt_mimic.parquet"); m0[["stay_id"]].assign(age=60, male=1, anchor_year_group="2008 - 2010").to_parquet(f"{out}/rt_cohort/static_rt_mimic.parquet", index=False)
    with zipfile.ZipFile(f"{root}/MIMIC IV.zip", "w") as z:
        for d, _, fs in os.walk(base):
            for f in fs: z.write(os.path.join(d, f), os.path.join("MIMIC .vi3", os.path.relpath(os.path.join(d, f), base)))
    before = {os.path.join(d, f): os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs}
    cmd = [f"{HERE}/published_limits.py", "--out", out, "--mimic_root", f"{root}/mimic", "--parts", "cohort"]; c, so, se = tm.run(cmd); print(so[-5000:]); print(se[-2500:]); check("cohort part ran from the archive", c == 0 and "CHECK OK" in so, c)
    a, b = m0[m0.keep_primary].set_index("stay_id"), pd.read_parquet(f"{out}/rt_cohort_PUB/cohort_rt_mimic.parquet"); b = b[b.keep_primary].set_index("stay_id"); t = lambda s, x: T(s) + h(x)
    check("stay 13 enters at t0 = +49 h, stay 14 leaves", 13 not in a.index and b.index_time.get(13) == t("2150-11-01 10:00", 49) and 14 in a.index and 14 not in b.index, (sorted(a.index), sorted(b.index)))
    check("stay 15 stays; t0 moves from +1 h to +20 h", a.index_time[15] == t("2150-11-20 10:00", 1) and b.index_time[15] == t("2150-11-20 10:00", 20))
    k = [i for i in a.index if i < 13]; check("all other stays unchanged", set(k) == {i for i in b.index if i < 13} and (a.index_time[k] == b.index_time[k]).all())
    for f in ("sofa_hourly", "chart_sub", "lab_sub"): x = pd.read_parquet(f"{out}/rt_cohort_PUB/{f}_rt_extra.parquet"); check(f"{f} extension holds the new stay only", set(x.subject_id if f == "lab_sub" else x.stay_id) == {13}, x.head())
    check("small counts are hidden", (pd.read_csv(f"{out}/published_limits/cohort/overlap.csv").stays.astype(str).isin(["<10", "0", "10", "11", "12"])).all()); check("no earlier file was changed", all(os.path.getmtime(f) == v for f, v in before.items()))
    shutil.rmtree(f"{out}/published_limits"); x = pd.read_parquet(f"{out}/rt_cohort/cohort_rt_mimic.parquet"); x.loc[0, "index_time"] += h(1); x.to_parquet(f"{out}/rt_cohort/cohort_rt_mimic.parquet", index=False); c, so, se = tm.run(cmd); check("a registered cohort that does not come back stops the run", c != 0 and "STOP" in so + se and "FINAL SUMMARY" not in so)
finally: shutil.rmtree(root, ignore_errors=True); e2e.mimic_tables = base_tables

# ---- 3. studies on a synthetic project
root = tempfile.mkdtemp()
try:
    out = tm.project(root, n=900, ne=400); fast = ["--nboot", "200", "--trees", "60", "--min_events", "20"]; S = lambda f: f"{REPO}/scripts/{f}"
    for s in (["study1_rt.py", "--horizons", "6"], ["study2_onset.py", "--no_exploratory"]): c, so, se = tm.run([S(s[0]), "--out", out] + s[1:] + fast); check(s[0] + " ran", c == 0, se[-800:])
    def go(edit):
        shutil.rmtree(f"{out}/rt_cohort_PUB", ignore_errors=True); shutil.rmtree(f"{out}/published_limits", ignore_errors=True); os.makedirs(f"{out}/rt_cohort_PUB"); m = edit(pd.read_parquet(f"{out}/rt_cohort/cohort_rt_mimic.parquet")); m.to_parquet(f"{out}/rt_cohort_PUB/cohort_rt_mimic.parquet", index=False)
        s = pd.read_parquet(f"{out}/rt_cohort/static_rt_mimic.parquet"); s[s.stay_id.isin(m.stay_id)].to_parquet(f"{out}/rt_cohort_PUB/static_rt_mimic.parquet", index=False)
        return tm.run([f"{HERE}/published_limits.py", "--out", out, "--parts", "study1,theta"] + fast)
    c, so, se = go(lambda m: m); print(se[-2500:]); check("same cohort: script ran", c == 0 and "PUBLISHED LIMITS FINISHED" in so, c); q = pd.read_csv(f"{out}/published_limits/study1/contrasts.csv"); t = pd.read_csv(f"{out}/published_limits/theta/theta.csv")
    check("same cohort: every Study 1 contrast and interval equals the frozen run", len(q) and np.allclose(q.estimate, q.estimate_registered) and np.allclose(q.ci95_lo, q.ci95_lo_registered), q); check("same cohort: every Theta and interval equals the frozen run", len(t) and np.allclose(t.estimate, t.estimate_registered) and np.allclose(t.ci95_lo, t.ci95_lo_registered), t)
    check("reading rule printed for both; nothing called primary", so.count("READING RULE") >= 2 and "PRIMARY" not in so); w = pd.read_csv(f"{out}/published_limits/study1/without_haemodynamics.csv"); e1 = q[(q.dataset == fc.TEST) & (q.contrast == "C-PL minus B-PL")].estimate.iloc[0]
    check("the planted heart-rate signal disappears without haemodynamic inputs", e1 > 0.05 and w.estimate.abs().max() < e1 / 2 + 0.05, (e1, w.estimate.tolist()))
    c, so, se = go(lambda m: m[m.stay_id > 90]); print(so[-6500:]); q = pd.read_csv(f"{out}/published_limits/study1/contrasts.csv"); check("another cohort gives other estimates", c == 0 and not np.allclose(q.estimate, q.estimate_registered))
    c, so, _ = tm.run([f"{HERE}/published_limits.py", "--out", out, "--parts", "study1,theta"] + fast); check("a second start skips finished parts", c == 0 and so.count("already finished") == 2)
finally: shutil.rmtree(root, ignore_errors=True)
r = {"estimate": 0, "ci95_lo": .01, "ci95_hi": .02}; check("reading rule: three outcomes", "does not depend" in pl.verdict("x", r) and "narrowed" in pl.verdict("x", dict(r, ci95_lo=-.01)) and "withdrawn" in pl.verdict("x", dict(r, ci95_lo=-.02, ci95_hi=-.01)))
print("\nALL TESTS PASSED" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}"); sys.exit(bool(FAIL))
