"""Runs study1_rt.py, study2_onset.py and prereg_primary.py from the command line, exactly as in Colab, on a synthetic project
folder with the file names and columns of the real one (no patient data).  A heart-rate rise after shock onset is planted.
Run:  python tests/test_prereg_main.py"""
import json, os, sys, shutil, subprocess, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS); sys.path.insert(0, HERE)
import prereg_common as pc
from test_prereg import FEATS

FAIL = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"), flush=True)
    if not cond: FAIL.append(name)


def project(root, n=900, ne=400, seed=3):
    rng = np.random.default_rng(seed); out = os.path.join(root, "sepsis_project"); rt = os.path.join(out, "rt_cohort"); os.makedirs(rt)
    T0 = pd.Timestamp("2150-01-01")
    # ---------------- MIMIC-IV
    t0 = T0 + pd.to_timedelta(rng.integers(0, 2000, n), unit="D") + pd.to_timedelta(rng.integers(0, 24, n), unit="h")
    shock = rng.random(n) < 0.35
    o = np.where(shock, np.where(rng.random(n) < 0.4, rng.integers(1, 7, n), rng.integers(7, 26, n)), np.nan)
    icu_h = np.where(shock, o + rng.integers(6, 20, n), rng.integers(14, 60, n))
    ids = np.arange(1, n + 1)
    cm = pd.DataFrame(dict(stay_id=ids, subject_id=ids, hadm_id=ids + 10 ** 6, intime=t0 - pd.Timedelta(hours=2),
                           outtime=t0 + pd.to_timedelta(icu_h, unit="h"), index_time=t0,
                           shock_time=t0 + pd.to_timedelta(np.nan_to_num(o, nan=0), unit="h"), keep_primary=True))
    cm.loc[~shock, "shock_time"] = pd.NaT
    cm["shock"] = shock.astype(int); cm["hours_to_shock"] = o
    cm.to_parquet(f"{rt}/cohort_rt_mimic.parquet", index=False)
    pd.DataFrame(dict(stay_id=ids, age=rng.normal(65, 12, n), male=rng.integers(0, 2, n),
                      anchor_year_group=rng.choice(pc.DEV_GROUPS + ["2017 - 2019", "2020 - 2022"], n))).to_parquet(f"{rt}/static_rt_mimic.parquet", index=False)
    chart, lab, sofa = [], [], []
    for i in range(n):
        hrs = pd.date_range(t0[i] - pd.Timedelta(hours=30), t0[i] + pd.Timedelta(hours=int(icu_h[i])), freq="h")
        rel = (hrs - t0[i]) / pd.Timedelta(hours=1) - (o[i] if shock[i] else 1e9)
        hr = 85 + rng.normal(0, 8, len(hrs)) + np.where(rel >= 0, 25, 0)            # heart rate rises once shock has begun
        chart.append(pd.DataFrame(dict(stay_id=ids[i], charttime=hrs + pd.Timedelta(minutes=10), itemid=220045, valuenum=hr)))
        chart.append(pd.DataFrame(dict(stay_id=ids[i], charttime=hrs + pd.Timedelta(minutes=20), itemid=220052, valuenum=75 + rng.normal(0, 8, len(hrs)))))
        lab.append(pd.DataFrame(dict(subject_id=ids[i], charttime=hrs[::4] + pd.Timedelta(minutes=5), itemid=51265, valuenum=rng.normal(200, 40, len(hrs[::4])))))
        sofa.append(pd.DataFrame(dict(stay_id=ids[i], hr=hrs, sofa=3, s_resp=1, s_coag=1, s_liver=0, s_cv=np.where(rel >= 0, 4, 0), s_cns=0,
                                      s_renal=1, gcs_min=15.0, pf_min=300.0, any_pressor=(rel >= 0).astype(int), lactate=np.where(rel >= 0, 3.0, 1.0))))
    pd.concat(chart).to_parquet(f"{out}/chart_sub.parquet", index=False)
    pd.concat(lab).assign(hadm_id=0).to_parquet(f"{out}/lab_sub.parquet", index=False)
    pd.concat(sofa).to_parquet(f"{out}/sofa_hourly.parquet", index=False)
    pd.DataFrame(columns=["stay_id", "subject_id", "hadm_id", "anchor_year_group", "race", "gender", "shock", "hours_to_shock"] + FEATS).to_parquet(f"{out}/features_mimic.parquet", index=False)
    # ---------------- eICU-CRD
    eids = np.arange(1, ne + 1); t0h = rng.integers(0, 5, ne); es = rng.random(ne) < 0.35
    eo = np.where(es, np.where(rng.random(ne) < 0.4, rng.integers(1, 7, ne), rng.integers(7, 26, ne)), np.nan)
    eicu_h = np.where(es, eo + rng.integers(6, 20, ne), rng.integers(14, 60, ne))
    pd.DataFrame(dict(stay_id=eids, t0_hr=t0h, shock_hr=t0h + eo, shock=es.astype(int), hours_to_shock=eo, keep_primary=True,
                      hospitalid=rng.integers(1, 25, ne))).to_parquet(f"{rt}/cohort_rt_eicu.parquet", index=False)
    pd.DataFrame(dict(stay_id=eids, age=rng.normal(65, 12, ne), male=rng.integers(0, 2, ne), hospitalid=rng.integers(1, 25, ne),
                      outoffset=(t0h + eicu_h) * 60)).to_parquet(f"{rt}/static_rt_eicu.parquet", index=False)
    vp, va, el, es_ = [], [], [], []
    for i in range(ne):
        h = np.arange(-24, int(t0h[i] + eicu_h[i]) + 1); rel = h - t0h[i] - (eo[i] if es[i] else 1e9)
        vp.append(pd.DataFrame(dict(stay_id=eids[i], t=h * 60 + 10, heartrate=85 + rng.normal(0, 8, len(h)) + np.where(rel >= 0, 25, 0),
                                    respiration=18.0, sao2=97.0, temperature=37.0, systemicsystolic=np.nan, systemicdiastolic=np.nan, systemicmean=np.nan)))
        va.append(pd.DataFrame(dict(stay_id=eids[i], t=h * 60 + 20, noninvasivesystolic=120.0, noninvasivediastolic=70.0, noninvasivemean=85.0)))
        el.append(pd.DataFrame(dict(stay_id=eids[i], t=h[::4] * 60 + 5, labname="platelets x 1000", v=200.0)))
        es_.append(pd.DataFrame(dict(stay_id=eids[i], hr=h, sofa=3, s_resp=1, s_coag=1, s_liver=0, s_cv=np.where(rel >= 0, 4, 0), s_cns=0, s_renal=1,
                                     gcs_min=15.0, pf_min=300.0, any_pressor=(rel >= 0).astype(int), lactate=np.where(rel >= 0, 3.0, 1.0))))
    pd.concat(vp).to_parquet(f"{out}/eicu_vitalp_sub.parquet", index=False); pd.concat(va).to_parquet(f"{out}/eicu_vitala_sub.parquet", index=False)
    pd.concat(el).to_parquet(f"{out}/eicu_lab_sub.parquet", index=False); pd.concat(es_).to_parquet(f"{out}/sofa_hourly_eicu.parquet", index=False)
    return out


def run(args):
    r = subprocess.run([sys.executable, "-W", "ignore"] + args, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def main():
    root = tempfile.mkdtemp()
    try:
        out = project(root)
        fast = ["--nboot", "200", "--trees", "60", "--min_events", "0"]
        code, so, se = run([os.path.join(SCRIPTS, "study1_rt.py"), "--out", out] + fast)
        print(so[-1800:]); print(se[-1500:])
        check("study1_rt.py runs from the command line", code == 0, code)
        p1 = json.load(open(f"{out}/study1/study1_primary.json"))
        check("Study 1 primary E1 > 0 with the planted post-onset rise", p1["estimate"] > 0.05 and p1["p_two_sided"] < 0.05, p1)
        for f in ("study1_auroc.csv", "study1_contrasts.csv", "study1_ns.csv", "study1_log.txt"):
            check(f"Study 1 output {f}", os.path.exists(f"{out}/study1/{f}"))
        code, so, se = run([os.path.join(SCRIPTS, "study1_rt.py"), "--out", out, "--permute_labels", "--horizons", "6"] + fast)
        check("Study 1 permuted-label dry run writes to its own folder", code == 0 and os.path.exists(f"{out}/study1_dryrun_permuted/study1_auroc.csv"), se[-800:])
        a = pd.read_csv(f"{out}/study1_dryrun_permuted/study1_auroc.csv")
        check("Study 1 dry run: all AUROCs near 0.5", bool((a.auroc - 0.5).abs().max() < 0.12), a.auroc.round(3).tolist())
        code, so, se = run([os.path.join(SCRIPTS, "study2_onset.py"), "--out", out, "--seeds", "42"] + fast)
        print(so[-2500:]); print(se[-1500:])
        check("study2_onset.py runs from the command line", code == 0, code)
        p2 = json.load(open(f"{out}/study2/study2_primary.json"))
        check("Study 2 primary Theta > 0 with the planted jump at onset", float(p2["estimate"]) > 0.1 and float(p2["p_two_sided"]) < 0.05, p2)
        for f in ("study2_curve.csv", "study2_theta.csv", "study2_sampling.csv", "study2_exploratory.csv", "study2_log.txt"):
            check(f"Study 2 output {f}", os.path.exists(f"{out}/study2/{f}"))
        code, so, se = run([os.path.join(SCRIPTS, "prereg_primary.py"), "--out", out])
        print(so); print(se[-800:])
        check("prereg_primary.py runs and writes the Holm table", code == 0 and os.path.exists(f"{out}/prereg_primary_results.csv"), se[-500:])
        r = pd.read_csv(f"{out}/prereg_primary_results.csv")
        check("Holm table: H1 and H2 rejected with planted signals", list(r.pattern.str.startswith("rejected")) == [True, True], r[["hypothesis", "pattern"]])
        # ---------------- sensitivity cohorts (--cohort): files written as sensitivity_cohorts.py would write them
        rt = f"{out}/rt_cohort"
        cm = pd.read_parquet(f"{rt}/cohort_rt_mimic.parquet"); ce = pd.read_parquet(f"{rt}/cohort_rt_eicu.parquet")
        c4 = cm.copy(); c4["hours_to_shock"] = c4.hours_to_shock + 2; c4.to_parquet(f"{rt}/cohort_rt_mimic_SA4.parquet", index=False)
        e4 = ce.copy(); e4["hours_to_shock"] = e4.hours_to_shock + 2; e4.to_parquet(f"{rt}/cohort_rt_eicu_SA4.parquet", index=False)
        ce.iloc[: len(ce) * 3 // 4].to_parquet(f"{rt}/cohort_rt_eicu_SA3.parquet", index=False)
        code, so, se = run([os.path.join(SCRIPTS, "study1_rt.py"), "--out", out, "--cohort", "SA4", "--horizons", "6"] + fast)
        c = pd.read_csv(f"{out}/study1_SA4/study1_contrasts.csv") if code == 0 else pd.DataFrame(columns=["role"])
        check("Study 1 --cohort SA4 runs, writes study1_SA4/, no row is labelled PRIMARY",
              code == 0 and not c.role.str.contains("PRIMARY").any() and "cohort SA4" in so, se[-800:])
        code, so, se = run([os.path.join(SCRIPTS, "study2_onset.py"), "--out", out, "--cohort", "SA3", "--seeds", "42", "--no_exploratory"] + fast)
        check("Study 2 --cohort SA3 runs and writes study2_SA3/", code == 0 and os.path.exists(f"{out}/study2_SA3/study2_theta.csv"), se[-800:])
        smp = pd.read_csv(f"{out}/study2_SA3/study2_sampling.csv") if code == 0 else None
        check("Study 2 SA3: eICU-CRD sampled from the SA3 cohort (fewer stays than primary)", smp is not None and
              int(smp[smp.database == "eICU-CRD"].events.sum()) <= int(pd.read_csv(f"{out}/study2/study2_sampling.csv").query("database == 'eICU-CRD'").events.sum()))
        code, so, se = run([os.path.join(SCRIPTS, "study2_onset.py"), "--out", out, "--cohort", "SA1"] + fast)
        check("Study 2 refuses SA1 (Study 1 only)", code != 0 and "Study 1 only" in so + se)
        code, so, se = run([os.path.join(SCRIPTS, "study1_rt.py"), "--out", out, "--cohort", "SA2"] + fast)
        check("Study 1 --cohort SA2 without its files stops with a clear message", code != 0 and "STOP" in so + se)
        # D7: an evaluation set with fewer events than the threshold is reported as not estimable, without crashing
        code, so, se = run([os.path.join(SCRIPTS, "study1_rt.py"), "--out", out, "--horizons", "6", "--nboot", "200", "--trees", "60",
                            "--min_events", "100000", "--tag", "d7"])
        c = pd.read_csv(f"{out}/study1_d7/study1_contrasts.csv") if code == 0 and os.path.getsize(f"{out}/study1_d7/study1_contrasts.csv") > 2 else pd.DataFrame(columns=["dataset"])
        nsd = pd.read_csv(f"{out}/study1_d7/study1_ns.csv") if code == 0 else pd.DataFrame(columns=["estimable"])
        check("D7: Study 1 with too few events runs, estimates nothing for those sets and says so",
              code == 0 and "NOT ESTIMATED" in so and not (c.dataset != "MIMIC-IV all years, 5-fold cross-fitted").any()
              and nsd.estimable.astype(str).str.startswith("no").any(), (code, se[-600:]))
        code, so, se = run([os.path.join(SCRIPTS, "study2_onset.py"), "--out", out, "--seeds", "42", "--no_exploratory", "--nboot", "200",
                            "--trees", "60", "--min_events", "100000", "--tag", "d7"])
        check("D7: Study 2 with too few MIMIC-IV events stops with a clear message", code != 0 and "not estimable" in so + se, se[-400:])
        p1b = json.load(open(f"{out}/study1/study1_primary.json"))
        check("primary results untouched by the sensitivity runs", p1b == p1)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL MAIN-SCRIPT TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
