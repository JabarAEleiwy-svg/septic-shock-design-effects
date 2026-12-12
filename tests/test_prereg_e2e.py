"""End-to-end test of rt_features_check.py: synthetic raw files and v1.3.3 project files in the Colab layout of this project
(MIMIC folder with a space in its name), then rt_cohort.py and rt_features_check.py as they run in Colab.  No patient data.
Run:  python tests/test_prereg_e2e.py"""
import os, sys, shutil, subprocess, tempfile
import numpy as np, pandas as pd, duckdb
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS); sys.path.insert(0, HERE)
import prereg_common as pc, test_rt_cohort_e2e as e2e

FAIL = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"), flush=True)
    if not cond: FAIL.append(name)


def main():
    root = tempfile.mkdtemp()
    try:
        base, out, esrc = e2e.build(root)
        # Colab layout: MIMIC folder with a space; prescriptions and microbiologyevents in the Drive root
        mroot = os.path.join(root, "content", "mimic"); os.makedirs(mroot); nb = os.path.join(mroot, "MIMIC .vi3"); shutil.move(base, nb)
        drive = os.path.join(root, "content", "drive", "MyDrive"); os.makedirs(drive); proj = os.path.join(drive, "sepsis_project")
        shutil.move(out, proj)
        for t in ("prescriptions", "microbiologyevents"):
            shutil.move(os.path.join(nb, "Hosp", f"{t}.csv", f"{t}.csv.gz"), os.path.join(drive, f"{t}.csv.gz"))
        P = lambda f, n: os.path.join(nb, f, f"{n}.csv", f"{n}.csv.gz")
        pts = pd.read_csv(P("Hosp", "patients")); pts["gender"] = np.where(pts.subject_id % 2, "M", "F")
        pts["anchor_year_group"] = np.where(pts.subject_id % 3, "2008 - 2010", "2017 - 2019"); pts.to_csv(P("Hosp", "patients"), index=False, compression="gzip")
        ep = pd.read_csv(os.path.join(esrc, "patient.csv.gz")); ep["gender"] = np.where(ep.patientunitstayid % 2, "Male", "Female")
        ep.to_csv(os.path.join(esrc, "patient.csv.gz"), index=False, compression="gzip")
        # v1.3.3 subsets and feature files (what the notebook saved), for the v1.3.3 cohort
        con = duckdb.connect()
        cm = pd.read_parquet(os.path.join(proj, "cohort_final_mimic.parquet"))
        icu = pd.read_csv(P("ICU", "icustays"), parse_dates=["intime", "outtime"])
        cohort_sofa_ids = pd.read_parquet(os.path.join(proj, "sofa_hourly.parquet")).stay_id.unique()
        k = icu[icu.stay_id.isin(cohort_sofa_ids)]
        con.register("k", k)
        con.execute(f"""COPY (SELECT c.stay_id, c.charttime, c.itemid, c.valuenum FROM read_csv('{P('ICU','chartevents')}', header=true) c
                        JOIN k USING (stay_id) WHERE c.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime) TO '{proj}/chart_sub.parquet' (FORMAT PARQUET)""")
        con.execute(f"""COPY (SELECT l.subject_id, l.hadm_id, l.charttime, l.itemid, l.valuenum FROM read_csv('{P('Hosp','labevents')}', header=true) l
                        JOIN k ON k.subject_id = l.subject_id AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime) TO '{proj}/lab_sub.parquet' (FORMAT PARQUET)""")
        # eICU SOFA file with all component columns (as the real sofa_hourly_eicu.parquet)
        se = pd.read_parquet(os.path.join(proj, "sofa_hourly_eicu.parquet"))
        for c in ("s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal"): se[c] = 0
        se["gcs_min"] = 15.0; se["pf_min"] = 300.0; se.to_parquet(os.path.join(proj, "sofa_hourly_eicu.parquet"), index=False)
        # eICU subsets (small synthetic) and features_eicu with the same builder
        fe0 = pd.read_parquet(os.path.join(proj, "features_eicu.parquet"))
        vp = pd.DataFrame(dict(stay_id=[1, 2, 3], t=[30, 30, 30], heartrate=[80., 90., 100.], respiration=18., sao2=97., temperature=37.,
                               systemicsystolic=np.nan, systemicdiastolic=np.nan, systemicmean=np.nan))
        va = pd.DataFrame(dict(stay_id=[1, 2, 3], t=[20, 20, 20], noninvasivesystolic=120., noninvasivediastolic=70., noninvasivemean=85.))
        el = pd.DataFrame(dict(stay_id=[1, 2, 3], t=[10, 10, 10], labname="lactate", v=[1.1, 1.2, 1.3]))
        for n, d in [("eicu_vitalp_sub", vp), ("eicu_vitala_sub", va), ("eicu_lab_sub", el)]:
            d.to_parquet(os.path.join(proj, n + ".parquet"), index=False)
        pc.load_sources(con, proj, os.path.join(proj, "rt_cohort_none"))
        w = cm.merge(icu[["stay_id", "subject_id", "intime"]], on="stay_id").assign(rid=lambda d: d.stay_id, wend=lambda d: d.index_time + pd.Timedelta(hours=1))
        fm = pc.features_mimic(con, w).rename(columns={"rid": "stay_id"})
        st = w[["stay_id", "subject_id"]].merge(icu[["stay_id", "hadm_id"]], on="stay_id").merge(pts[["subject_id", "anchor_year_group", "gender"]], on="subject_id")
        st["age"] = 60; st["male"] = (st.gender == "M").astype(int); st["race"] = "x"; st["shock"] = 0; st["hours_to_shock"] = np.nan
        st.merge(fm, on="stay_id").to_parquet(os.path.join(proj, "features_mimic.parquet"), index=False)
        pc.load_sources(con, proj, os.path.join(proj, "rt_cohort_none"))
        fe = pc.features_eicu(con, fe0.assign(rid=fe0.stay_id, wend_hr=fe0.hours_icu_to_pred)).rename(columns={"rid": "stay_id"})
        g = ep.rename(columns={"patientunitstayid": "stay_id"})
        fe = fe.merge(g.assign(age=pd.to_numeric(g.age.astype(str).str.replace("> 89", "90"), errors="coerce"), male=(g.gender == "Male").astype(int))[["stay_id", "age", "male"]], on="stay_id")
        fe.assign(shock=0, hours_to_shock=np.nan).to_parquet(os.path.join(proj, "features_eicu.parquet"), index=False)
        # rt_cohort.py then rt_features_check.py, as in Colab
        env = dict(os.environ, RT_DRIVE=drive, RT_MIMIC_ROOT=mroot, RT_EICU=esrc, RT_REPO=os.path.join(HERE, ".."))
        r = subprocess.run([sys.executable, "/home/claude/out/run_rt.py"], env=env, capture_output=True, text=True)
        check("rt_cohort.py through run_rt.py finished", r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:])
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_features_check.py"), "--out", proj, "--mimic_root", mroot, "--eicu_src", esrc],
                           capture_output=True, text=True)
        print(r.stdout[-3000:]); print(r.stderr[-2000:])
        check("rt_features_check.py finished", r.returncode == 0, r.returncode)
        check("builder self-check passed in both databases", "builder self-check PASSED in both databases" in r.stdout)
        check("static predictors matched", "mismatches 0 (must be 0)" in r.stdout)
        rt = os.path.join(proj, "rt_cohort")
        for f in ("chart_sub_rt_extra", "lab_sub_rt_extra", "static_rt_mimic", "static_rt_eicu"):
            check(f"output {f}.parquet", os.path.exists(os.path.join(rt, f + ".parquet")))
        x = pd.read_parquet(os.path.join(rt, "chart_sub_rt_extra.parquet"))
        check("extension subsets hold the new stay (stay 12) only", set(x.stay_id) == {12}, set(x.stay_id))
        # a corrupted v1.3.3 feature file must stop the run
        f = pd.read_parquet(os.path.join(proj, "features_mimic.parquet")); assert f["plt_min"].notna().any(); f["plt_min"] = f["plt_min"] + 1
        f.to_parquet(os.path.join(proj, "features_mimic.parquet"), index=False)
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_features_check.py"), "--out", proj, "--mimic_root", mroot, "--eicu_src", esrc],
                           capture_output=True, text=True)
        check("corrupted features_mimic.parquet stops the run", r.returncode != 0 and "STOP" in (r.stdout + r.stderr), r.stdout[-500:])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL PREREG END-TO-END TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
