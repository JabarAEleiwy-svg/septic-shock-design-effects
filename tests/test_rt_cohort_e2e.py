"""End-to-end test of scripts/rt_cohort.py: synthetic RAW files in the notebook layout, the v1.3.3 project files derived
from them, then the whole script as it would run in Colab (continuity check, SOFA extension, RT cohort, outputs).
No patient data.  Run:  python tests/test_rt_cohort_e2e.py"""
import os, sys, shutil, subprocess, tempfile
import numpy as np, pandas as pd, duckdb
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS); sys.path.insert(0, HERE)
import rt_cohort as rc
from test_rt_cohort import mimic_tables

T = pd.Timestamp
FAIL = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond: FAIL.append(name)


def write_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); df.to_csv(path, index=False, compression="gzip")


def build(root):
    base = os.path.join(root, "mimiciv"); out = os.path.join(root, "project"); esrc = os.path.join(root, "eicu"); os.makedirs(out)
    P = lambda folder, name: os.path.join(base, folder, f"{name}.csv", f"{name}.csv.gz")
    icu, abx, micro, _ = mimic_tables()
    # stay 12: earliest pair of the admission is 3 days before ICU admission (so v1.3.3 drops the admission),
    # a later pair is inside the window -> an RT candidate WITHOUT v1.3.3 hourly SOFA -> exercises the SOFA extension
    icu = pd.concat([icu, pd.DataFrame([dict(subject_id=12, hadm_id=120, stay_id=12, intime=T("2150-12-04 10:00"),
                                             outtime=T("2150-12-09 10:00"), age=60)])], ignore_index=True)
    abx = pd.concat([abx, pd.DataFrame({"hadm_id": [120, 120], "abx_time": [T("2150-12-01 09:00"), T("2150-12-04 11:00")]})], ignore_index=True)
    micro = pd.concat([micro, pd.DataFrame({"hadm_id": [120, 120], "micro_specimen_id": [1201, 1202],
                       "charttime": [T("2150-12-01 10:00"), T("2150-12-04 12:30")], "chartdate": [T("2150-12-01").date(), T("2150-12-04").date()]})], ignore_index=True)
    # raw MIMIC-IV tables
    write_csv(icu[["subject_id", "hadm_id", "stay_id", "intime", "outtime"]], P("ICU", "icustays"))
    adm = icu[["subject_id", "hadm_id", "intime"]].drop_duplicates("hadm_id").rename(columns={"intime": "admittime"})
    write_csv(adm, P("Hosp", "admissions"))
    pts = icu[["subject_id"]].drop_duplicates().assign(anchor_age=60, anchor_year=2150)
    write_csv(pts, P("Hosp", "patients"))
    write_csv(abx.rename(columns={"abx_time": "starttime"}).assign(stoptime=lambda d: d.starttime + pd.Timedelta(days=1),
                                                                    drug="Vancomycin", route="IV"), P("Hosp", "prescriptions"))
    write_csv(micro, P("Hosp", "microbiologyevents"))
    # clinical data: platelets 40 every 6 h (coagulation SOFA 3) except stay 4; vasopressor + lactate 3 as in mimic_tables
    lab, chart, vaso = [], [], []
    for r in icu.itertuples():
        if r.stay_id != 4:
            for t in pd.date_range(r.intime - pd.Timedelta(hours=23), r.outtime, freq="6h"):
                lab.append(dict(subject_id=r.subject_id, hadm_id=r.hadm_id, charttime=t, itemid=51265, valuenum=40.0))
        chart.append(dict(subject_id=r.subject_id, hadm_id=r.hadm_id, stay_id=r.stay_id, caregiver_id=1, charttime=r.intime + pd.Timedelta(minutes=5),
                          storetime=r.intime + pd.Timedelta(minutes=6), itemid=220052, value="75", valuenum=75.0, valueuom="mmHg", warning=0))
    for sid, start, hadm, subj in [(9, T("2150-09-01 08:00"), 90, 9), (1, T("2150-01-01 19:00"), 10, 1)]:
        vaso.append(dict(stay_id=sid, starttime=start, endtime=start + pd.Timedelta(hours=10), itemid=221906, rate=0.05, rateuom="mcg/kg/min", amount=1.0))
        lab.append(dict(subject_id=subj, hadm_id=hadm, charttime=start + pd.Timedelta(minutes=10), itemid=50813, valuenum=3.0))
    write_csv(pd.DataFrame(lab), P("Hosp", "labevents")); write_csv(pd.DataFrame(chart), P("ICU", "chartevents"))
    write_csv(pd.DataFrame(vaso), P("ICU", "inputevents"))
    # v1.3.3 project files, built with the v1.3.3 rules from these raw files (what the notebook would have saved)
    con = duckdb.connect(); rc.load_mimic_raw(con, base, None, None)
    con.execute("""CREATE TABLE coh AS WITH cx AS (SELECT DISTINCT hadm_id, micro_specimen_id, coalesce(charttime, CAST(chartdate AS TIMESTAMP)) AS cx_time FROM micro_raw),
        susp AS (SELECT hadm_id, MIN(si) AS si FROM (SELECT a.hadm_id, CASE WHEN a.abx_time <= c.cx_time AND c.cx_time <= a.abx_time + INTERVAL 72 HOUR THEN a.abx_time
                 WHEN c.cx_time < a.abx_time AND a.abx_time <= c.cx_time + INTERVAL 24 HOUR THEN c.cx_time END AS si FROM abx_raw a JOIN cx c USING (hadm_id)) WHERE si IS NOT NULL GROUP BY hadm_id)
        SELECT s.* FROM icu_all s JOIN susp x USING (hadm_id) WHERE x.si BETWEEN s.intime - INTERVAL 48 HOUR AND s.intime + INTERVAL 24 HOUR
        QUALIFY row_number() OVER (PARTITION BY s.hadm_id ORDER BY s.intime) = 1""")
    ids = con.execute("SELECT stay_id FROM coh").df().stay_id
    check("e2e setup: stay 12 is not in the v1.3.3 SOFA cohort", 12 not in set(ids))
    con.register("ids_df", pd.DataFrame({"stay_id": ids}))
    # v1.3.3 SOFA file: subsets as in notebook cell 21, hourly SOFA as in cell 23 (the script's port of it)
    con.execute("CREATE OR REPLACE TABLE cohort AS SELECT * FROM icu_all WHERE stay_id IN (SELECT stay_id FROM ids_df)")
    con.execute(f"""CREATE OR REPLACE TABLE chart_sub AS SELECT c.stay_id, c.charttime, c.itemid, c.valuenum FROM read_csv('{P('ICU','chartevents')}', header=true) c
                    JOIN cohort k USING (stay_id) WHERE c.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime""")
    con.execute(f"""CREATE OR REPLACE TABLE lab_sub AS SELECT l.subject_id, l.hadm_id, l.charttime, l.itemid, l.valuenum FROM read_csv('{P('Hosp','labevents')}', header=true) l
                    JOIN cohort k ON k.subject_id = l.subject_id AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime""")
    con.execute(f"""CREATE OR REPLACE TABLE vaso_sub AS SELECT i.stay_id, i.starttime, i.endtime, i.itemid, i.rate FROM read_csv('{P('ICU','inputevents')}', header=true) i
                    JOIN cohort k USING (stay_id)""")
    rc.sofa_from_subsets(con)
    con.execute(f"COPY sofa_new TO '{out}/sofa_hourly.parquet' (FORMAT PARQUET)")
    con.execute(f"CREATE OR REPLACE TABLE sofa AS SELECT * FROM read_parquet('{out}/sofa_hourly.parquet')")
    rc.mimic_shock(con); rc.mimic_legacy(con)
    con.execute(f"COPY legacy TO '{out}/cohort_final_mimic.parquet' (FORMAT PARQUET)")
    # eICU raw + project files
    F = lambda n: os.path.join(esrc, f"{n}.csv.gz")
    write_csv(pd.DataFrame(dict(patientunitstayid=[1, 2, 3, 4, 5], hospitalid=[7, 7, 8, 8, 9], unitdischargeoffset=[5000, 5000, 5000, 5000, 100],
                                age=["65", "> 89", "70", "50", "17"], unitvisitnumber=[1, 1, 1, 1, 1])), F("patient"))
    write_csv(pd.DataFrame(dict(patientunitstayid=[1, 2, 3, 4, 5], drugstartoffset=[30, -90, 60, 10, 10], drugordercancelled=["No"] * 5,
                                drugname=["CEFTRIAXONE"] * 5, routeadmin=["IV"] * 5)), F("medication"))
    write_csv(pd.DataFrame(dict(patientunitstayid=[1, 3, 5], culturetakenoffset=[300, 1000, 100])), F("microLab"))
    write_csv(pd.DataFrame(dict(patientunitstayid=[2, 3], diagnosisoffset=[-30, 200], diagnosisstring=["infectious diseases|sepsis"] * 2,
                                icd9code=["038.9", "038.9"])), F("diagnosis"))
    rows = [dict(stay_id=s, hr=h, sofa=3, lactate=1.0, any_pressor=0) for s, o in [(1, 5000), (2, 5000), (3, 5000), (4, 5000)]
            for h in range(-24, min(int(np.floor(o / 60)), 168) + 1)]
    pd.DataFrame(rows).to_parquet(os.path.join(out, "sofa_hourly_eicu.parquet"), index=False)
    # v1.3.3 eICU cohort: index = max(first-antibiotic hour, SOFA hour, 0) = 0, 0, 1 (antibiotic at 60 min -> hour 1);
    # stay 5 is under 18; stay 4 has no culture or diagnosis
    pd.DataFrame(dict(stay_id=[1, 2, 3], hours_icu_to_pred=[1, 1, 2])).to_parquet(os.path.join(out, "features_eicu.parquet"), index=False)
    return base, out, esrc


def main():
    root = tempfile.mkdtemp()
    try:
        base, out, esrc = build(root)
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_cohort.py"), "--out", out, "--mimic_base", base, "--eicu_src", esrc],
                           capture_output=True, text=True)
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        check("e2e: script finished", r.returncode == 0, r.returncode)
        od = os.path.join(out, "rt_cohort")
        check("e2e: continuity MIMIC-IV passed", "index differs 0" in r.stdout and "stays in one only 0" in r.stdout)
        check("e2e: SOFA port self-check passed", "differing values 0" in r.stdout)
        m = pd.read_parquet(os.path.join(od, "cohort_rt_mimic.parquet")).set_index("stay_id")
        check("e2e: stay 12 entered through the SOFA extension, t0 = culture hour 12:00",
              12 in m.index and m.loc[12, "index_time"] == T("2150-12-04 12:00"), m.index.tolist())
        check("e2e: extension file written", os.path.exists(os.path.join(od, "sofa_hourly_rt_extra.parquet")))
        e = pd.read_parquet(os.path.join(od, "cohort_rt_eicu.parquet")).set_index("stay_id")
        check("e2e: eICU t0 hours 5, 0, 3", (e.loc[1, "t0_hr"], e.loc[2, "t0_hr"], e.loc[3, "t0_hr"]) == (5, 0, 3), e[["t0_hr"]])
        check("e2e: eICU under-18 stay excluded", 5 not in e.index)
        for f in ["rt_flow.csv", "rt_overlap.csv", "rt_index_shift.csv", "rt_timestamp_audit.csv", "rt_dateonly.csv", "rt_log.txt"]:
            check(f"e2e: aggregated output {f}", os.path.exists(os.path.join(od, f)))
        flow = pd.read_csv(os.path.join(od, "rt_flow.csv"))
        check("e2e: flow table has both databases", set(flow.database) == {"MIMIC-IV", "eICU-CRD"}, flow)
        # a deliberately corrupted v1.3.3 file must stop the run
        ref = pd.read_parquet(os.path.join(out, "cohort_final_mimic.parquet"))
        ref.loc[0, "index_time"] = ref.loc[0, "index_time"] + pd.Timedelta(hours=1)
        ref.to_parquet(os.path.join(out, "cohort_final_mimic.parquet"), index=False)
        r2 = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_cohort.py"), "--out", out, "--mimic_base", base, "--eicu_src", esrc],
                            capture_output=True, text=True)
        check("e2e: corrupted v1.3.3 cohort stops the run", r2.returncode != 0 and "STOP" in (r2.stderr + r2.stdout), r2.returncode)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL END-TO-END TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
