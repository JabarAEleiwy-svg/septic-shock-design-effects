"""Tests of the registered sensitivity analyses SA1, SA2, SA3, SA4 (scripts/sensitivity_cohorts.py, rt_cohort.py --variant SA2,
rt_features_check.py --variant SA2, prereg_common.load_cohort).  Synthetic tables only, no patient data.
Run:  python tests/test_sensitivity.py
  1. SA1 rule (known_onset) against an independent pandas oracle on random pressor/lactate series, both hour types
  2. sa1_frame / sa4_frame: labels, keep flags, onset never earlier under SA4
  3. eMAR loader: drug and route filters inherited through pharmacy_id; only doses given count; eMAR-era admissions
  4. end to end on the synthetic raw project of test_rt_cohort_e2e: rt_cohort.py, sensitivity_cohorts.py (all self-checks),
     rt_cohort.py --variant SA2, rt_features_check.py --variant SA2, load_cohort for every variant
"""
import os, sys, shutil, subprocess, tempfile
import numpy as np, pandas as pd, duckdb
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS); sys.path.insert(0, HERE)
import sensitivity_cohorts as sc
import outcome_definitions as od
import rt_cohort as rc
import prereg_common as pc

T = pd.Timestamp
FAIL = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"), flush=True)
    if not cond: FAIL.append(name)


# ---------------------------------------------------------------------------------------------------- 1. SA1 rule
def oracle_known(df, idx):
    out = {}
    for sid, g in df.sort_values(["stay_id", "hr"]).groupby("stay_id"):
        p = g.any_pressor.values; lac = g.lactate.values.astype(float); hr = g.hr.values; n = len(g); i0 = idx[sid]
        for i in range(n):
            if hr[i] > i0 or p[i] != 1: continue
            lo, hi = max(0, i - 6), min(n, i + 7)
            w = [lac[j] for j in range(lo, hi) if hr[j] <= i0 and not np.isnan(lac[j])]
            if w and max(w) > 2:
                out[sid] = hr[i]; break
    return out


def test_rule():
    rng = np.random.default_rng(7)
    for ts in (False, True):
        rows, idx = [], {}
        for sid in range(1, 301):
            n = int(rng.integers(5, 40)); h0 = T("2150-01-01") if ts else -24
            hrs = [h0 + (pd.Timedelta(hours=k) if ts else k) for k in range(n)]
            lac = np.where(rng.random(n) < 0.25, rng.uniform(0.5, 4, n), np.nan)
            pr = (rng.random(n) < 0.25).astype(int)
            idx[sid] = hrs[int(rng.integers(0, n))]
            rows += [dict(stay_id=sid, hr=hrs[k], lactate=lac[k], any_pressor=pr[k]) for k in range(n)]
        df = pd.DataFrame(rows)
        con = duckdb.connect(); con.register("src", df)
        got = sc.known_onset(con, "src", pd.Series(idx), ts).set_index("stay_id")["onset"].to_dict()
        exp = oracle_known(df, idx)
        check(f"SA1 rule equals the oracle ({'timestamp' if ts else 'integer'} hours; {len(exp)} stays with knowable shock)",
              set(got) == set(exp) and all(got[k] == exp[k] for k in exp), (len(got), len(exp)))
        prim = od.onset_frame(con, "src", "primary", ts).set_index("stay_id")["onset"]
        check(f"SA1: knowable shock implies labelled onset at or before the index ({'ts' if ts else 'int'})",
              all(k in prim.index and prim[k] <= idx[k] for k in got))
        lab_only_later = [k for k in prim.index if prim[k] <= idx[k] and k not in got]
        check(f"SA1: some stays labelled at or before the index are NOT knowable there ({len(lab_only_later)})", len(lab_only_later) > 0)


# ---------------------------------------------------------------------------------------------------- 2. frames
def test_frames():
    # MIMIC-IV-like: stay 1 knowable (excluded), stay 2 labelled before t0 but not knowable (kept, event), stay 3 later event
    m = pd.DataFrame(dict(stay_id=[1, 2, 3, 4], index_time=[T("2150-01-01 10:00")] * 4,
                          shock_time=[T("2150-01-01 08:00"), T("2150-01-01 09:00"), T("2150-01-01 15:00"), pd.NaT],
                          in_icu_at_pred=[True] * 4, shock_at_or_before_t0=[True, True, False, False]))
    m["hours_to_shock"] = (m.shock_time - m.index_time) / pd.Timedelta(hours=1)
    m["keep_primary"] = m.in_icu_at_pred & ~m.shock_at_or_before_t0; m["shock"] = m.shock_time.notna().astype(int)
    f = sc.sa1_frame(m, {1}, "MIMIC-IV").set_index("stay_id")
    check("SA1 frame: knowable stay excluded, unknowable early stay kept", list(f.keep_primary) == [False, True, True, True])
    check("SA1 frame: kept early stay is an event at every horizon (hours_to_shock -1)", f.loc[2, "shock"] == 1 and f.loc[2, "hours_to_shock"] == -1)
    e = pd.DataFrame(dict(stay_id=[1, 2, 3], t0_hr=[5, 5, 5], shock_hr=[3, 7, np.nan], in_icu_at_pred=True,
                          shock_at_or_before_t0=[True, False, False], keep_primary=[False, True, True]))
    e["shock"] = (e.shock_hr > e.t0_hr).astype(int); e["hours_to_shock"] = e.shock_hr - e.t0_hr
    fe = sc.sa1_frame(e, set(), "eICU-CRD").set_index("stay_id")
    check("SA1 frame eICU: onset before t0 becomes an event (shock 1, hours -2)", fe.loc[1, "shock"] == 1 and fe.loc[1, "hours_to_shock"] == -2 and fe.loc[1, "keep_primary"])
    on = pd.DataFrame(dict(stay_id=[3], onset=[T("2150-01-01 18:00")]))
    f4 = sc.sa4_frame(m[m.keep_primary], on, "MIMIC-IV").set_index("stay_id")
    check("SA4 frame: onset moved from 15:00 to 18:00 (8 h), stay 4 still no event", f4.loc[3, "hours_to_shock"] == 8 and f4.loc[4, "shock"] == 0)
    on_e = pd.DataFrame(dict(stay_id=[2], onset=[9]))
    f4e = sc.sa4_frame(e[e.keep_primary], on_e, "eICU-CRD").set_index("stay_id")
    check("SA4 frame eICU: onset hour 9 -> 4 h after t0", f4e.loc[2, "hours_to_shock"] == 4 and f4e.loc[2, "shock"] == 1)


# ---------------------------------------------------------------------------------------------------- 3. eMAR loader
def test_emar(root):
    pr = os.path.join(root, "presc.csv.gz"); em = os.path.join(root, "emar.csv.gz")
    pd.DataFrame(dict(hadm_id=[1, 1, 2, 3], pharmacy_id=[11, 12, 21, 31], starttime=[T("2150-01-01 08:00")] * 4,
                      stoptime=[T("2150-01-02")] * 4, drug=["Vancomycin", "Vancomycin", "Heparin", "Ciprofloxacin"],
                      route=["IV", "OU", "IV", "IV"])).to_csv(pr, index=False, compression="gzip")
    pd.DataFrame(dict(subject_id=1, hadm_id=[1, 1, 1, 2, 3, 3, 4], pharmacy_id=[11, 11, 12, 21, 31, 31, 41],
                      charttime=[T("2150-01-01 09:00"), T("2150-01-01 21:00"), T("2150-01-01 09:30"), T("2150-01-01 10:00"),
                                 T("2150-01-01 11:00"), T("2150-01-01 12:00"), T("2150-01-01 13:00")],
                      event_txt=["Administered", "Not Given", "Administered", "Administered", "Not Given", "Delayed Administered", "Administered"])
                 ).to_csv(em, index=False, compression="gzip")
    con = duckdb.connect(); rc.load_emar_abx(con, em, pr)
    a = con.execute("SELECT * FROM abx_raw ORDER BY hadm_id, abx_time").df()
    check("eMAR: only antibiotic orders passing the route filter, only doses given",
          a.values.tolist() == [[1, T("2150-01-01 09:00")], [3, T("2150-01-01 12:00")]], a)
    check("eMAR era = admissions with any eMAR row", sorted(con.execute("SELECT hadm_id FROM emar_hadm").df().hadm_id) == [1, 2, 3, 4])


# ---------------------------------------------------------------------------------------------------- 4. end to end
def e2e(root):
    import test_rt_cohort_e2e as e2
    base, out, esrc = e2.build(root)
    P = lambda folder, name: os.path.join(base, folder, f"{name}.csv", f"{name}.csv.gz")
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_cohort.py"), "--out", out, "--mimic_base", base, "--eicu_src", esrc],
                       capture_output=True, text=True)
    check("e2e: primary rt_cohort.py finished", r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:])
    RT = os.path.join(out, "rt_cohort")
    # project files that rt_features_check.py would otherwise provide (subsets of the raw tables, static predictors)
    con = duckdb.connect()
    con.execute(f"COPY (SELECT stay_id, charttime, itemid, valuenum FROM read_csv('{P('ICU','chartevents')}', header=true)) TO '{out}/chart_sub.parquet' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT subject_id, hadm_id, charttime, itemid, valuenum FROM read_csv('{P('Hosp','labevents')}', header=true)) TO '{out}/lab_sub.parquet' (FORMAT PARQUET)")
    pd.DataFrame(dict(stay_id=[1, 2, 3, 4], t=[10] * 4, heartrate=80.0, respiration=18.0, sao2=97.0, temperature=37.0,
                      systemicsystolic=np.nan, systemicdiastolic=np.nan, systemicmean=np.nan)).to_parquet(f"{out}/eicu_vitalp_sub.parquet", index=False)
    pd.DataFrame(dict(stay_id=[1], t=[10], noninvasivesystolic=120.0, noninvasivediastolic=70.0, noninvasivemean=85.0)).to_parquet(f"{out}/eicu_vitala_sub.parquet", index=False)
    pd.DataFrame(dict(stay_id=[1], t=[10], labname=["lactate"], v=[1.0])).to_parquet(f"{out}/eicu_lab_sub.parquet", index=False)
    m = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet"); e = pd.read_parquet(f"{RT}/cohort_rt_eicu.parquet")
    pd.DataFrame(dict(stay_id=m.stay_id, age=60.0, male=1, anchor_year_group="2011 - 2013")).to_parquet(f"{RT}/static_rt_mimic.parquet", index=False)
    pd.DataFrame(dict(stay_id=e.stay_id, age=60.0, male=1, hospitalid=7, outoffset=5000)).to_parquet(f"{RT}/static_rt_eicu.parquet", index=False)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "sensitivity_cohorts.py"), "--out", out, "--eicu_src", esrc],
                       capture_output=True, text=True)
    print(r.stdout[-2500:]); print(r.stderr[-1500:])
    check("e2e: sensitivity_cohorts.py finished", r.returncode == 0)
    check("e2e: primary onset reproduced (0 differences)", "differences MIMIC-IV 0, eICU-CRD 0" in r.stdout)
    check("e2e: eICU-CRD RT cohort reproduced from raw tables before SA3", "raw tables: differences 0" in r.stdout)
    for f in ["cohort_rt_mimic_SA1", "cohort_rt_eicu_SA1", "cohort_rt_mimic_SA4", "cohort_rt_eicu_SA4", "cohort_rt_eicu_SA3"]:
        check(f"e2e: {f}.parquet written", os.path.exists(f"{RT}/{f}.parquet"))
    s1 = pd.read_parquet(f"{RT}/cohort_rt_mimic_SA1.parquet").set_index("stay_id")
    check("e2e SA1: stay 9 (vasopressor and lactate before t0) is excluded under SA1 too", 9 in s1.index and not s1.loc[9, "keep_primary"])
    s3 = pd.read_parquet(f"{RT}/cohort_rt_eicu_SA3.parquet").set_index("stay_id")
    check("e2e SA3: stay 2 (infection only from the diagnosis route) leaves the eICU cohort", 2 not in s3.index, s3.index.tolist())
    check("e2e SA3: stays 1 and 3 (antibiotic + culture) stay", {1, 3} <= set(s3.index))
    check("e2e: sa_flow.csv and SA9 status written", os.path.exists(f"{RT}/sa_flow.csv") and "SA9" in r.stdout)
    # a corrupted shock label must stop the script
    bad = m.copy(); i = bad.index[bad.shock_time.notna()][0]; bad.loc[i, "shock_time"] += pd.Timedelta(hours=1)
    bad.to_parquet(f"{RT}/cohort_rt_mimic.parquet", index=False)
    r2 = subprocess.run([sys.executable, os.path.join(SCRIPTS, "sensitivity_cohorts.py"), "--out", out, "--skip_sa3"], capture_output=True, text=True)
    check("e2e: a label that the hourly table does not support stops the script", r2.returncode != 0 and "STOP" in r2.stdout + r2.stderr)
    m.to_parquet(f"{RT}/cohort_rt_mimic.parquet", index=False)

    # ------------------------------------------------ SA2: prescriptions need pharmacy_id; eMAR with administrations 1 h later
    pr = pd.read_csv(P("Hosp", "prescriptions"), parse_dates=["starttime", "stoptime"])
    pr["pharmacy_id"] = np.arange(1, len(pr) + 1)
    pr.to_csv(P("Hosp", "prescriptions"), index=False, compression="gzip")
    em = pr[["hadm_id", "pharmacy_id", "starttime"]].rename(columns={"starttime": "charttime"}).assign(subject_id=1, event_txt="Administered")
    em["charttime"] = em.charttime + pd.Timedelta(hours=1)
    em = em[em.hadm_id != 50]                                 # admission 50 is before the eMAR era -> leaves the SA2 cohort
    em.to_csv(os.path.join(root, "emar.csv.gz"), index=False, compression="gzip")
    # MetaVision: vasopressors (category 01-Drips) and one ICU antibiotic dose for stay 9 at 10:15, before its 10:20 culture
    ie = pd.read_csv(P("ICU", "inputevents"), parse_dates=["starttime", "endtime"]).assign(ordercategoryname="01-Drips", statusdescription="FinishedRunning")
    ie = pd.concat([ie, pd.DataFrame([dict(stay_id=9, starttime=T("2150-09-01 10:15"), endtime=T("2150-09-01 10:16"), itemid=225798, rate=np.nan,
                                           rateuom=None, amount=1.0, ordercategoryname="08-Antibiotics (IV)", statusdescription="FinishedRunning")])])
    ie["hadm_id"] = ie.stay_id * 10
    ie.to_csv(P("ICU", "inputevents"), index=False, compression="gzip")
    def sa2(source):
        return subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_cohort.py"), "--out", out, "--mimic_base", base, "--eicu_src", esrc,
                               "--variant", "SA2", "--emar", os.path.join(root, "emar.csv.gz"), "--sa2_source", source], capture_output=True, text=True)
    r = sa2("emar")
    check("e2e SA2 (eMAR only): finished", r.returncode == 0, r.stdout[-800:] + r.stderr[-800:])
    s2e = pd.read_parquet(os.path.join(out, "rt_cohort_SA2", "cohort_rt_mimic.parquet")).set_index("stay_id")
    r = sa2("emar+icu")
    print(r.stdout[-2500:]); print(r.stderr[-1500:])
    check("e2e SA2: rt_cohort.py --variant SA2 finished", r.returncode == 0)
    R2 = os.path.join(out, "rt_cohort_SA2")
    s2 = pd.read_parquet(f"{R2}/cohort_rt_mimic.parquet").set_index("stay_id")
    p0 = m.set_index("stay_id")
    check("e2e SA2: admission 50 (no eMAR) is not in the SA2 cohort", 5 not in s2.index)
    check("e2e SA2: stay 1 t0 unchanged (culture is the later event; 14:00)", s2.loc[1, "index_time"] == p0.loc[1, "index_time"], (s2.loc[1, "index_time"], p0.loc[1, "index_time"]))
    check("e2e SA2 eMAR only: stay 9 t0 moves 1 h later (antibiotic given 11:10, after the 10:20 culture)",
          s2e.loc[9, "index_time"] == p0.loc[9, "index_time"] + pd.Timedelta(hours=1), (s2e.loc[9, "index_time"], p0.loc[9, "index_time"]))
    check("e2e SA2 eMAR + ICU: the 10:15 MetaVision dose restores stay 9 t0 (10:00)",
          s2.loc[9, "index_time"] == p0.loc[9, "index_time"], (s2.loc[9, "index_time"], p0.loc[9, "index_time"]))
    check("e2e SA2: MetaVision admissions counted in the flow", "in MetaVision 1" in r.stdout, r.stdout[-600:])
    check("e2e SA2: emar_hadm.parquet and the primary-run outputs untouched",
          os.path.exists(f"{R2}/emar_hadm.parquet") and pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet").equals(m))
    pt = pd.read_csv(P("Hosp", "patients")).assign(gender="M", anchor_year_group="2011 - 2013")   # columns the cohort fixture omits
    pt.to_csv(P("Hosp", "patients"), index=False, compression="gzip")
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "rt_features_check.py"), "--out", out, "--mimic_root", base, "--eicu_src", esrc,
                        "--variant", "SA2"], capture_output=True, text=True)
    print(r.stdout[-1500:]); print(r.stderr[-1500:])
    check("e2e SA2: rt_features_check.py --variant SA2 finished", r.returncode == 0)
    for cohort in pc.COHORTS:
        try:
            mm, ee, extra, note = pc.load_cohort(out, cohort)
            ok = len(mm) > 0 and len(ee) > 0 and mm.age.notna().all()
            if cohort == "SA2ref": ok = ok and set(mm.hadm_id) <= set(pd.read_parquet(f"{R2}/emar_hadm.parquet").hadm_id) and 50 not in set(mm.hadm_id)
            check(f"load_cohort('{cohort}'): {note}", ok)
        except SystemExit as ex:
            check(f"load_cohort('{cohort}')", False, ex)
    con = pc.newcon(); pc.load_sources(con, out, RT, (R2,))
    check("load_sources with the SA2 folder registers all tables", con.execute("SELECT COUNT(*) FROM sofa").fetchone()[0] > 0)

    # ------------------------------------------------ concordance with mimic-code (synthetic mimic-code tables with known differences)
    MC = os.path.join(out, "mimic_code"); os.makedirs(MC)
    pc.load_sources(con, out, RT)
    con.register("ids", m[["stay_id"]])
    so = con.execute("SELECT * FROM sofa WHERE stay_id IN (SELECT stay_id FROM ids)").df()
    mc = pd.DataFrame(dict(stay_id=so.stay_id, hr=0, starttime=so.hr, endtime=so.hr + pd.Timedelta(hours=1),
                           respiration_24hours=so.s_resp, coagulation_24hours=so.s_coag, liver_24hours=so.s_liver,
                           cardiovascular_24hours=so.s_cv, cns_24hours=so.s_cns + 1, renal_24hours=so.s_renal, sofa_24hours=so.sofa))
    mc.to_parquet(f"{MC}/sofa.parquet", index=False)
    s3 = m[["stay_id", "si_time"]].rename(columns={"si_time": "suspected_infection_time"})
    s3["suspected_infection_time"] += pd.Timedelta(hours=2); s3["subject_id"] = 0; s3["sepsis3"] = True
    pd.concat([s3, pd.DataFrame(dict(stay_id=[4], suspected_infection_time=[T("2150-04-01 10:30")], subject_id=[4], sepsis3=[True]))]
              ).to_parquet(f"{MC}/sepsis3.parquet", index=False)
    va = pd.read_csv(P("ICU", "inputevents"), parse_dates=["starttime", "endtime"])
    pd.DataFrame(dict(stay_id=va.stay_id, starttime=va.starttime, endtime=va.endtime, norepinephrine=va.rate, epinephrine=np.nan,
                      dopamine=np.nan, phenylephrine=np.nan, vasopressin=np.nan, dobutamine=np.nan, milrinone=np.nan)
                 ).to_parquet(f"{MC}/vasoactive_agent.parquet", index=False)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "concordance_mimic_code.py"), "--out", out, "--mimic_root", base, "--sofa_auroc"],
                       capture_output=True, text=True)
    print(r.stdout[-3000:]); print(r.stderr[-1500:])
    check("concordance: script finished", r.returncode == 0)
    cs = pd.read_csv(f"{out}/concordance/concordance_summary.csv") if r.returncode == 0 else pd.DataFrame(columns=["block", "measure", "value"])
    g = lambda b, mm: cs[(cs.block.str.startswith(b)) & (cs.measure == mm)].value.iloc[0] if len(cs[(cs.block.str.startswith(b)) & (cs.measure == mm)]) else None
    check("concordance: admission 40 (stay 4) is a mimic-code-only member", str(g("1", "mimic_code_only")) == "1", g("1", "mimic_code_only"))
    check("concordance: suspected-infection time differs by exactly 2 h", float(g("2", "median_abs_h")) == 2.0, g("2", "median_abs_h"))
    check("concordance: identical SOFA total -> exact match 1.0", float(g("3", "sofa exact match")) == 1.0, g("3", "sofa exact match"))
    check("concordance: shifted CNS component -> exact 0 and named below 90%", float(g("3", "s_cns exact match")) == 0.0 and
          g("3", "components with exact agreement below 90%") == "s_cns", (g("3", "s_cns exact match"), g("3", "components with exact agreement below 90%")))
    check("concordance: vasopressor hours from the same infusions agree exactly", float(g("4", "agreement")) == 1.0, g("4", "agreement"))
    check("concordance: alignments -1, 0, +1 written", set(pd.read_csv(f"{out}/concordance/concordance_sofa_components.csv").alignment_h) == {-1, 0, 1}
          if r.returncode == 0 else False)
    st = pd.read_parquet(f"{RT}/static_rt_mimic.parquet"); st["anchor_year_group"] = "2017 - 2019"; st.to_parquet(f"{RT}/static_rt_mimic.parquet", index=False)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "concordance_mimic_code.py"), "--out", out, "--mimic_root", base, "--sofa_auroc"],
                       capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("5.")]
    check("concordance part 5: test-set stays matched to both SOFA scores; the named component's replacement is evaluated",
          r.returncode == 0 and line and not line[0].startswith("5. SOFA AUROC, H = 6 h, MIMIC-IV temporal test: 0 of")
          and "s_cns replaced by cns_24hours" in r.stdout, (line, r.stderr[-800:]))


def main():
    test_rule(); test_frames()
    root = tempfile.mkdtemp()
    try:
        test_emar(root)
        e2e(os.path.join(root, "p"))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'ALL SENSITIVITY TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
