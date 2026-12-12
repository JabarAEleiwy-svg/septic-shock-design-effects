#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rt_features_check.py -- data preparation and builder self-check for Studies 1 and 2 (OSF https://osf.io/rbkyv).
Run once after rt_cohort.py.  Uses no outcome label and fits no model (permitted before the code freeze, Section 12).

1. Vital-sign and laboratory subsets for RT stays that v1.3.3 never extracted (the stays of sofa_hourly_rt_extra.parquet),
   with the item lists and time limits of notebook cell 21  ->  chart_sub_rt_extra.parquet, lab_sub_rt_extra.parquet.
2. Self-check: the per-row builders of prereg_common.py, with window end = v1.3.3 index + 1 h, must reproduce
   features_mimic.parquet and features_eicu.parquet (tolerances of ladder_analysis.selfcheck).  STOP otherwise.
3. Static predictors for the RT cohorts (age, male; anchor-year group; eICU hospital and discharge offset), checked against
   the v1.3.3 feature files on the stays they share  ->  static_rt_mimic.parquet, static_rt_eicu.parquet.
Usage in Colab:  !cd /content/repo && python scripts/rt_features_check.py
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
ap.add_argument("--mimic_root", default="/content/mimic")
ap.add_argument("--eicu_src", default="/content/eicu/eicu-collaborative-research-database-2.0/eicu-collaborative-research-database-2.0")
ap.add_argument("--variant", default="primary", choices=["primary", "SA2"],
                help="SA2: subsets and static predictors for the stays of rt_cohort_SA2/ (after rt_cohort.py --variant SA2)")
a = ap.parse_args()
OUT = a.out; RT0 = os.path.join(OUT, "rt_cohort"); SA2 = a.variant == "SA2"
RT = os.path.join(OUT, "rt_cohort_SA2") if SA2 else RT0
if SA2 and not os.path.exists(os.path.join(RT, "cohort_rt_mimic.parquet")):
    sys.exit("STOP: rt_cohort_SA2/cohort_rt_mimic.parquet not found; run rt_cohort.py --variant SA2 first.")
LOG = open(os.path.join(RT, "rt_features_check_log.txt"), "w")
def say(*s):
    m = " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

hits = glob.glob(os.path.join(a.mimic_root, "**", "icustays.csv.gz"), recursive=True)
if len(hits) != 1: sys.exit(f"STOP: expected one icustays.csv.gz under {a.mimic_root}, found {hits}")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
P = lambda folder, name: f"{BASE}/{folder}/{name}.csv/{name}.csv.gz"
say("MIMIC base:", BASE)
con = pc.newcon()

# ------------------------------------------------------------------ 1. subsets for the new stays
extra_path = os.path.join(RT, "sofa_hourly_rt_extra.parquet")
if os.path.exists(os.path.join(RT, "chart_sub_rt_extra.parquet")) and os.path.exists(os.path.join(RT, "lab_sub_rt_extra.parquet")):
    say("1. extension subsets already exist (delete them to rebuild)")
elif os.path.exists(extra_path):
    ids = pd.read_parquet(extra_path, columns=["stay_id"]).stay_id.unique()
    con.execute(f"""CREATE TABLE ext AS SELECT i.stay_id, i.subject_id, i.intime, i.outtime
                    FROM read_csv('{P('ICU','icustays')}', header=true) i WHERE i.stay_id IN ({','.join(map(str, ids))})""")
    chart_items = [220045, 220050, 220179, 220051, 220180, 220052, 220181, 225312, 220210, 220277, 223762, 223761, 220739, 223900, 223901, 223835]
    lab_items = [50912, 50885, 51265, 50813, 51301, 51300, 50821, 50816, 50882, 50971, 50983, 51222, 50820, 50802]
    say(f"1. extracting subsets for {len(ids):,} new stays (chartevents and labevents; 10-30 min)")
    con.execute(f"""COPY (SELECT c.stay_id, c.charttime, c.itemid, c.valuenum
          FROM read_csv('{P('ICU','chartevents')}', header=true, strict_mode=false, ignore_errors=true,
               columns={{'subject_id':'BIGINT','hadm_id':'BIGINT','stay_id':'BIGINT','caregiver_id':'BIGINT','charttime':'TIMESTAMP',
                        'storetime':'TIMESTAMP','itemid':'BIGINT','value':'VARCHAR','valuenum':'DOUBLE','valueuom':'VARCHAR','warning':'BIGINT'}}) c
          JOIN ext k ON k.stay_id = c.stay_id
          WHERE c.itemid IN ({','.join(map(str, chart_items))}) AND c.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime)
        TO '{RT}/chart_sub_rt_extra.parquet' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT l.subject_id, l.hadm_id, l.charttime, l.itemid, l.valuenum
          FROM read_csv('{P('Hosp','labevents')}', header=true, strict_mode=false, ignore_errors=true,
               types={{'charttime':'TIMESTAMP','valuenum':'DOUBLE','itemid':'BIGINT'}}) l
          JOIN ext k ON k.subject_id = l.subject_id
          WHERE l.itemid IN ({','.join(map(str, lab_items))}) AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime)
        TO '{RT}/lab_sub_rt_extra.parquet' (FORMAT PARQUET)""")
    for f in ("chart_sub_rt_extra", "lab_sub_rt_extra"):
        say(f"   {f}: {con.execute(f'SELECT COUNT(*) FROM read_parquet(' + chr(39) + f'{RT}/{f}.parquet' + chr(39) + ')').fetchone()[0]:,} rows")
else:
    say("1. no sofa_hourly_rt_extra.parquet: every RT stay was covered by v1.3.3 (nothing to extract)")

pc.load_sources(con, OUT, RT0, (RT,) if SA2 else ())

if SA2:   # the builders were already checked in the primary run; here only coverage and static predictors of the SA2 stays
    rtm = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet", columns=["stay_id", "keep_primary"])
    have = set(con.execute("SELECT DISTINCT stay_id FROM chart_sub").df().stay_id)
    p0 = pd.read_parquet(f"{RT0}/cohort_rt_mimic.parquet", columns=["stay_id", "keep_primary"])
    c0 = p0[p0.keep_primary].stay_id.isin(have).mean(); c2 = rtm[rtm.keep_primary].stay_id.isin(have).mean()
    say(f"2. SA2 vital-sign coverage: primary stays {c0:.3f}; SA2 stays {c2:.3f}")
    if c2 < c0 - 0.05: sys.exit("STOP: SA2 stays lack vital-sign subsets.")
    st = con.execute(f"""SELECT i.stay_id, p.anchor_age + (year(a.admittime) - p.anchor_year) AS age, (p.gender = 'M')::INT AS male,
                                p.anchor_year_group
                         FROM read_csv('{P('ICU','icustays')}', header=true) i
                         JOIN read_csv('{P('Hosp','admissions')}', header=true) a USING (hadm_id)
                         JOIN read_csv('{P('Hosp','patients')}', header=true) p ON p.subject_id = i.subject_id""").df()
    st = rtm[["stay_id"]].merge(st, on="stay_id", how="left")
    s0 = pd.read_parquet(f"{RT0}/static_rt_mimic.parquet").merge(st, on="stay_id", suffixes=("_p", "_s"))
    bad = int((s0.age_p != s0.age_s).sum() + (s0.male_p != s0.male_s).sum())
    say(f"3. SA2 static predictors: {len(st):,} stays; mismatches with the primary file on shared stays {bad} (must be 0); missing {int(st.age.isna().sum())}")
    if bad or st.age.isna().any(): sys.exit("STOP: SA2 static predictors.")
    st.to_parquet(f"{RT}/static_rt_mimic.parquet", index=False)
    say("DONE (SA2): subsets and static predictors ready; run study1_rt.py / study2_onset.py with --cohort SA2 and --cohort SA2ref.")
    sys.exit(0)

# ------------------------------------------------------------------ 2. builder self-check against the v1.3.3 feature files
fm = pd.read_parquet(f"{OUT}/features_mimic.parquet"); fe = pd.read_parquet(f"{OUT}/features_eicu.parquet")
DROP = ["stay_id", "subject_id", "hadm_id", "anchor_year_group", "race", "gender", "shock", "hours_to_shock"]
FEATS = [c for c in fm.columns if c not in DROP]
say(f"2. {len(FEATS)} predictors in features_mimic.parquet")
icu_ids = con.execute(f"SELECT stay_id, subject_id, intime FROM read_csv('{P('ICU','icustays')}', header=true)").df()
cm = pd.read_parquet(f"{OUT}/cohort_final_mimic.parquet", columns=["stay_id", "index_time"]).merge(icu_ids, on="stay_id", how="left")
w = cm.assign(rid=lambda d: d.stay_id, wend=lambda d: d.index_time + pd.Timedelta(hours=1))
new_m = pc.features_mimic(con, w).rename(columns={"rid": "stay_id"})
we = fe[["stay_id", "hours_icu_to_pred"]].assign(rid=lambda d: d.stay_id, wend_hr=lambda d: d.hours_icu_to_pred)
new_e = pc.features_eicu(con, we).rename(columns={"rid": "stay_id"})

def selfcheck(tag, new, old, cols):
    new, old = pc.clean(new), pc.clean(old)
    m = old[["stay_id"] + cols].merge(new[["stay_id"] + cols], on="stay_id", suffixes=("_old", "_new"))
    bad = []
    for c in cols:
        x, y = m[c + "_old"].astype(float), m[c + "_new"].astype(float)
        eq = (x.isna() & y.isna()) | ((x - y).abs() <= 1e-6 + 1e-6 * x.abs())
        frac = 1 - eq.mean(); tol = 0.02 if c.endswith("_last") else 5e-4
        if frac > tol: bad.append((c, round(float(frac), 4)))
    if len(m) < 0.999 * len(old): bad.append(("row coverage", round(len(m) / len(old), 4)))
    say(f"   [{tag}] {len(m):,} of {len(old):,} stays compared; columns outside tolerance: {bad if bad else 'none'}")
    if bad: sys.exit(f"STOP: the per-row builder does not reproduce {tag}. Do not run Study 1 or Study 2.")

cols_m = [c for c in FEATS if c in new_m.columns]; cols_e = [c for c in FEATS if c in new_e.columns]
missing = sorted(set(FEATS) - set(cols_m) - {"age", "male"})
if missing: sys.exit(f"STOP: builder output lacks predictors {missing}")
selfcheck("features_mimic.parquet", new_m, fm, cols_m)
selfcheck("features_eicu.parquet", new_e, fe, cols_e)
say("2. builder self-check PASSED in both databases")

# ------------------------------------------------------------------ 3. static predictors for the RT cohorts
rtm = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet", columns=["stay_id", "subject_id", "hadm_id", "keep_primary"])
st_m = con.execute(f"""SELECT i.stay_id, p.anchor_age + (year(a.admittime) - p.anchor_year) AS age, (p.gender = 'M')::INT AS male,
                              p.anchor_year_group
                       FROM read_csv('{P('ICU','icustays')}', header=true) i
                       JOIN read_csv('{P('Hosp','admissions')}', header=true) a USING (hadm_id)
                       JOIN read_csv('{P('Hosp','patients')}', header=true) p ON p.subject_id = i.subject_id""").df()
st_m = rtm[["stay_id"]].merge(st_m, on="stay_id", how="left")
chk = fm[["stay_id", "age", "male", "anchor_year_group"]].merge(st_m, on="stay_id", suffixes=("_v133", "_rt"))
bad = int((chk.age_v133 != chk.age_rt).sum() + (chk.male_v133 != chk.male_rt).sum() + (chk.anchor_year_group_v133 != chk.anchor_year_group_rt).sum())
say(f"3. MIMIC-IV static predictors: {len(chk):,} shared stays compared; mismatches {bad} (must be 0); RT stays without static data {int(st_m.age.isna().sum())}")
if bad or st_m.age.isna().any(): sys.exit("STOP: static predictors do not match the v1.3.3 definition.")
st_m.to_parquet(f"{RT}/static_rt_mimic.parquet", index=False)

opts = "header=true, strict_mode=false, ignore_errors=true"
st_e = con.execute(f"""SELECT patientunitstayid AS stay_id, CASE WHEN age LIKE '>%' THEN 90 ELSE TRY_CAST(age AS DOUBLE) END AS age,
                              (gender = 'Male')::INT AS male, hospitalid, unitdischargeoffset AS outoffset
                       FROM read_csv('{a.eicu_src}/patient.csv.gz', {opts}, types={{'age':'VARCHAR'}})""").df()
rte = pd.read_parquet(f"{RT}/cohort_rt_eicu.parquet", columns=["stay_id"])
st_e = rte.merge(st_e, on="stay_id", how="left")
chk = fe[["stay_id", "age", "male"]].merge(st_e, on="stay_id", suffixes=("_v133", "_rt"))
bad = int(((chk.age_v133 != chk.age_rt) & ~(chk.age_v133.isna() & chk.age_rt.isna())).sum() + (chk.male_v133 != chk.male_rt).sum())
say(f"3. eICU-CRD static predictors: {len(chk):,} shared stays compared; mismatches {bad} (must be 0)")
if bad: sys.exit("STOP: eICU static predictors do not match the v1.3.3 definition.")
st_e.to_parquet(f"{RT}/static_rt_eicu.parquet", index=False)
say("DONE: subsets, builder self-check and static predictors ready for Studies 1 and 2.")
