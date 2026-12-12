#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rt_cohort.py
============
Real-time (RT) cohort for the pre-registered Studies 1 and 2 (OSF registration https://osf.io/rbkyv; protocol Section 4).

The RT cohort keeps every eligibility rule of release v1.3.3, but places each stay's index hour t0 at the FIRST hour by
which all rules are met using only information charted by then.  Stays whose infection is confirmed later are not
dropped: their t0 moves later.  The prediction time is t0 + 1 h.

MIMIC-IV (protocol Section 4, "MIMIC-IV rules" and "Records without a recorded time")
  antibiotic   prescriptions.starttime (v1.3.3 drug/route filters).  If the midnight audit flags it (ratio > 3), orders at
               exactly 00:00:00 are treated as date-only: known at 23:59:59 of that date.
  culture      ONE row per specimen (micro_specimen_id): earliest non-missing charttime among its rows.  A specimen is
               date-only only if none of its rows has a time: def time 00:00:00 (as v1.3.3), known time 23:59:59.
               If the culture midnight audit flags it, timed specimens at exactly 00:00:00 are treated the same way.
  pair p       antibiotic then culture within 72 h, or culture then antibiotic within 24 h (same admission);
               def(p) = earlier event (v1.3.3), known(p) = later of the two KNOWN times.
  window       def(p) in [ICU admission - 48 h, ICU admission + 24 h]   (v1.3.3)
  SOFA         s(p) = first hour in [hour(def) - 48 h, hour(def) + 24 h] with hourly SOFA >= 2 (pair dropped if none)
  E(p)         max(hour(known(p)), s(p), hour(ICU admission));   t0 = min over the stay's pairs
  keep         t0 + 1 h < ICU discharge  and  t0 + 1 h < ICU admission + 168 h
  primary      stays whose labelled shock onset (v1.3.3 rule, lactate +/- 6 h) is at or before t0 are excluded and counted
eICU-CRD (protocol Section 4, "eICU-CRD rules")
  suspected-infection time = first antibiotic in [-48 h, +24 h] (v1.3.3; no pairing rule in eICU-CRD)
  known time   = max(first antibiotic, earliest culture in [-48 h, +24 h] or sepsis diagnosis at <= +24 h)
  SOFA         first hour in [si_hr - 48, si_hr + 24] with SOFA >= 2 (v1.3.3);  t0 = max(hour(known), SOFA hour, 0)
  hours        floor(offset / 60), as v1.3.3 (a negative offset falls in a negative hour)

Continuity check (run first; the script STOPS if it fails): the same raw tables processed with the v1.3.3 rules must
reproduce the v1.3.3 cohort exactly (stays and index time) -- cohort_final_mimic.parquet and features_eicu.parquet.
SOFA extension: v1.3.3 built hourly SOFA only for its own cohort.  RT candidates without hourly SOFA get it from a port of
the notebook SQL; the port must first reproduce sofa_hourly.parquet exactly on a sample of existing stays.

Inputs  --out        project folder (sofa_hourly.parquet, cohort_final_mimic.parquet, features_eicu.parquet,
                     sofa_hourly_eicu.parquet, cohort_eicu.parquet)
        --mimic_base MIMIC-IV folder with the notebook layout <base>/<Hosp|ICU>/<table>.csv/<table>.csv.gz
        --prescriptions, --microbiology   paths of those two tables if they are stored elsewhere (as in the notebook)
        --eicu_src   eICU-CRD folder with <table>.csv.gz
Outputs (in --out/rt_cohort)
        PRIVATE (patient level, never upload): cohort_rt_mimic.parquet, cohort_rt_eicu.parquet, sofa_hourly_rt_extra.parquet
        AGGREGATED (safe to share): rt_flow.csv, rt_overlap.csv, rt_index_shift.csv, rt_timestamp_audit.csv,
                     rt_dateonly.csv, rt_log.txt
No model is fitted here.  Under the protocol this script may be run on real data before the code freeze: it produces
cohort counts only (protocol Section 12, permitted dry run).
"""
import argparse, os, sys
import numpy as np, pandas as pd
import duckdb

ABX_RX = ("cillin|cef|penem|floxacin|mycin|cycline|vancomycin|azithro|metronidazole|sulfameth|trimethoprim|linezolid|"
          "daptomycin|aztreonam|colistin|polymyxin|gentamicin|tobramycin|amikacin|tazobactam|clavulan|sulbactam|"
          "rifampin|tigecycline")
ABX_NOT = "bleomycin|mitomycin|dactinomycin|rapamycin"
MIDNIGHT_RATIO_LIMIT = 3.0          # protocol Section 4, records without a recorded time, rule 4


# =====================================================================================================================
# 1. Pure SQL rules.  Each function reads tables already present in `con` and creates its output table.
#    They are exercised on hand-made tables by tests/test_rt_cohort.py.
# =====================================================================================================================
def midnight_ratio(con, table, col):
    """Share of whole-hour timestamps at 00:00:00 divided by the mean share at the other 23 whole hours.
    Returns (ratio, n_at_midnight, n_other_whole_hours)."""
    n0, nx = con.execute(f"""
        SELECT COUNT(*) FILTER (WHERE hour({col}) = 0), COUNT(*) FILTER (WHERE hour({col}) <> 0)
        FROM {table} WHERE {col} IS NOT NULL AND minute({col}) = 0 AND second({col}) = 0""").fetchone()
    ratio = (n0 / (nx / 23.0)) if nx else (np.inf if n0 else np.nan)
    return float(ratio), int(n0), int(nx)


def mimic_abx(con, midnight_dateonly):
    """abx_raw(hadm_id, abx_time) -> abx(hadm_id, abx_time, abx_known)"""
    known = ("CASE WHEN abx_time = CAST(CAST(abx_time AS DATE) AS TIMESTAMP) "
             "THEN CAST(CAST(abx_time AS DATE) AS TIMESTAMP) + INTERVAL 86399 SECOND ELSE abx_time END") if midnight_dateonly else "abx_time"
    con.execute(f"CREATE OR REPLACE TABLE abx AS SELECT hadm_id, abx_time, {known} AS abx_known FROM abx_raw")


def mimic_cx(con, midnight_dateonly):
    """micro_raw(hadm_id, micro_specimen_id, charttime, chartdate) -> cx(hadm_id, micro_specimen_id, date_only, mixed,
    cx_time, cx_known): one row per specimen (protocol rule 1-2)."""
    mid = ("t_first = CAST(CAST(t_first AS DATE) AS TIMESTAMP)") if midnight_dateonly else "FALSE"
    con.execute(f"""
    CREATE OR REPLACE TABLE cx AS
    WITH s AS (
      SELECT hadm_id, micro_specimen_id,
             MIN(charttime)                        AS t_first,
             MIN(CAST(chartdate AS DATE))          AS d_first,
             COUNT(*) FILTER (WHERE charttime IS NULL) > 0 AND COUNT(charttime) > 0 AS mixed
      FROM micro_raw WHERE hadm_id IS NOT NULL
      GROUP BY hadm_id, micro_specimen_id)
    SELECT hadm_id, micro_specimen_id, mixed,
           (t_first IS NULL) OR ({mid})                                                   AS date_only,
           CASE WHEN t_first IS NULL THEN CAST(d_first AS TIMESTAMP) ELSE t_first END      AS cx_time,
           CASE WHEN t_first IS NULL THEN CAST(d_first AS TIMESTAMP) + INTERVAL 86399 SECOND
                WHEN {mid} THEN CAST(CAST(t_first AS DATE) AS TIMESTAMP) + INTERVAL 86399 SECOND
                ELSE t_first END                                                           AS cx_known
    FROM s""")


def mimic_pairs(con):
    """abx, cx -> pairs(hadm_id, def_time, known_time, date_only)"""
    con.execute("""
    CREATE OR REPLACE TABLE pairs AS
    SELECT * FROM (
      SELECT a.hadm_id,
        CASE WHEN a.abx_time <= c.cx_time AND c.cx_time <= a.abx_time + INTERVAL 72 HOUR THEN a.abx_time
             WHEN c.cx_time  <  a.abx_time AND a.abx_time <= c.cx_time + INTERVAL 24 HOUR THEN c.cx_time END AS def_time,
        GREATEST(a.abx_known, c.cx_known) AS known_time,
        (c.cx_known > a.abx_known AND c.date_only) OR (a.abx_known > c.cx_known AND a.abx_known <> a.abx_time) AS known_from_dateonly
      FROM abx a JOIN cx c USING (hadm_id)) WHERE def_time IS NOT NULL""")


def mimic_rt(con):
    """icu_all(stay_id, subject_id, hadm_id, intime, outtime), pairs, sofa(stay_id, hr, sofa) ->
    stays (first ICU stay of each admission among those with a qualifying pair in the infection window; v1.3.3 applies
    the window first and the first-stay rule second) and rt_index(stay_id, t0, def_time, known_time, sofa2_time, ...)."""
    con.execute("""
    CREATE OR REPLACE TABLE stays AS
    SELECT * FROM icu_all i
    WHERE EXISTS (SELECT 1 FROM pairs p WHERE p.hadm_id = i.hadm_id
                  AND p.def_time BETWEEN i.intime - INTERVAL 48 HOUR AND i.intime + INTERVAL 24 HOUR)
    QUALIFY row_number() OVER (PARTITION BY hadm_id ORDER BY intime) = 1""")
    con.execute("""
    CREATE OR REPLACE TABLE rt_pairs AS
    SELECT i.stay_id, i.intime, i.outtime, p.def_time, p.known_time, p.known_from_dateonly,
           (SELECT MIN(s.hr) FROM sofa s WHERE s.stay_id = i.stay_id AND s.sofa >= 2
              AND s.hr BETWEEN date_trunc('hour', p.def_time) - INTERVAL 48 HOUR
                           AND date_trunc('hour', p.def_time) + INTERVAL 24 HOUR) AS sofa2_time
    FROM stays i JOIN pairs p USING (hadm_id)
    WHERE p.def_time BETWEEN i.intime - INTERVAL 48 HOUR AND i.intime + INTERVAL 24 HOUR""")
    # GREATEST ignores NULLs, so a pair that never reaches SOFA >= 2 must be removed explicitly
    con.execute("""
    CREATE OR REPLACE TABLE rt_index AS
    SELECT stay_id, arg_min(t0_p, (t0_p, def_time)) AS t0, arg_min(def_time, (t0_p, def_time)) AS def_time,
           arg_min(known_time, (t0_p, def_time)) AS known_time, arg_min(sofa2_time, (t0_p, def_time)) AS sofa2_time,
           arg_min(known_from_dateonly, (t0_p, def_time)) AS known_from_dateonly
    FROM (SELECT *, GREATEST(date_trunc('hour', known_time), sofa2_time, date_trunc('hour', intime)) AS t0_p
          FROM rt_pairs WHERE sofa2_time IS NOT NULL)
    GROUP BY stay_id""")


def mimic_shock(con):
    """sofa(stay_id, hr, lactate, any_pressor) -> shock(stay_id, shock_time); v1.3.3 rule (notebook cell 24)"""
    con.execute("""
    CREATE OR REPLACE TABLE shock AS
    SELECT stay_id, MIN(hr) AS shock_time FROM (
      SELECT stay_id, hr, any_pressor,
             MAX(lactate) OVER (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS lac_win
      FROM sofa) WHERE any_pressor = 1 AND lac_win > 2 GROUP BY stay_id""")


def mimic_rt_final(con):
    """rt_index, stays, shock -> rt_final with exclusion flags (primary cohort = keep_primary)"""
    con.execute("""
    CREATE OR REPLACE TABLE rt_final AS
    SELECT i.*, s.subject_id, s.hadm_id, s.intime, s.outtime, k.shock_time,
           (i.t0 + INTERVAL 1 HOUR < s.outtime) AND (i.t0 + INTERVAL 1 HOUR < s.intime + INTERVAL 168 HOUR) AS in_icu_at_pred,
           (k.shock_time IS NOT NULL AND k.shock_time <= i.t0) AS shock_at_or_before_t0
    FROM rt_index i JOIN stays s USING (stay_id) LEFT JOIN shock k USING (stay_id)""")
    con.execute("""
    ALTER TABLE rt_final ADD COLUMN keep_primary BOOLEAN;
    UPDATE rt_final SET keep_primary = in_icu_at_pred AND NOT shock_at_or_before_t0""")


def mimic_legacy(con):
    """v1.3.3 rules (notebook cells 16, 19, 23-24 and the corrected index of cell 29) on abx_raw, micro_raw, icu_all, sofa,
    shock -> legacy(stay_id, index_time).  Used only for the continuity check."""
    con.execute("""
    CREATE OR REPLACE TABLE legacy AS
    WITH cx AS (SELECT DISTINCT hadm_id, micro_specimen_id, coalesce(charttime, CAST(chartdate AS TIMESTAMP)) AS cx_time
                FROM micro_raw WHERE hadm_id IS NOT NULL),
    susp AS (
      SELECT hadm_id, MIN(si_time) AS si_time FROM (
        SELECT a.hadm_id,
          CASE WHEN a.abx_time <= c.cx_time AND c.cx_time <= a.abx_time + INTERVAL 72 HOUR THEN a.abx_time
               WHEN c.cx_time  <  a.abx_time AND a.abx_time <= c.cx_time + INTERVAL 24 HOUR THEN c.cx_time END AS si_time
        FROM abx_raw a JOIN cx c USING (hadm_id)) WHERE si_time IS NOT NULL GROUP BY hadm_id),
    coh AS (SELECT s.*, x.si_time FROM icu_all s JOIN susp x USING (hadm_id)
            WHERE x.si_time BETWEEN s.intime - INTERVAL 48 HOUR AND s.intime + INTERVAL 24 HOUR
            QUALIFY row_number() OVER (PARTITION BY s.hadm_id ORDER BY s.intime) = 1),
    s3 AS (SELECT k.stay_id, k.si_time, k.intime, k.outtime, MIN(f.hr) AS sofa2_time
           FROM coh k JOIN sofa f ON f.stay_id = k.stay_id
            AND f.hr BETWEEN date_trunc('hour', k.si_time) - INTERVAL 48 HOUR AND date_trunc('hour', k.si_time) + INTERVAL 24 HOUR
            AND f.sofa >= 2
           GROUP BY ALL),
    ix AS (SELECT *, GREATEST(date_trunc('hour', si_time), date_trunc('hour', sofa2_time), date_trunc('hour', intime)) AS index_time FROM s3)
    SELECT ix.stay_id, ix.index_time FROM ix LEFT JOIN shock k USING (stay_id)
    WHERE ix.index_time < ix.outtime AND (k.shock_time IS NULL OR k.shock_time > ix.index_time)""")


def eicu_rt(con):
    """e_pat(stay_id, outoffset), e_abx(stay_id, abx_t), e_cx(stay_id, cx_t), e_dx(stay_id, dx_t) (windows already applied),
    e_sofa(stay_id, hr, sofa, lactate, any_pressor) -> e_rt(stay_id, si_hr, known_t, sofa2_hr, t0_hr, shock_hr, flags)
    and e_legacy(stay_id, index_hr)."""
    H = lambda c: f"CAST(floor(({c}) / 60.0) AS INTEGER)"
    con.execute(f"""
    CREATE OR REPLACE TABLE e_base AS
    SELECT p.stay_id, p.outoffset, a.si_t,
           (SELECT MIN(cx_t) FROM e_cx c WHERE c.stay_id = p.stay_id) AS cx_first,
           (SELECT MIN(dx_t) FROM e_dx d WHERE d.stay_id = p.stay_id) AS dx_first
    FROM e_pat p JOIN (SELECT stay_id, MIN(abx_t) AS si_t FROM e_abx GROUP BY stay_id) a USING (stay_id)
    WHERE EXISTS (SELECT 1 FROM e_cx c WHERE c.stay_id = p.stay_id) OR EXISTS (SELECT 1 FROM e_dx d WHERE d.stay_id = p.stay_id)""")
    con.execute(f"""
    CREATE OR REPLACE TABLE e_shock AS
    SELECT stay_id, MIN(hr) AS shock_hr FROM (
      SELECT stay_id, hr, any_pressor,
             MAX(lactate) OVER (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS lac_win
      FROM e_sofa) WHERE any_pressor = 1 AND lac_win > 2 GROUP BY stay_id""")
    con.execute(f"""
    CREATE OR REPLACE TABLE e_s3 AS
    SELECT b.*, {H('b.si_t')} AS si_hr,
           (SELECT MIN(s.hr) FROM e_sofa s WHERE s.stay_id = b.stay_id AND s.sofa >= 2
              AND s.hr BETWEEN {H('b.si_t')} - 48 AND {H('b.si_t')} + 24) AS sofa2_hr,
           GREATEST(b.si_t, LEAST(coalesce(b.cx_first, b.dx_first), coalesce(b.dx_first, b.cx_first))) AS known_t
    FROM e_base b""")
    con.execute(f"""
    CREATE OR REPLACE TABLE e_legacy AS
    SELECT s.stay_id, GREATEST(s.si_hr, s.sofa2_hr, 0) AS index_hr
    FROM e_s3 s LEFT JOIN e_shock k USING (stay_id)
    WHERE s.sofa2_hr IS NOT NULL
      AND GREATEST(s.si_hr, s.sofa2_hr, 0) < {H('s.outoffset')}
      AND (k.shock_hr IS NULL OR k.shock_hr > GREATEST(s.si_hr, s.sofa2_hr, 0))""")
    con.execute(f"""
    CREATE OR REPLACE TABLE e_rt AS
    SELECT s.stay_id, s.si_hr, s.known_t, s.sofa2_hr, k.shock_hr,
           GREATEST({H('s.known_t')}, s.sofa2_hr, 0) AS t0_hr,
           (GREATEST({H('s.known_t')}, s.sofa2_hr, 0) + 1) * 60 < s.outoffset
             AND GREATEST({H('s.known_t')}, s.sofa2_hr, 0) + 1 < 168 AS in_icu_at_pred,
           (k.shock_hr IS NOT NULL AND k.shock_hr <= GREATEST({H('s.known_t')}, s.sofa2_hr, 0)) AS shock_at_or_before_t0
    FROM e_s3 s LEFT JOIN e_shock k USING (stay_id)
    WHERE s.sofa2_hr IS NOT NULL""")
    con.execute("ALTER TABLE e_rt ADD COLUMN keep_primary BOOLEAN; UPDATE e_rt SET keep_primary = in_icu_at_pred AND NOT shock_at_or_before_t0")


def sofa_from_subsets(con):
    """Port of notebook cell 23 (MIMIC-IV hourly SOFA).  Needs cohort(stay_id, subject_id, intime, outtime),
    chart_sub(stay_id, charttime, itemid, valuenum), lab_sub(subject_id, charttime, itemid, valuenum),
    vaso_sub(stay_id, starttime, endtime, itemid, rate) -> sofa_new (same columns as sofa_hourly.parquet)."""
    con.execute("""
    CREATE OR REPLACE TABLE grid AS
    SELECT stay_id, unnest(generate_series(date_trunc('hour', intime) - INTERVAL '24 hours',
        LEAST(date_trunc('hour', outtime), date_trunc('hour', intime) + INTERVAL '168 hours'), INTERVAL '1 hour')) AS hr
    FROM cohort""")
    con.execute("""
    CREATE OR REPLACE TABLE h_chart AS
    SELECT stay_id, date_trunc('hour', charttime) AS hr,
      MIN(CASE WHEN itemid IN (220052,225312,220181) THEN valuenum END) AS map_min,
      MIN(CASE WHEN itemid=220739 THEN valuenum END) AS gcs_eye,
      MIN(CASE WHEN itemid=223900 THEN valuenum END) AS gcs_verbal,
      MIN(CASE WHEN itemid=223901 THEN valuenum END) AS gcs_motor,
      MAX(CASE WHEN itemid=223835 THEN CASE WHEN valuenum>1 THEN valuenum/100.0 ELSE valuenum END END) AS fio2_chart
    FROM chart_sub GROUP BY 1,2""")
    con.execute("""
    CREATE OR REPLACE TABLE h_lab AS
    SELECT k.stay_id, date_trunc('hour', l.charttime) AS hr,
      MIN(CASE WHEN l.itemid=50821 THEN l.valuenum END) AS pao2,
      MAX(CASE WHEN l.itemid=50816 THEN l.valuenum END) AS fio2_lab,
      MIN(CASE WHEN l.itemid=51265 THEN l.valuenum END) AS plt,
      MAX(CASE WHEN l.itemid=50885 THEN l.valuenum END) AS bili,
      MAX(CASE WHEN l.itemid=50912 THEN l.valuenum END) AS creat,
      MAX(CASE WHEN l.itemid=50813 THEN l.valuenum END) AS lactate
    FROM lab_sub l JOIN cohort k ON k.subject_id=l.subject_id
     AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime
    GROUP BY 1,2""")
    con.execute("""
    CREATE OR REPLACE TABLE h_vaso AS
    SELECT g.stay_id, g.hr,
      MAX(CASE WHEN v.itemid IN (221906,221289) THEN coalesce(v.rate,1) END) AS ne_epi,
      MAX(CASE WHEN v.itemid=221662 THEN coalesce(v.rate,1) END) AS dopa,
      MAX(CASE WHEN v.itemid IN (222315,221749) THEN 1 END) AS other_p,
      MAX(CASE WHEN v.itemid=221653 THEN 1 END) AS dobu,
      MAX(CASE WHEN v.itemid IN (221906,221289,221662,222315,221749) THEN 1 END) AS any_pressor
    FROM grid g JOIN vaso_sub v ON v.stay_id=g.stay_id
     AND v.starttime < g.hr + INTERVAL '1 hour' AND v.endtime > g.hr
    GROUP BY 1,2""")
    con.execute("""
    CREATE OR REPLACE TABLE sofa_new AS
    WITH a AS (
      SELECT g.stay_id, g.hr, c.map_min, c.gcs_eye + c.gcs_verbal + c.gcs_motor AS gcs,
             l.pao2, l.plt, l.bili, l.creat, l.lactate, coalesce(c.fio2_chart, l.fio2_lab/100.0) AS fio2,
             coalesce(v.ne_epi,0) AS ne_epi, coalesce(v.dopa,0) AS dopa, coalesce(v.other_p,0) AS other_p,
             coalesce(v.dobu,0) AS dobu, coalesce(v.any_pressor,0) AS any_pressor
      FROM grid g LEFT JOIN h_chart c USING (stay_id, hr) LEFT JOIN h_lab l USING (stay_id, hr) LEFT JOIN h_vaso v USING (stay_id, hr)
    ), b AS (
      SELECT *, pao2 / coalesce(last_value(fio2 IGNORE NULLS) OVER
            (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 4 PRECEDING AND CURRENT ROW), 0.21) AS pf
      FROM a
    ), w AS (
      SELECT stay_id, hr, lactate, any_pressor,
        MIN(pf) OVER win AS pf_min, MIN(plt) OVER win AS plt_min, MAX(bili) OVER win AS bili_max, MAX(creat) OVER win AS creat_max,
        MIN(map_min) OVER win AS map24, MIN(gcs) OVER win AS gcs_min, MAX(ne_epi) OVER win AS ne_epi, MAX(dopa) OVER win AS dopa,
        MAX(other_p) OVER win AS other_p, MAX(dobu) OVER win AS dobu
      FROM b WINDOW win AS (PARTITION BY stay_id ORDER BY hr ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
    ), s AS (
      SELECT *,
        CASE WHEN pf_min<100 THEN 4 WHEN pf_min<200 THEN 3 WHEN pf_min<300 THEN 2 WHEN pf_min<400 THEN 1 ELSE 0 END AS s_resp,
        CASE WHEN plt_min<20 THEN 4 WHEN plt_min<50 THEN 3 WHEN plt_min<100 THEN 2 WHEN plt_min<150 THEN 1 ELSE 0 END AS s_coag,
        CASE WHEN bili_max>=12 THEN 4 WHEN bili_max>=6 THEN 3 WHEN bili_max>=2 THEN 2 WHEN bili_max>=1.2 THEN 1 ELSE 0 END AS s_liver,
        CASE WHEN ne_epi>0.1 OR dopa>15 THEN 4 WHEN ne_epi>0 OR dopa>5 OR other_p=1 THEN 3
             WHEN dopa>0 OR dobu=1 THEN 2 WHEN map24<70 THEN 1 ELSE 0 END AS s_cv,
        CASE WHEN gcs_min<6 THEN 4 WHEN gcs_min<=9 THEN 3 WHEN gcs_min<=12 THEN 2 WHEN gcs_min<=14 THEN 1 ELSE 0 END AS s_cns,
        CASE WHEN creat_max>=5 THEN 4 WHEN creat_max>=3.5 THEN 3 WHEN creat_max>=2 THEN 2 WHEN creat_max>=1.2 THEN 1 ELSE 0 END AS s_renal
      FROM w)
    SELECT *, s_resp+s_coag+s_liver+s_cv+s_cns+s_renal AS sofa FROM s""")


# =====================================================================================================================
# 2. Loaders for the real files (paths and filters identical to the notebook)
# =====================================================================================================================
def load_mimic_raw(con, base, presc_path, micro_path):
    P = lambda folder, name: f"{base}/{folder}/{name}.csv/{name}.csv.gz"
    presc_path = presc_path or P("Hosp", "prescriptions"); micro_path = micro_path or P("Hosp", "microbiologyevents")
    con.execute(f"""CREATE OR REPLACE TABLE abx_raw AS SELECT hadm_id, starttime AS abx_time
        FROM read_csv('{presc_path}', header=true, types={{'starttime':'TIMESTAMP','stoptime':'TIMESTAMP'}}, ignore_errors=true)
        WHERE hadm_id IS NOT NULL AND starttime IS NOT NULL AND regexp_matches(lower(drug), '{ABX_RX}')
          AND NOT regexp_matches(lower(drug), '{ABX_NOT}') AND coalesce(route,'') NOT IN ('OU','OS','OD','AU','AS','AD','TP','IH')""")
    con.execute(f"""CREATE OR REPLACE TABLE micro_raw AS SELECT hadm_id, micro_specimen_id, charttime, CAST(chartdate AS DATE) AS chartdate
        FROM read_csv('{micro_path}', header=true, types={{'charttime':'TIMESTAMP','chartdate':'DATE'}}, ignore_errors=true)
        WHERE hadm_id IS NOT NULL""")
    con.execute(f"""CREATE OR REPLACE TABLE icu_all AS
        SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime, p.anchor_age + (year(a.admittime) - p.anchor_year) AS age
        FROM read_csv('{P('ICU','icustays')}', header=true) i
        JOIN read_csv('{P('Hosp','admissions')}', header=true) a USING (hadm_id)
        JOIN read_csv('{P('Hosp','patients')}', header=true) p ON p.subject_id = i.subject_id""")
    con.execute("DELETE FROM icu_all WHERE age < 18")
    return P


EMAR_GIVEN = ("Administered", "Delayed Administered", "Partial Administered", "Started", "Delayed Started", "New Bag",
              "Delayed New Bag", "Restarted")     # eMAR events that record a dose actually given (SA2)


def load_emar_abx(con, emar_path, presc_path, icu_inputs_path=None):
    """Sensitivity analysis SA2 (protocol Section 10): antibiotic time = eMAR administration instead of prescriptions.starttime.
    The antibiotic definition is unchanged: an eMAR row counts only if its pharmacy order (pharmacy_id) is a prescriptions row
    that passes the v1.3.3 drug and route filters, and only if event_txt records a dose given (EMAR_GIVEN).
    eMAR was introduced at the hospital during 2011-2013, so admissions without any eMAR row cannot have an administration time;
    they leave the SA2 cohort.  emar_hadm (admissions with at least one eMAR row of any medication) defines the eMAR era, used by
    the reference run SA2ref.  Replaces abx_raw; creates emar_hadm(hadm_id) and emar_events(event_txt, n)."""
    con.execute(f"""CREATE OR REPLACE TABLE presc_abx AS SELECT DISTINCT pharmacy_id
        FROM read_csv('{presc_path}', header=true, types={{'starttime':'TIMESTAMP','stoptime':'TIMESTAMP','pharmacy_id':'BIGINT'}}, ignore_errors=true)
        WHERE hadm_id IS NOT NULL AND pharmacy_id IS NOT NULL AND regexp_matches(lower(drug), '{ABX_RX}')
          AND NOT regexp_matches(lower(drug), '{ABX_NOT}') AND coalesce(route,'') NOT IN ('OU','OS','OD','AU','AS','AD','TP','IH')""")
    con.execute(f"""CREATE OR REPLACE TABLE emar_raw AS SELECT hadm_id, pharmacy_id, charttime, event_txt
        FROM read_csv('{emar_path}', header=true, strict_mode=false, ignore_errors=true,
             types={{'hadm_id':'BIGINT','pharmacy_id':'BIGINT','charttime':'TIMESTAMP','event_txt':'VARCHAR'}})
        WHERE hadm_id IS NOT NULL""")
    con.execute("CREATE OR REPLACE TABLE emar_hadm AS SELECT DISTINCT hadm_id FROM emar_raw")
    given = ",".join("'" + x + "'" for x in EMAR_GIVEN)
    con.execute(f"""CREATE OR REPLACE TABLE emar_events AS SELECT event_txt, COUNT(*) AS n, (event_txt IN ({given})) AS counted
        FROM emar_raw WHERE pharmacy_id IN (SELECT pharmacy_id FROM presc_abx) GROUP BY ALL ORDER BY n DESC""")
    con.execute(f"""CREATE OR REPLACE TABLE abx_emar AS SELECT e.hadm_id, e.charttime AS abx_time
        FROM emar_raw e JOIN presc_abx p USING (pharmacy_id)
        WHERE e.charttime IS NOT NULL AND e.event_txt IN ({given})""")
    # Administrations inside the ICU are charted in MetaVision (inputevents, category 'Antibiotics'), not necessarily in eMAR:
    # SA2 uses both administration records, restricted to the eMAR era (DEVIATIONS.md D8).
    if icu_inputs_path:
        con.execute(f"""CREATE OR REPLACE TABLE abx_icu AS SELECT hadm_id, starttime AS abx_time
            FROM read_csv('{icu_inputs_path}', header=true, strict_mode=false, ignore_errors=true,
                 types={{'hadm_id':'BIGINT','starttime':'TIMESTAMP','ordercategoryname':'VARCHAR','statusdescription':'VARCHAR'}})
            WHERE hadm_id IS NOT NULL AND starttime IS NOT NULL AND lower(ordercategoryname) LIKE '%antibiotic%'
              AND coalesce(statusdescription, '') <> 'Rewritten'
              AND hadm_id IN (SELECT hadm_id FROM emar_hadm)""")
    else:
        con.execute("CREATE OR REPLACE TABLE abx_icu AS SELECT hadm_id, abx_time FROM abx_emar WHERE FALSE")
    con.execute("CREATE OR REPLACE TABLE abx_raw AS SELECT * FROM abx_emar UNION ALL SELECT * FROM abx_icu")


def extend_mimic_sofa(con, P, extra_ids, out_dir, say, check_n=200, seed=42):
    """Hourly SOFA for RT candidates that v1.3.3 did not cover.  First the port must reproduce sofa_hourly.parquet on
    `check_n` existing stays."""
    def build(ids):
        con.execute("CREATE OR REPLACE TABLE cohort AS SELECT * FROM icu_all WHERE stay_id IN (SELECT stay_id FROM ids_df)")
        chart_items = [220045, 220050, 220179, 220051, 220180, 220052, 220181, 225312, 220210, 220277, 223762, 223761, 220739, 223900, 223901, 223835]
        lab_items = [50912, 50885, 51265, 50813, 51301, 51300, 50821, 50816, 50882, 50971, 50983, 51222, 50820, 50802]
        vaso_items = [221906, 221289, 221749, 222315, 221662, 221653]
        con.execute(f"""CREATE OR REPLACE TABLE chart_sub AS SELECT c.stay_id, c.charttime, c.itemid, c.valuenum
          FROM read_csv('{P('ICU','chartevents')}', header=true, strict_mode=false, ignore_errors=true,
               columns={{'subject_id':'BIGINT','hadm_id':'BIGINT','stay_id':'BIGINT','caregiver_id':'BIGINT','charttime':'TIMESTAMP',
                        'storetime':'TIMESTAMP','itemid':'BIGINT','value':'VARCHAR','valuenum':'DOUBLE','valueuom':'VARCHAR','warning':'BIGINT'}}) c
          JOIN cohort k ON k.stay_id = c.stay_id
          WHERE c.itemid IN ({','.join(map(str, chart_items))}) AND c.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime""")
        con.execute(f"""CREATE OR REPLACE TABLE lab_sub AS SELECT l.subject_id, l.hadm_id, l.charttime, l.itemid, l.valuenum
          FROM read_csv('{P('Hosp','labevents')}', header=true, strict_mode=false, ignore_errors=true,
               types={{'charttime':'TIMESTAMP','valuenum':'DOUBLE','itemid':'BIGINT'}}) l
          JOIN cohort k ON k.subject_id = l.subject_id
          WHERE l.itemid IN ({','.join(map(str, lab_items))}) AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime""")
        con.execute(f"""CREATE OR REPLACE TABLE vaso_sub AS SELECT i.stay_id, i.starttime, i.endtime, i.itemid, i.rate
          FROM read_csv('{P('ICU','inputevents')}', header=true, strict_mode=false, ignore_errors=true,
               types={{'starttime':'TIMESTAMP','endtime':'TIMESTAMP','itemid':'BIGINT'}}) i
          JOIN cohort k ON k.stay_id = i.stay_id WHERE i.itemid IN ({','.join(map(str, vaso_items))})""")
        sofa_from_subsets(con)
        return con.execute("SELECT * FROM sofa_new").df()

    if check_n:
        old_ids = con.execute("SELECT DISTINCT stay_id FROM sofa").df().stay_id
        sample = old_ids.sample(min(check_n, len(old_ids)), random_state=seed)
        con.register("ids_df", pd.DataFrame({"stay_id": sample}))
        new = build(sample)
        old = con.execute("SELECT * FROM sofa WHERE stay_id IN (SELECT stay_id FROM ids_df)").df()
        cols = [c for c in old.columns if c in new.columns]
        m = old[cols].merge(new[cols], on=["stay_id", "hr"], how="outer", suffixes=("_o", "_n"), indicator=True)
        bad_rows = int((m._merge != "both").sum())
        bad_vals = sum(int((~(((m[c + "_o"] - m[c + "_n"]).abs() <= 1e-9) | (m[c + "_o"].isna() & m[c + "_n"].isna()))).sum())
                       for c in cols if c not in ("stay_id", "hr") and pd.api.types.is_numeric_dtype(m[c + "_o"]))
        say(f"SOFA port self-check on {len(sample)} existing stays: rows only in one table {bad_rows}, differing values {bad_vals} (both must be 0)")
        if bad_rows or bad_vals:
            sys.exit("STOP: the SOFA port does not reproduce sofa_hourly.parquet; RT SOFA for new stays cannot be trusted.")
    else:
        say("SOFA port self-check not repeated (it passed in the primary run)")
    if len(extra_ids) == 0:
        return None
    con.register("ids_df", pd.DataFrame({"stay_id": extra_ids}))
    new = build(extra_ids)
    new.to_parquet(os.path.join(out_dir, "sofa_hourly_rt_extra.parquet"), index=False)
    return new


def load_eicu_raw(con, eicu_src, sofa_path, use_dx=True):
    """eICU-CRD inputs of eicu_rt (filters identical to the notebook).  use_dx=False removes the diagnosis route
    (sensitivity analysis SA3): e_dx is created empty, so infection needs antibiotic plus culture."""
    F = lambda n: f"{eicu_src}/{n}.csv.gz"; opts = "header=true, strict_mode=false, ignore_errors=true"
    con.execute(f"""CREATE OR REPLACE TABLE e_pat AS SELECT patientunitstayid AS stay_id, hospitalid, unitdischargeoffset AS outoffset
        FROM read_csv('{F('patient')}', {opts}, types={{'age':'VARCHAR'}})
        WHERE (CASE WHEN age LIKE '>%' THEN 90 ELSE TRY_CAST(age AS DOUBLE) END) >= 18 AND unitvisitnumber = 1""")
    con.execute(f"""CREATE OR REPLACE TABLE e_abx AS SELECT patientunitstayid AS stay_id, drugstartoffset AS abx_t
        FROM read_csv('{F('medication')}', {opts}) WHERE drugstartoffset BETWEEN -48*60 AND 24*60
        AND coalesce(drugordercancelled,'No') <> 'Yes' AND regexp_matches(lower(drugname), '{ABX_RX}')
        AND NOT regexp_matches(lower(drugname), '{ABX_NOT}')
        AND NOT regexp_matches(lower(coalesce(routeadmin,'')), 'ophth|opht|topical|inhal|otic|ear|eye')""")
    con.execute(f"""CREATE OR REPLACE TABLE e_cx AS SELECT DISTINCT patientunitstayid AS stay_id, culturetakenoffset AS cx_t
        FROM read_csv('{F('microLab')}', {opts}) WHERE culturetakenoffset BETWEEN -48*60 AND 24*60""")
    con.execute(f"""CREATE OR REPLACE TABLE e_dx AS SELECT DISTINCT patientunitstayid AS stay_id, diagnosisoffset AS dx_t
        FROM read_csv('{F('diagnosis')}', {opts}, types={{'icd9code':'VARCHAR'}})
        WHERE diagnosisoffset <= 24*60 AND ((lower(diagnosisstring) LIKE '%sepsis%' AND lower(diagnosisstring) NOT LIKE '%shock%')
          OR regexp_matches(coalesce(icd9code,''), '(^|, )(038|995\\.91)') OR regexp_matches(coalesce(icd9code,''), 'A40|A41'))""")
    con.execute(f"CREATE OR REPLACE TABLE e_sofa AS SELECT * FROM read_parquet('{sofa_path}')")
    if not use_dx:
        con.execute("DELETE FROM e_dx")


def eicu_frame(con):
    """e_rt + e_pat -> DataFrame of the RT eICU-CRD cohort with shock labels (as written to cohort_rt_eicu.parquet)."""
    ert = con.execute("SELECT r.*, p.hospitalid FROM e_rt r JOIN e_pat p USING (stay_id)").df()
    ert["shock"] = (ert.shock_hr > ert.t0_hr).fillna(False).astype(int)
    ert["hours_to_shock"] = ert.shock_hr - ert.t0_hr
    ert["hours_icu_to_pred"] = ert.t0_hr + 1
    return ert


# =====================================================================================================================
# 3. Main
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--mimic_base", required=True)
    ap.add_argument("--prescriptions", default=None); ap.add_argument("--microbiology", default=None)
    ap.add_argument("--eicu_src", required=True)
    ap.add_argument("--skip_eicu", action="store_true")
    ap.add_argument("--variant", default="primary", choices=["primary", "SA2"],
                    help="SA2: antibiotic times from eMAR administrations (needs --emar); MIMIC-IV only; writes rt_cohort_SA2/")
    ap.add_argument("--emar", default=None, help="path of emar.csv.gz (SA2)")
    ap.add_argument("--sa2_source", default="emar+icu", choices=["emar+icu", "emar"],
                    help="SA2 administration records: eMAR plus MetaVision ICU antibiotics (D8, default) or eMAR only")
    a = ap.parse_args()
    SA2 = a.variant == "SA2"
    if SA2:
        if not a.emar or not os.path.exists(a.emar): sys.exit(f"STOP: --variant SA2 needs --emar <emar.csv.gz>; not found: {a.emar}")
        if not os.path.exists(os.path.join(a.out, "rt_cohort", "cohort_rt_mimic.parquet")):
            sys.exit("STOP: run the primary rt_cohort.py first (SA2 is compared with it).")
        a.skip_eicu = True
    OD = os.path.join(a.out, "rt_cohort_SA2" if SA2 else "rt_cohort"); os.makedirs(OD, exist_ok=True)
    log = open(os.path.join(OD, "rt_log.txt"), "w")
    def say(*s):
        m = " ".join(str(x) for x in s); print(m); log.write(m + "\n"); log.flush()
    con = duckdb.connect(); con.execute("SET memory_limit='8GB'"); con.execute("SET threads=2")
    R = lambda f: os.path.join(a.out, f + ".parquet")
    flow, audit = [], []

    # ---------------- MIMIC-IV ----------------
    P = load_mimic_raw(con, a.mimic_base, a.prescriptions, a.microbiology)
    con.execute(f"CREATE OR REPLACE TABLE sofa AS SELECT * FROM read_parquet('{R('sofa_hourly')}')")
    mimic_shock(con)

    # continuity check: v1.3.3 rules must reproduce cohort_final_mimic exactly
    mimic_legacy(con)
    leg = con.execute("SELECT * FROM legacy").df()
    ref = pd.read_parquet(R("cohort_final_mimic"), columns=["stay_id", "index_time"])
    mm = ref.merge(leg, on="stay_id", how="outer", suffixes=("_ref", "_new"), indicator=True)
    n_only = int((mm._merge != "both").sum()); n_diff = int((mm.index_time_ref != mm.index_time_new)[mm._merge == "both"].sum())
    say(f"CONTINUITY MIMIC-IV: v1.3.3 cohort {len(ref):,}; reproduced {len(leg):,}; stays in one only {n_only}; index differs {n_diff}")
    if n_only or n_diff:
        sys.exit("STOP: the v1.3.3 rules applied here do not reproduce cohort_final_mimic.parquet. Check the input files "
                 "(for example the versions of prescriptions and microbiologyevents) before any RT result is used.")

    if SA2:                            # SA2: same rules, antibiotic time from eMAR administrations
        presc = a.prescriptions or P("Hosp", "prescriptions")
        n_before = con.execute("SELECT COUNT(DISTINCT hadm_id) FROM abx_raw").fetchone()[0]
        load_emar_abx(con, a.emar, presc, P("ICU", "inputevents") if a.sa2_source == "emar+icu" else None)
        ne = con.execute("SELECT COUNT(DISTINCT hadm_id) FROM abx_emar").fetchone()[0]
        ni = con.execute("SELECT COUNT(DISTINCT hadm_id) FROM abx_icu").fetchone()[0]
        nb = con.execute("SELECT COUNT(DISTINCT hadm_id) FROM abx_emar WHERE hadm_id IN (SELECT hadm_id FROM abx_icu)").fetchone()[0]
        say(f"SA2 ({a.sa2_source}): eMAR-era admissions with an antibiotic administration in eMAR {ne:,}; in MetaVision {ni:,}; in both {nb:,}")
        flow.append(dict(database="MIMIC-IV", step="SA2: eMAR-era admissions with an ICU (MetaVision) antibiotic administration", n=int(ni)))
        con.execute(f"COPY emar_hadm TO '{OD}/emar_hadm.parquet' (FORMAT PARQUET)")
        n_era = con.execute("SELECT COUNT(*) FROM emar_hadm").fetchone()[0]
        n_after = con.execute("SELECT COUNT(DISTINCT hadm_id) FROM abx_raw").fetchone()[0]
        say(f"SA2: admissions with an antibiotic order {n_before:,}; admissions with any eMAR row (eMAR era) {n_era:,}; "
            f"admissions with an antibiotic administration ({a.sa2_source}) {n_after:,}")
        ev = con.execute("SELECT * FROM emar_events").df()
        say("SA2: eMAR events of antibiotic orders (counted = a dose given):\n" + ev.head(25).to_string(index=False))
        ev.to_csv(os.path.join(OD, "sa2_emar_events.csv"), index=False)
        flow.append(dict(database="MIMIC-IV", step="SA2: admissions in the eMAR era (any eMAR row)", n=int(n_era)))
        flow.append(dict(database="MIMIC-IV", step=f"SA2: admissions with an antibiotic administration ({a.sa2_source})", n=int(n_after)))
        ext0 = os.path.join(a.out, "rt_cohort", "sofa_hourly_rt_extra.parquet")
        if os.path.exists(ext0):        # SOFA already built for the primary RT extension
            con.execute(f"CREATE OR REPLACE TABLE sofa AS SELECT * FROM sofa UNION ALL BY NAME SELECT * FROM read_parquet('{ext0}')")

    # timestamp audits (protocol Section 4, rule 4)
    r_abx = midnight_ratio(con, "abx_raw", "abx_time"); r_cx = midnight_ratio(con, "micro_raw", "charttime")
    for name, (r, n0, nx) in [("emar.charttime (SA2)" if SA2 else "prescriptions.starttime", r_abx), ("microbiologyevents.charttime", r_cx)]:
        flag = bool(r > MIDNIGHT_RATIO_LIMIT)
        audit.append(dict(column=name, n_at_00_00_00=n0, n_other_whole_hours=nx, ratio=round(r, 3), limit=MIDNIGHT_RATIO_LIMIT,
                          midnight_treated_as_date_only=flag))
        say(f"midnight audit {name}: ratio {r:.2f} (n0={n0}, other whole hours={nx}) -> treat 00:00:00 as date-only: {flag}")
    mimic_abx(con, audit[0]["midnight_treated_as_date_only"]); mimic_cx(con, audit[1]["midnight_treated_as_date_only"])
    mimic_pairs(con)

    # candidates and SOFA coverage
    mimic_rt(con)                      # creates `stays` (candidates); rt_index is recomputed after the SOFA extension
    con.execute("CREATE OR REPLACE TABLE cand AS SELECT stay_id FROM stays")
    extra = con.execute("SELECT stay_id FROM cand WHERE stay_id NOT IN (SELECT DISTINCT stay_id FROM sofa)").df().stay_id
    say(f"RT candidates (first stay of the admission with >=1 qualifying pair in window): {con.execute('SELECT COUNT(*) FROM cand').fetchone()[0]:,}; "
        f"without v1.3.3 hourly SOFA: {len(extra):,}")
    new = extend_mimic_sofa(con, P, extra, OD, say, check_n=0 if SA2 else 200)
    if new is not None:
        con.register("sofa_extra_df", new)
        con.execute("CREATE OR REPLACE TABLE sofa AS SELECT * FROM sofa UNION ALL BY NAME SELECT * FROM sofa_extra_df")
        mimic_shock(con)

    mimic_rt(con); mimic_rt_final(con)
    rt = con.execute("SELECT * FROM rt_final").df()
    rt["hours_to_shock"] = (rt.shock_time - rt.t0) / pd.Timedelta(hours=1)
    rt["shock"] = rt.shock_time.notna().astype(int)
    rt = rt.rename(columns={"t0": "index_time", "def_time": "si_time"})
    rt.to_parquet(os.path.join(OD, "cohort_rt_mimic.parquet"), index=False)
    n_cand = con.execute("SELECT COUNT(*) FROM cand").fetchone()[0]
    flow += [dict(database="MIMIC-IV", step="adult ICU stays", n=int(con.execute("SELECT COUNT(*) FROM icu_all").fetchone()[0])),
             dict(database="MIMIC-IV", step="first stay of the admission with a qualifying antibiotic-culture pair in the infection window", n=int(n_cand)),
             dict(database="MIMIC-IV", step="with SOFA >= 2 in the window of at least one pair", n=len(rt)),
             dict(database="MIMIC-IV", step="t0 + 1 h before ICU discharge and before admission + 168 h", n=int(rt.in_icu_at_pred.sum())),
             dict(database="MIMIC-IV", step="excluded: shock onset at or before t0", n=int((rt.in_icu_at_pred & rt.shock_at_or_before_t0).sum())),
             dict(database="MIMIC-IV", step="RT cohort (primary)", n=int(rt.keep_primary.sum())),
             dict(database="MIMIC-IV", step="RT cohort: shock after t0", n=int(rt[rt.keep_primary].shock.sum()))]
    prim = rt[rt.keep_primary]
    cmp_ref, lab_ref = ref, "v1.3.3"
    if SA2:                            # compare with the primary RT cohort of the same (eMAR-era) admissions = SA2ref
        p0 = pd.read_parquet(os.path.join(a.out, "rt_cohort", "cohort_rt_mimic.parquet"))
        eh = set(con.execute("SELECT hadm_id FROM emar_hadm").df().hadm_id)
        cmp_ref, lab_ref = p0[p0.keep_primary & p0.hadm_id.isin(eh)][["stay_id", "index_time"]], "SA2ref (primary RT, eMAR era)"
        flow.append(dict(database="MIMIC-IV", step="SA2ref: primary RT cohort restricted to the eMAR era", n=len(cmp_ref)))
        flow.append(dict(database="MIMIC-IV", step="SA2ref: shock after t0",
                         n=int(p0[p0.keep_primary & p0.hadm_id.isin(eh)].shock.sum())))
    ov = cmp_ref.merge(prim[["stay_id", "index_time"]], on="stay_id", how="outer", suffixes=("_v133", "_rt"), indicator=True)
    overlap = [dict(database="MIMIC-IV", group=g, n=int((ov._merge == k).sum()))
               for g, k in [("in both", "both"), (f"{lab_ref} only", "left_only"), ("SA2 only" if SA2 else "RT only", "right_only")]]
    shift = ((ov.index_time_rt - ov.index_time_v133) / pd.Timedelta(hours=1))[ov._merge == "both"]
    shifts = [dict(database="MIMIC-IV", n=len(shift), n_zero=int((shift == 0).sum()), n_later=int((shift > 0).sum()),
                   n_earlier=int((shift < 0).sum()), median=float(shift.median()), p75=float(shift.quantile(.75)),
                   p90=float(shift.quantile(.9)), max=float(shift.max()))]
    cxs = con.execute("SELECT COUNT(*), SUM(date_only::INT), SUM(mixed::INT) FROM cx").fetchone()
    dateonly = [dict(database="MIMIC-IV", specimens=int(cxs[0]), date_only_specimens=int(cxs[1] or 0),
                     mixed_timed_untimed_specimens=int(cxs[2] or 0),
                     pairs_known_time_from_date_only_record=int(con.execute("SELECT SUM(known_from_dateonly::INT) FROM pairs").fetchone()[0] or 0),
                     rt_stays_t0_set_by_date_only_pair=int(prim.known_from_dateonly.sum()))]
    say(pd.DataFrame(flow).to_string(index=False)); say(pd.DataFrame(overlap).to_string(index=False))
    say(pd.DataFrame(shifts).to_string(index=False)); say(pd.DataFrame(dateonly).to_string(index=False))

    # ---------------- eICU-CRD ----------------
    if not a.skip_eicu:
        load_eicu_raw(con, a.eicu_src, R('sofa_hourly_eicu'))
        eicu_rt(con)
        leg = con.execute("SELECT * FROM e_legacy").df()
        ref_e = pd.read_parquet(R("features_eicu"), columns=["stay_id", "hours_icu_to_pred"]).assign(index_hr=lambda d: d.hours_icu_to_pred - 1)
        me = ref_e.merge(leg, on="stay_id", how="outer", suffixes=("_ref", "_new"), indicator=True)
        n_only = int((me._merge != "both").sum()); n_diff = int((me.index_hr_ref != me.index_hr_new)[me._merge == "both"].sum())
        say(f"CONTINUITY eICU-CRD: v1.3.3 cohort {len(ref_e):,}; reproduced {len(leg):,}; stays in one only {n_only}; index differs {n_diff}")
        if n_only or n_diff:
            sys.exit("STOP: the v1.3.3 rules applied here do not reproduce the eICU-CRD cohort of features_eicu.parquet.")
        ert = eicu_frame(con)
        ert.to_parquet(os.path.join(OD, "cohort_rt_eicu.parquet"), index=False)
        flow += [dict(database="eICU-CRD", step="suspected infection with SOFA >= 2 (candidates)", n=len(ert)),
                 dict(database="eICU-CRD", step="t0 + 1 h before unit discharge and before 168 h", n=int(ert.in_icu_at_pred.sum())),
                 dict(database="eICU-CRD", step="excluded: shock onset at or before t0", n=int((ert.in_icu_at_pred & ert.shock_at_or_before_t0).sum())),
                 dict(database="eICU-CRD", step="RT cohort (primary)", n=int(ert.keep_primary.sum())),
                 dict(database="eICU-CRD", step="RT cohort: shock after t0", n=int(ert[ert.keep_primary].shock.sum())),
                 dict(database="eICU-CRD", step="RT cohort: hospitals", n=int(ert[ert.keep_primary].hospitalid.nunique()))]
        pe = ert[ert.keep_primary]
        ove = ref_e.merge(pe[["stay_id", "t0_hr"]], on="stay_id", how="outer", indicator=True)
        overlap += [dict(database="eICU-CRD", group=g, n=int((ove._merge == k).sum()))
                    for g, k in [("in both", "both"), ("v1.3.3 only", "left_only"), ("RT only", "right_only")]]
        sh = (ove.t0_hr - ove.index_hr)[ove._merge == "both"]
        shifts.append(dict(database="eICU-CRD", n=len(sh), n_zero=int((sh == 0).sum()), n_later=int((sh > 0).sum()),
                           n_earlier=int((sh < 0).sum()), median=float(sh.median()), p75=float(sh.quantile(.75)),
                           p90=float(sh.quantile(.9)), max=float(sh.max())))
        rnd = con.execute("""SELECT 'medication.drugstartoffset' AS col, AVG((abx_t % 1440 = 0)::INT) AS share_multiple_of_1440 FROM e_abx
                             UNION ALL SELECT 'microLab.culturetakenoffset', AVG((cx_t % 1440 = 0)::INT) FROM e_cx
                             UNION ALL SELECT 'diagnosis.diagnosisoffset', AVG((dx_t % 1440 = 0)::INT) FROM e_dx""").df()
        for r in rnd.itertuples():
            audit.append(dict(column=r.col, rounding_share_multiple_of_1440=round(float(r.share_multiple_of_1440), 4)))

    for name, rows in [("rt_flow", flow), ("rt_overlap", overlap), ("rt_index_shift", shifts),
                       ("rt_timestamp_audit", audit), ("rt_dateonly", dateonly)]:
        pd.DataFrame(rows).to_csv(os.path.join(OD, name + ".csv"), index=False)
    say("DONE. Share only the CSV files and rt_log.txt; the parquet files are patient level and private.")


if __name__ == "__main__":
    main()
