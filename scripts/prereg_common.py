# -*- coding: utf-8 -*-
"""
prereg_common.py -- shared pieces of the pre-registered Studies 1 and 2 (OSF https://osf.io/rbkyv).

Feature builders with ONE window end per row.  The SQL is that of ladder_analysis.py (build_mimic / build_eicu), with the
fixed landmark `index + k` replaced by a per-row window end `wend`, so that one stay can appear several times with
different window ends (Study 2).  rt_features_check.py verifies that, with wend = v1.3.3 index + 1 h, these builders
reproduce features_mimic.parquet and features_eicu.parquet.

Input sets (protocol Section 5), learner (Sections 6-7), paired cluster bootstrap, two-sided bootstrap p, TOST and Holm
(Section 8) are defined here once, so the two studies cannot drift apart.
"""
import numpy as np, pandas as pd
import duckdb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

VARS = ["hr", "rr", "spo2", "sbp", "dbp", "map", "temp"]
M_LAB = {"creat": 50912, "bili": 50885, "plt": 51265, "lactate": 50813, "wbc": 51301, "hgb": 51222,
         "k": 50971, "na": 50983, "bicarb": 50882, "ph": 50820, "pao2": 50821, "base_excess": 50802}
E_LAB = {"creat": "creatinine", "bili": "total bilirubin", "plt": "platelets x 1000", "lactate": "lactate", "wbc": "wbc x 1000",
         "hgb": "hgb", "k": "potassium", "na": "sodium", "bicarb": "bicarbonate", "ph": "ph", "pao2": "pao2", "base_excess": "base excess"}
SOFA_SEL = "s.sofa AS sofa_total, s.s_resp, s.s_coag, s.s_liver, s.s_cv, s.s_cns, s.s_renal, s.gcs_min, s.pf_min, s.any_pressor AS on_pressor"
LIM = {"hr": (0, 300), "rr": (0, 100), "spo2": (0, 100), "sbp": (0, 350), "dbp": (0, 250), "map": (0, 300), "temp": (25, 45)}
CHART_ITEMS = [220045, 220210, 220277, 220179, 220050, 220180, 220051, 220181, 220052, 225312, 223762, 223761]
DEV_GROUPS = ["2008 - 2010", "2011 - 2013", "2014 - 2016"]
SESOI = 0.02
MIN_EVENTS = 100   # DEVIATIONS.md D7: an AUROC or contrast is estimated only in an evaluation set with >= 100 events (decided from counts)

# ------------------------------------------------------------------------------------------------ input sets (Section 5)
def input_sets(feats):
    """The four nested input sets.  `feats` = the 77 predictor names in the order of features_mimic.parquet."""
    press = [c for c in ["on_pressor", "s_cv", "sofa_total"] if c in feats]
    lac = [c for c in feats if c.startswith("lactate_")]
    acid = [c for c in feats if c.startswith(("bicarb_", "ph_", "base_excess_"))]
    hd = [c for c in feats if c.split("_")[0] in ("hr", "sbp", "dbp", "map") and c.endswith(("_mean", "_min", "_max", "_last"))]
    od = press + lac
    sets = {"X": list(feats),
            "X-OD": [c for c in feats if c not in od],
            "X-OD-ext": [c for c in feats if c not in od + acid],
            "X-OD-ext-HD": [c for c in feats if c not in od + acid + hd]}
    return sets


def clean(d):
    """identical to ladder_analysis.clean"""
    d = d.copy()
    num = d.select_dtypes(include=[np.number]).columns
    d[num] = d[num].replace([np.inf, -np.inf], np.nan)
    for c in d.columns:
        for k, (lo, hi) in LIM.items():
            if c.startswith(k + "_"):
                d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan
    if "pf_min" in d.columns:
        d.loc[d["pf_min"] > 800, "pf_min"] = np.nan
    return d


def newcon():
    con = duckdb.connect(); con.execute("SET memory_limit='8GB'"); con.execute("SET threads=2"); return con


# ------------------------------------------------------------------------------------------------ feature builders
def features_mimic(con, windows, win_h=24):
    """windows: DataFrame rid, stay_id, subject_id, intime, wend (timestamp).  Needs tables chart_sub(stay_id, charttime,
    itemid, valuenum), lab_sub(subject_id, charttime, itemid, valuenum), sofa(stay_id, hr, sofa, s_*, gcs_min, pf_min,
    any_pressor) in `con`.  Values charted in [wend - 24 h, wend) enter; SOFA of the hour that ends at wend."""
    con.register("w_df", windows[["rid", "stay_id", "subject_id", "intime", "wend"]])
    con.execute("CREATE OR REPLACE TABLE w AS SELECT * FROM w_df")
    con.execute(f"""CREATE OR REPLACE TABLE chart_long AS
        SELECT w.rid, ch.charttime,
          CASE WHEN ch.itemid=220045 THEN 'hr' WHEN ch.itemid=220210 THEN 'rr' WHEN ch.itemid=220277 THEN 'spo2'
               WHEN ch.itemid IN (220179,220050) THEN 'sbp' WHEN ch.itemid IN (220180,220051) THEN 'dbp'
               WHEN ch.itemid IN (220181,220052,225312) THEN 'map'
               WHEN ch.itemid IN (223762,223761) THEN 'temp' END AS var,
          CASE WHEN ch.itemid=223761 THEN (ch.valuenum-32)/1.8 ELSE ch.valuenum END AS v
        FROM chart_sub ch JOIN w USING (stay_id)
        WHERE ch.itemid IN ({','.join(map(str, CHART_ITEMS))})
          AND ch.charttime < w.wend AND ch.charttime >= w.wend - INTERVAL '{int(win_h)} hours'""")
    aggs = []
    for x in VARS:
        aggs += [f"AVG(v) FILTER (WHERE var='{x}') AS {x}_mean", f"MIN(v) FILTER (WHERE var='{x}') AS {x}_min",
                 f"MAX(v) FILTER (WHERE var='{x}') AS {x}_max", f"arg_max(v, charttime) FILTER (WHERE var='{x}') AS {x}_last"]
    con.execute(f"CREATE OR REPLACE TABLE chart_feat AS SELECT rid, {', '.join(aggs)} FROM chart_long GROUP BY rid")
    case = "CASE " + " ".join(f"WHEN lb.itemid={i} THEN '{n}'" for n, i in M_LAB.items()) + " END"
    con.execute(f"""CREATE OR REPLACE TABLE lab_long AS
        SELECT w.rid, lb.charttime, {case} AS var, lb.valuenum AS v
        FROM lab_sub lb JOIN w ON w.subject_id = lb.subject_id
        WHERE lb.itemid IN ({','.join(map(str, M_LAB.values()))})
          AND lb.charttime < w.wend AND lb.charttime >= w.wend - INTERVAL '{int(win_h)} hours'""")
    aggs = []
    for x in M_LAB:
        aggs += [f"arg_max(v, charttime) FILTER (WHERE var='{x}') AS {x}_last", f"MIN(v) FILTER (WHERE var='{x}') AS {x}_min",
                 f"MAX(v) FILTER (WHERE var='{x}') AS {x}_max"]
    con.execute(f"CREATE OR REPLACE TABLE lab_feat AS SELECT rid, {', '.join(aggs)} FROM lab_long GROUP BY rid")
    con.execute(f"""CREATE OR REPLACE TABLE sofa_w AS SELECT w.rid, {SOFA_SEL}
        FROM w JOIN sofa s ON s.stay_id = w.stay_id AND s.hr = w.wend - INTERVAL '1 hour'""")
    return con.execute("""SELECT w.rid, date_diff('hour', w.intime, w.wend) AS hours_icu_to_pred,
                                 ch.* EXCLUDE (rid), lb.* EXCLUDE (rid), so.* EXCLUDE (rid)
                          FROM w LEFT JOIN chart_feat ch USING (rid) LEFT JOIN lab_feat lb USING (rid)
                               LEFT JOIN sofa_w so USING (rid) ORDER BY w.rid""").df()


def features_eicu(con, windows, win_h=24):
    """windows: DataFrame rid, stay_id, wend_hr (integer hour from unit admission; window ends at wend_hr * 60 min).
    Needs vitp(stay_id, t, heartrate, respiration, sao2, temperature, systemic*), vita(stay_id, t, noninvasive*),
    elab(stay_id, t, labname, v), esofa(stay_id, hr, ...) in `con`."""
    w = windows[["rid", "stay_id", "wend_hr"]].copy(); w["pred_min"] = w.wend_hr * 60
    con.register("we_df", w); con.execute("CREATE OR REPLACE TABLE we AS SELECT * FROM we_df")
    con.execute("""CREATE OR REPLACE TABLE vit AS
        SELECT stay_id, t, heartrate AS hrt, respiration AS rrt, sao2 AS spo2t, temperature AS tempt,
               systemicsystolic AS sbpt, systemicdiastolic AS dbpt, systemicmean AS mapt FROM vitp
        UNION ALL
        SELECT stay_id, t, NULL, NULL, NULL, NULL, noninvasivesystolic, noninvasivediastolic, noninvasivemean FROM vita""")
    vmap = {"hr": "hrt", "rr": "rrt", "spo2": "spo2t", "sbp": "sbpt", "dbp": "dbpt", "map": "mapt", "temp": "tempt"}
    aggs = []
    for x, c in vmap.items():
        aggs += [f"AVG({c}) AS {x}_mean", f"MIN({c}) AS {x}_min", f"MAX({c}) AS {x}_max", f"arg_max({c}, t) FILTER (WHERE {c} IS NOT NULL) AS {x}_last"]
    con.execute(f"""CREATE OR REPLACE TABLE chart_feat AS SELECT we.rid, {', '.join(aggs)}
        FROM vit JOIN we ON we.stay_id = vit.stay_id AND vit.t < we.pred_min AND vit.t >= we.pred_min - {int(win_h) * 60} GROUP BY we.rid""")
    aggs = []
    for x, nm in E_LAB.items():
        aggs += [f"arg_max(v, t) FILTER (WHERE labname='{nm}') AS {x}_last", f"MIN(v) FILTER (WHERE labname='{nm}') AS {x}_min",
                 f"MAX(v) FILTER (WHERE labname='{nm}') AS {x}_max"]
    con.execute(f"""CREATE OR REPLACE TABLE lab_feat AS SELECT we.rid, {', '.join(aggs)}
        FROM elab lab JOIN we ON we.stay_id = lab.stay_id AND lab.t < we.pred_min AND lab.t >= we.pred_min - {int(win_h) * 60} GROUP BY we.rid""")
    con.execute(f"""CREATE OR REPLACE TABLE sofa_w AS SELECT we.rid, {SOFA_SEL}
        FROM we JOIN esofa s ON s.stay_id = we.stay_id AND s.hr = we.wend_hr - 1""")
    return con.execute("""SELECT we.rid, we.wend_hr AS hours_icu_to_pred,
                                 ch.* EXCLUDE (rid), lb.* EXCLUDE (rid), so.* EXCLUDE (rid)
                          FROM we LEFT JOIN chart_feat ch USING (rid) LEFT JOIN lab_feat lb USING (rid)
                               LEFT JOIN sofa_w so USING (rid) ORDER BY we.rid""").df()


def load_sources(con, OUT, rt_dir, extra_dirs=()):
    """Register the extracted subsets of v1.3.3 plus the RT extension (rt_features_check.py writes the extension).
    extra_dirs: further folders with their own *_rt_extra files (cohort variant SA2), appended in the same way."""
    import os
    R = lambda f: f"read_parquet('{os.path.join(OUT, f)}.parquet')"
    def union(name, base, extra):
        parts = [f"SELECT * FROM {R(base)}"]
        for d in (rt_dir,) + tuple(extra_dirs):
            f = os.path.join(d, extra + ".parquet")
            if os.path.exists(f):
                parts.append(f"SELECT * FROM read_parquet('{f}')")
        con.execute(f"CREATE OR REPLACE TABLE {name} AS " + " UNION ALL BY NAME ".join(parts))
    union("chart_sub", "chart_sub", "chart_sub_rt_extra")
    union("lab_sub", "lab_sub", "lab_sub_rt_extra")
    union("sofa", "sofa_hourly", "sofa_hourly_rt_extra")
    con.execute(f"CREATE OR REPLACE TABLE vitp AS SELECT * FROM {R('eicu_vitalp_sub')}")
    con.execute(f"CREATE OR REPLACE TABLE vita AS SELECT * FROM {R('eicu_vitala_sub')}")
    con.execute(f"CREATE OR REPLACE TABLE elab AS SELECT * FROM {R('eicu_lab_sub')}")
    con.execute(f"CREATE OR REPLACE TABLE esofa AS SELECT * FROM {R('sofa_hourly_eicu')}")


# ------------------------------------------------------------------------------------------------ cohorts (Sections 4, 10)
COHORTS = ("primary", "SA1", "SA2", "SA2ref", "SA3", "SA4")


def load_cohort(out, cohort="primary"):
    """Analysis frames of one cohort variant (protocol Section 10).  Returns (m, e, extra_dirs, note).
    m: MIMIC-IV frame with t0, static predictors; e: eICU-CRD frame with static predictors; only keep_primary rows.
      primary  rt_cohort/cohort_rt_{mimic,eicu}.parquet
      SA1      rt_cohort/cohort_rt_{mimic,eicu}_SA1.parquet          (sensitivity_cohorts.py)
      SA3      MIMIC-IV primary; rt_cohort/cohort_rt_eicu_SA3.parquet (sensitivity_cohorts.py)
      SA4      rt_cohort/cohort_rt_{mimic,eicu}_SA4.parquet          (sensitivity_cohorts.py)
      SA2      MIMIC-IV from rt_cohort_SA2/ (rt_cohort.py --variant SA2); eICU-CRD primary
      SA2ref   MIMIC-IV primary restricted to the admissions of the eMAR era (rt_cohort_SA2/emar_hadm.parquet); eICU-CRD primary.
               SA2 minus SA2ref isolates the effect of the antibiotic time source from the change of population."""
    import os
    if cohort not in COHORTS:
        raise SystemExit(f"STOP: unknown cohort {cohort}; one of {COHORTS}")
    RT = os.path.join(out, "rt_cohort"); R2 = os.path.join(out, "rt_cohort_SA2")
    f = lambda d, n: os.path.join(d, n + ".parquet")
    mf = {"SA1": f(RT, "cohort_rt_mimic_SA1"), "SA4": f(RT, "cohort_rt_mimic_SA4"), "SA2": f(R2, "cohort_rt_mimic")}.get(cohort, f(RT, "cohort_rt_mimic"))
    ef = {"SA1": f(RT, "cohort_rt_eicu_SA1"), "SA4": f(RT, "cohort_rt_eicu_SA4"), "SA3": f(RT, "cohort_rt_eicu_SA3")}.get(cohort, f(RT, "cohort_rt_eicu"))
    ms = f(R2, "static_rt_mimic") if cohort == "SA2" else f(RT, "static_rt_mimic")
    for p in (mf, ef, ms, f(RT, "static_rt_eicu")):
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {p} not found. Build cohort {cohort} first (sensitivity_cohorts.py, or rt_cohort.py --variant SA2 "
                             f"and rt_features_check.py --variant SA2).")
    m = pd.read_parquet(mf); m = m[m.keep_primary]
    if cohort == "SA2ref":
        eh = pd.read_parquet(f(R2, "emar_hadm"), columns=["hadm_id"]).hadm_id
        m = m[m.hadm_id.isin(eh)]
    m = m.rename(columns={"index_time": "t0"}).merge(pd.read_parquet(ms), on="stay_id", how="left")
    e = pd.read_parquet(ef); e = e[e.keep_primary]
    e = e.drop(columns=["hospitalid"]).merge(pd.read_parquet(f(RT, "static_rt_eicu")), on="stay_id", how="left")
    for db, d in (("MIMIC-IV", m), ("eICU-CRD", e)):
        if d.age.isna().any():
            raise SystemExit(f"STOP: {db} cohort {cohort}: {int(d.age.isna().sum())} stays without static predictors.")
    extra = (R2,) if cohort == "SA2" else ()
    note = f"cohort {cohort}: MIMIC-IV {len(m):,} stays ({int(m.shock.sum()):,} with shock after t0 or SA1 events); eICU-CRD {len(e):,} stays"
    return m, e, extra, note


# ------------------------------------------------------------------------------------------------ learner (Sections 6-7)
def make_rf(seed=42, indicators=True, trees=500):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=indicators),
                         RandomForestClassifier(n_estimators=trees, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=seed))


def make_lgbm(seed=42):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)


def fit_predict(Xtr, ytr, Xtests, model="RF", seeds=(42,), indicators=True, trees=500):
    """Predictions averaged over training seeds."""
    outs = [np.zeros(len(t)) for t in Xtests]
    for s in seeds:
        m = make_rf(s, indicators, trees) if model == "RF" else make_lgbm(s)
        m.fit(Xtr, ytr)
        for i, t in enumerate(Xtests):
            outs[i] += m.predict_proba(t)[:, 1] / len(seeds)
    return outs


# ------------------------------------------------------------------------------------------------ inference (Section 8)
def boot_indices(clusters, nb, seed):
    """Cluster bootstrap: resample whole clusters with replacement (same scheme as ladder_analysis.make_boot)."""
    rng = np.random.default_rng(seed); codes = pd.factorize(pd.Series(clusters))[0]
    groups = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(nb)]


def auc_boot(y, p, idxs):
    out = np.empty(len(idxs))
    for j, i in enumerate(idxs):
        yy = y[i]; out[j] = roc_auc_score(yy, p[i]) if 0 < yy.sum() < len(yy) else np.nan
    return out


def two_sided_p(d, nb):
    d = d[~np.isnan(d)]
    if not len(d): return np.nan
    return max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / nb)


def summarise_diff(point, d, nb):
    """Point estimate, 95% percentile CI, two-sided p and TOST (90% CI within +/- SESOI) for a bootstrap difference."""
    v = d[~np.isnan(d)]
    lo, hi = np.percentile(v, [2.5, 97.5]); lo90, hi90 = np.percentile(v, [5, 95])
    return {"estimate": float(point), "ci95_lo": float(lo), "ci95_hi": float(hi), "p_two_sided": float(two_sided_p(d, nb)),
            "ci90_lo": float(lo90), "ci90_hi": float(hi90), "tost_equivalent_within_0.02": bool(lo90 > -SESOI and hi90 < SESOI),
            "n_boot_valid": int(len(v))}


def holm(pvals):
    """Holm adjustment; returns adjusted p in the input order."""
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
