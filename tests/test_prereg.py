"""Tests of the pre-registered Study 1 and Study 2 code on synthetic data (no patient data).
OSF https://osf.io/rbkyv.  Run:  python tests/test_prereg.py
1. builders: no value charted at or after the window end enters; window start inclusive; SOFA of the hour ending at wend
2. input sets have the sizes fixed in protocol Section 5 (77, 71, 62, 46)
3. inference helpers: two-sided p, TOST, Holm
4. Study 2 sampling: events, risk sets, folds
5. Study 2 planted signals: a jump at onset gives Theta > 0; a steady pre-onset ramp does not
6. Study 1 planted signals: a post-onset signal gives E1 > 0; no signal gives E1 near 0
7. Section 9 interpretation rules"""
import os, sys
import numpy as np, pandas as pd, duckdb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import prereg_common as pc, study1_rt as s1, study2_onset as s2, prereg_primary as pp

T = pd.Timestamp; FAIL = []
def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"), flush=True)
    if not cond: FAIL.append(name)

FEATS = ["age", "male", "hours_icu_to_pred"]
for x in pc.VARS: FEATS += [f"{x}_mean", f"{x}_min", f"{x}_max", f"{x}_last"]
for x in pc.M_LAB: FEATS += [f"{x}_last", f"{x}_min", f"{x}_max"]
FEATS += ["sofa_total", "s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal", "gcs_min", "pf_min", "on_pressor"]


# ------------------------------------------------------------------------------------------------ 1. builders
def test_builders():
    con = duckdb.connect()
    wend = T("2150-01-02 12:00")
    chart = pd.DataFrame(dict(stay_id=1, itemid=220045, valuenum=[50., 60., 70., 999.],
                              charttime=[wend - pd.Timedelta(hours=24), wend - pd.Timedelta(hours=1), wend - pd.Timedelta(seconds=1), wend]))
    chart = pd.concat([chart, pd.DataFrame(dict(stay_id=1, itemid=220045, valuenum=[1.], charttime=[wend - pd.Timedelta(hours=24, seconds=1)]))])
    lab = pd.DataFrame(dict(subject_id=1, itemid=50813, valuenum=[1.5, 4.0], charttime=[wend - pd.Timedelta(hours=2), wend]))
    sofa = pd.DataFrame(dict(stay_id=1, hr=[wend - pd.Timedelta(hours=1), wend], sofa=[3, 9], s_resp=0, s_coag=0, s_liver=0, s_cv=[0, 4],
                             s_cns=0, s_renal=0, gcs_min=15., pf_min=300., any_pressor=[0, 1]))
    for n, d in [("chart_sub", chart), ("lab_sub", lab), ("sofa", sofa)]:
        con.register(n + "_df", d); con.execute(f"CREATE TABLE {n} AS SELECT * FROM {n}_df")
    w = pd.DataFrame(dict(rid=[0], stay_id=[1], subject_id=[1], intime=[T("2150-01-01 09:30")], wend=[wend]))
    f = pc.features_mimic(con, w).iloc[0]
    check("MIMIC builder: values in [wend-24h, wend) only (50, 60, 70; not 999 at wend, not 1 before start)",
          (f.hr_min, f.hr_max, f.hr_last) == (50, 70, 70), f[["hr_min", "hr_max", "hr_last"]])
    check("MIMIC builder: lab at wend excluded", f.lactate_max == 1.5 and f.lactate_last == 1.5, f[["lactate_max", "lactate_last"]])
    check("MIMIC builder: SOFA of the hour ending at wend", (f.sofa_total, f.on_pressor) == (3, 0), f[["sofa_total", "on_pressor"]])
    check("MIMIC builder: hours_icu_to_pred = hour boundaries from admission to wend", f.hours_icu_to_pred == 27, f.hours_icu_to_pred)
    f6 = pc.features_mimic(con, w, win_h=6).iloc[0]
    check("MIMIC builder, 6-h window: only 60 and 70", (f6.hr_min, f6.hr_max) == (60, 70), f6[["hr_min", "hr_max"]])
    # eICU
    con = duckdb.connect()
    vitp = pd.DataFrame(dict(stay_id=1, t=[60, 239, 240, -1201], heartrate=[80., 90., 999., 5.], respiration=np.nan, sao2=np.nan,
                             temperature=np.nan, systemicsystolic=np.nan, systemicdiastolic=np.nan, systemicmean=np.nan))
    vita = pd.DataFrame(dict(stay_id=[1], t=[100], noninvasivesystolic=[110.], noninvasivediastolic=[70.], noninvasivemean=[85.]))
    elab = pd.DataFrame(dict(stay_id=1, t=[200, 240], labname="lactate", v=[1.8, 5.0]))
    esofa = pd.DataFrame(dict(stay_id=1, hr=[3, 4], sofa=[2, 8], s_resp=0, s_coag=0, s_liver=0, s_cv=0, s_cns=0, s_renal=0,
                              gcs_min=15., pf_min=300., any_pressor=[0, 1]))
    for n, d in [("vitp", vitp), ("vita", vita), ("elab", elab), ("esofa", esofa)]:
        con.register(n + "_df", d); con.execute(f"CREATE TABLE {n} AS SELECT * FROM {n}_df")
    g = pc.features_eicu(con, pd.DataFrame(dict(rid=[0], stay_id=[1], wend_hr=[4]))).iloc[0]
    check("eICU builder: values in [wend-1440, wend) min only", (g.hr_min, g.hr_max, g.lactate_max) == (80, 90, 1.8), g[["hr_min", "hr_max", "lactate_max"]])
    check("eICU builder: SOFA hour wend_hr - 1", (g.sofa_total, g.hours_icu_to_pred) == (2, 4), g[["sofa_total", "hours_icu_to_pred"]])


# ------------------------------------------------------------------------------------------------ 2-3. sets and inference
def test_sets_inference():
    S = pc.input_sets(FEATS)
    check("input sets: 77 / 71 / 62 / 46 as in protocol Section 5",
          [len(S[k]) for k in ("X", "X-OD", "X-OD-ext", "X-OD-ext-HD")] == [77, 71, 62, 46], [len(v) for v in S.values()])
    check("X - OD removes vasopressor-derived inputs and lactate", not set(S["X-OD"]) & {"on_pressor", "s_cv", "sofa_total", "lactate_last"})
    check("X - OD-ext - HD keeps rr, spo2, temperature", {"rr_mean", "spo2_min", "temp_max"} <= set(S["X-OD-ext-HD"]) and "map_min" not in S["X-OD-ext-HD"])
    d = np.r_[np.full(1990, 0.05), np.full(10, -0.01)]
    check("two-sided bootstrap p = 2 x 10/2000", abs(pc.two_sided_p(d, 2000) - 0.01) < 1e-12, pc.two_sided_p(d, 2000))
    check("two-sided bootstrap p floor 1/2000", pc.two_sided_p(np.full(2000, 0.1), 2000) == 1 / 2000)
    r = pc.summarise_diff(0.0, np.random.default_rng(0).normal(0, 0.005, 2000), 2000)
    check("TOST: tight interval around 0 is equivalent within 0.02", r["tost_equivalent_within_0.02"], r)
    r = pc.summarise_diff(0.0, np.random.default_rng(0).normal(0, 0.03, 2000), 2000)
    check("TOST: wide interval is not equivalent", not r["tost_equivalent_within_0.02"], r)
    check("Holm: (0.03, 0.01) -> (0.03, 0.02)", np.allclose(pc.holm([0.03, 0.01]), [0.03, 0.02]), pc.holm([0.03, 0.01]))


# ------------------------------------------------------------------------------------------------ synthetic cohorts and providers
def cohort_m(n=2600, seed=1):
    rng = np.random.default_rng(seed)
    t0 = T("2150-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D") + pd.to_timedelta(rng.integers(0, 24, n), unit="h")
    shock = rng.random(n) < 0.32
    o = np.where(shock, np.where(rng.random(n) < 0.3, rng.integers(1, 7, n), rng.integers(7, 30, n)), np.nan)
    icu_h = np.where(shock, o + rng.integers(6, 30, n), rng.integers(12, 90, n))
    return pd.DataFrame(dict(stay_id=np.arange(1, n + 1), subject_id=(np.arange(1, n + 1) + 1) // 2, t0=t0,
                             intime=t0 - pd.Timedelta(hours=3), outtime=t0 + pd.to_timedelta(icu_h, unit="h"),
                             shock=shock.astype(int), hours_to_shock=o,
                             anchor_year_group=rng.choice(pc.DEV_GROUPS + ["2017 - 2019", "2020 - 2022"], n),
                             age=rng.normal(65, 12, n), male=rng.integers(0, 2, n)))


def cohort_e(n=1200, seed=2):
    rng = np.random.default_rng(seed)
    shock = rng.random(n) < 0.3
    o = np.where(shock, np.where(rng.random(n) < 0.3, rng.integers(1, 7, n), rng.integers(7, 30, n)), np.nan)
    t0 = rng.integers(0, 6, n); icu_h = np.where(shock, o + rng.integers(6, 30, n), rng.integers(12, 90, n))
    return pd.DataFrame(dict(stay_id=np.arange(1, n + 1), t0_hr=t0, outoffset=(t0 + icu_h) * 60, shock=shock.astype(int),
                             hours_to_shock=o, hospitalid=rng.integers(1, 30, n), age=rng.normal(65, 12, n), male=rng.integers(0, 2, n)))


def provider(frame, signal, kind):
    """Synthetic predictors: noise everywhere; hr_mean carries signal(t_rel), t_rel = hours from the start of the onset hour
    to the window end (NaN for stays without shock)."""
    fr = frame.set_index("stay_id")
    others = [c for c in FEATS if c not in ("age", "male")]
    def f(w, *args):
        rng = np.random.default_rng(len(w) + int(np.nansum(w.r)) if "r" in w else len(w))
        onset = fr.loc[w.stay_id, "hours_to_shock"].values
        if kind == "m":
            rel = (w.wend - fr.loc[w.stay_id, "t0"].values) / pd.Timedelta(hours=1) - onset
            hrs = (w.wend - fr.loc[w.stay_id, "t0"].values) / pd.Timedelta(hours=1) + 3
        else:
            rel = (w.wend_hr - fr.loc[w.stay_id, "t0_hr"].values) - onset
            hrs = w.wend_hr.values
        out = pd.DataFrame(rng.normal(0, 1, (len(w), len(others))), columns=others)
        for c in others:                                  # keep every value inside the physiological limits of clean()
            out[c] += 37.0 if c.startswith("temp_") else (50.0 if c.split("_")[0] in pc.LIM else 0.0)
        out["hours_icu_to_pred"] = np.asarray(hrs)
        out["hr_mean"] = out["hr_mean"] + signal(np.asarray(rel, float))
        key = "rid" if "rid" in w and w.rid.is_unique and not (w.rid.values == w.stay_id.values).all() else "stay_id"
        out.insert(0, key, w[key].values)
        return out
    return f


JUMP = lambda rel: np.where(np.nan_to_num(rel, nan=-99) >= 1, 1.5, 0.0)                  # appears only once onset has begun
RAMP = lambda rel: 0.12 * np.clip(np.nan_to_num(rel, nan=-99) + 8, 0, None)               # rises steadily from 8 h before onset
NONE = lambda rel: np.zeros(len(rel))


# ------------------------------------------------------------------------------------------------ 4. sampling
def test_sampling():
    m = cohort_m()
    st = m.assign(o=m.hours_to_shock.where(m.shock == 1), icu_h=(m.outtime - m.t0) / pd.Timedelta(hours=1), ever=m.shock)
    st["fold"] = s2.assign_folds(st, "crossfit")
    check("folds: no patient in two folds", int(st.groupby("subject_id").fold.nunique().max()) == 1)
    S = s2.sample(st)
    ev = S[S.y == 1].merge(st, on="stay_id", suffixes=("", "_st"))
    check("events: onset >= 7 h and in ICU at onset + 4 h", bool(((ev.o >= 7) & (ev.icu_h >= ev.o + 4) & (ev.r == ev.o)).all()))
    S["event_rid"] = np.where(S.y == 1, S.rid, np.nan); S["event_rid"] = S.event_rid.ffill()
    c = S[S.y == 0].merge(st, on="stay_id", suffixes=("", "_st"))
    check("controls: no onset up to r + 4 h", bool((c.o.isna() | (c.o > c.r + 4)).all()))
    check("controls: in ICU at r + 4 h", bool((c.icu_h >= c.r + 4).all()))
    check("controls: same fold as their event", bool((c.fold == c.fold_st).all()))
    check("five controls per event (risk sets large enough here)", S[S.y == 0].groupby("event_rid").size().eq(5).all())
    S2 = s2.sample(st)
    check("sampling is reproducible", S.drop(columns="event_rid").equals(S2))


# ------------------------------------------------------------------------------------------------ 5. Study 2 planted signals
def run_s2(signal):
    m, e = cohort_m(), cohort_e()
    return s2.run(m, e, FEATS, provider(m, signal, "m"), provider(e, signal, "e"), nboot=300, seeds=(42,), trees=80, min_events=0,
                  exploratory=False, say=lambda *a: None)


def test_study2():
    curve, theta, samp, _, prim = run_s2(JUMP)
    c = curve[(curve.database == "MIMIC-IV") & (curve.input_set == "X-OD-ext")].set_index("delta").auroc
    check("Study 2, jump at onset: A(-4) and A(-1) near 0.5", abs(c[-4] - 0.5) < 0.06 and abs(c[-1] - 0.5) < 0.06, c.round(3).to_dict())
    check("Study 2, jump at onset: A(+2) well above 0.5", c[2] > 0.7, c[2])
    check("Study 2, jump at onset: primary Theta > 0 with p < 0.05", prim["estimate"] > 0.15 and prim["p_two_sided"] < 0.05, prim)
    check("Study 2: eICU replication rows present", ((theta.database == "eICU-CRD") & (theta.quantity == "Theta")).sum() == 4)
    check("Study 2: per-fold mean AUROC reported (SA8)", curve[curve.database == "MIMIC-IV"].per_fold_mean_auroc.notna().all())
    check("D1: jump at onset is NOT caught by the floor rule (A(+2) high)", bool(prim["theta_interpretable"]), prim)
    dp = theta[(theta.database == "MIMIC-IV") & (theta.input_set == "X-OD-ext") & theta.quantity.str.startswith("Theta, d'")]
    check("D2: d' Theta reported and > 0 with a jump", len(dp) == 1 and dp.iloc[0].estimate > 0 and dp.iloc[0].p_two_sided < 0.05, dp)
    curve, theta, _, _, prim = run_s2(RAMP)
    c = curve[(curve.database == "MIMIC-IV") & (curve.input_set == "X-OD-ext")].set_index("delta").auroc
    check("Study 2, steady ramp: AUROC rises before onset", c[-1] > c[-4] + 0.03, c.round(3).to_dict())
    check("Study 2, steady ramp: Theta not significantly > 0", not (prim["estimate"] > 0 and prim["p_two_sided"] < 0.05), prim)
    curve, theta, _, _, prim = run_s2(NONE)
    check("D1: no signal at all -> all three A below 0.60 -> Theta flagged not interpretable",
          max(prim["A_minus4"], prim["A_minus1"], prim["A_plus2"]) < 0.60 and not prim["theta_interpretable"], prim)


# ------------------------------------------------------------------------------------------------ 6. Study 1 planted signals
def test_study1():
    m, e = cohort_m(), cohort_e()
    prov = lambda sig: (lambda df, k: provider(m, sig, "m")(df.assign(wend=df.t0 + pd.Timedelta(hours=k)), k),
                        lambda df, k: provider(e, sig, "e")(df.assign(wend_hr=df.t0_hr + k), k))
    pm, pe = prov(JUMP)
    au, co, ns, prim = s1.run(m, e, FEATS, pm, pe, horizons=(6,), nboot=300, trees=80, say=lambda *a: None, min_events=0)
    check("Study 1, post-onset signal: E1 > 0 with p < 0.05", prim["estimate"] > 0.05 and prim["p_two_sided"] < 0.05, prim)
    check("Study 1: S10 cross-fitted estimate present", (co.role == "S10").sum() == 1)
    check("Study 1: B-ODext / C-ODext contrast present", (co.contrast == "C-ODext minus B-ODext").sum() == 2)
    pm, pe = prov(NONE)
    au, co, ns, prim = s1.run(m, e, FEATS, pm, pe, horizons=(6,), nboot=300, trees=80, crossfit=False, say=lambda *a: None, min_events=0)
    check("Study 1, no signal: E1 interval includes 0", prim["ci95_lo"] <= 0 <= prim["ci95_hi"], prim)


# ------------------------------------------------------------------------------------------------ 7. Section 9 rules
def test_rules():
    base = {"ci95_lo": 0.01, "ci95_hi": 0.05, "tost_equivalent_within_0.02": False}
    r = pp.interpret({**base, "estimate": 0.03, "p_two_sided": 0.004}, {**base, "estimate": 0.04, "p_two_sided": 0.02},
                     {"estimate": 0.03, "ci95_lo": 0.005, "ci95_hi": 0.06})
    check("rules: both rejected after Holm (0.004 -> 0.008, 0.02 -> 0.02); HD CI excludes 0",
          list(r.pattern) == ["rejected", "rejected_hd_excludes0"], r[["p_holm", "pattern"]])
    r = pp.interpret({**base, "estimate": 0.03, "p_two_sided": 0.03}, {**base, "estimate": 0.04, "p_two_sided": 0.03},
                     {"estimate": 0.01, "ci95_lo": -0.01, "ci95_hi": 0.03})
    check("rules: Holm with p = 0.03 and 0.03 -> both 0.06, neither rejected", list(r.pattern) == ["inconclusive", "inconclusive"], r[["p_holm", "pattern"]])
    r = pp.interpret({"estimate": 0.001, "p_two_sided": 0.8, "ci95_lo": -0.01, "ci95_hi": 0.01, "tost_equivalent_within_0.02": True},
                     {**base, "estimate": 0.06, "p_two_sided": 0.001}, {"estimate": 0.01, "ci95_lo": -0.01, "ci95_hi": 0.03})
    check("rules: H1 equivalent; H2 rejected with HD share mainly haemodynamic", list(r.pattern) == ["equivalent", "rejected_hd_mainly"], r[["pattern"]])
    r = pp.interpret({**base, "estimate": 0.03, "p_two_sided": 0.004},
                     {**base, "estimate": 0.04, "p_two_sided": 0.001, "theta_interpretable": False}, None)
    check("rules D1: H2 not interpretable; Holm still counts its p (H1: 0.004 x 1 -> 0.004 after 0.001 x 2 = 0.002)",
          list(r.pattern) == ["rejected", "not_interpretable"] and abs(r.p_holm[0] - 0.004) < 1e-12 and abs(r.p_holm[1] - 0.002) < 1e-12, r[["p_holm", "pattern"]])
    r = pp.interpret({**base, "estimate": 0.03, "p_two_sided": 0.004}, {**base, "estimate": -0.06, "p_two_sided": 0.001}, None)
    check("rules: significant negative Theta -> 'opposite', text points to saturation and the d' scale",
          r.pattern[1] == "opposite" and "saturates" in r.conclusion[1], r.conclusion[1])


if __name__ == "__main__":
    test_builders(); test_sets_inference(); test_sampling(); test_rules(); test_study1(); test_study2()
    print(f"\n{'ALL PREREG TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)
