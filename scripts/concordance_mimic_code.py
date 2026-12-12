#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
concordance_mimic_code.py -- ancillary validation against the MIMIC Code Repository concepts (OSF https://osf.io/rbkyv;
protocol Section 10).  Descriptive only, no threshold; the study's own derivation stays the analysis definition, so nothing
here can change the cohort.  Run with the single real analysis after the code freeze.

Compared (MIMIC-IV v3.1; mimic-code tables from get_mimic_code_tables.py):
  1. Sepsis-3 membership, admission level: an adult admission with an ICU stay is a member for this study if it has an RT
     candidate stay (qualifying pair in the infection window and SOFA >= 2: cohort_rt_mimic.parquet, all rows); for mimic-code
     if one of its stays is in sepsis3 with sepsis3 = true.  2x2 table, agreement, Cohen's kappa.
  2. Suspected-infection time, stays in both: this study's def(p) of the pair that sets t0 (si_time) vs mimic-code
     suspected_infection_time: median and IQR of the absolute difference in hours; share within 1 h and within 24 h.
  3. Hourly SOFA, RT candidate stays, ICU hours (ICU admission hour to discharge, at most 168 h): this study's 24-h SOFA at hour
     hr vs mimic-code *_24hours of the row whose starttime truncated to the hour equals hr (alignment 0, pre-specified); the
     alignments -1 h and +1 h are also shown.  Spearman correlation of the total; share of stay-hours with an exact match,
     for the total and for each component.
  4. Vasopressor hours, same stay-hours: this study's any_pressor vs mimic-code vasoactive_agent (norepinephrine, epinephrine,
     dopamine, phenylephrine or vasopressin running at a non-zero rate during any part of the hour).  Agreement and kappa.
  5. --sofa_auroc (uses outcome labels; run only after the freeze): every SOFA component with exact agreement below 90% is
     named, and the AUROC of the SOFA total at t0 for shock within 6 h (MIMIC-IV temporal test, stays in the ICU at t0 + 7 h)
     is reported with this study's SOFA, with mimic-code's sofa_24hours, and with each such component replaced by mimic-code's.
Outputs (aggregated, in --out/concordance): concordance_summary.csv, concordance_sofa_components.csv, concordance_log.txt.
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc

COMP = [("s_resp", "respiration_24hours"), ("s_coag", "coagulation_24hours"), ("s_liver", "liver_24hours"),
        ("s_cv", "cardiovascular_24hours"), ("s_cns", "cns_24hours"), ("s_renal", "renal_24hours"), ("sofa", "sofa_24hours")]
PRESSORS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]


def kappa(a, b):
    a = np.asarray(a).astype(bool); b = np.asarray(b).astype(bool); n = len(a)
    po = float(np.mean(a == b)); pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan"), dict(both=int((a & b).sum()), ours_only=int((a & ~b).sum()),
                                                                       mimic_code_only=int((~a & b).sum()), neither=int((~a & ~b).sum()), n=n)


def membership(universe_hadm, ours_hadm, mc_hadm):
    u = pd.Index(pd.unique(universe_hadm))
    return kappa(u.isin(ours_hadm), u.isin(mc_hadm))


def si_difference(ours, mc):
    """ours: stay_id, si_time; mc: stay_id, suspected_infection_time"""
    j = ours.merge(mc, on="stay_id")
    d = ((j.si_time - j.suspected_infection_time).abs() / pd.Timedelta(hours=1)).dropna()
    return dict(n=len(d), median_abs_h=float(d.median()) if len(d) else np.nan, p25=float(d.quantile(.25)) if len(d) else np.nan,
                p75=float(d.quantile(.75)) if len(d) else np.nan, within_1h=float((d <= 1).mean()) if len(d) else np.nan,
                within_24h=float((d <= 24).mean()) if len(d) else np.nan)


def hourly_join(con, shift):
    """Needs tables ours(stay_id, hr, s_*, sofa, any_pressor) restricted to ICU hours and mc_sofa(stay_id, starttime, *_24hours).
    shift: hours added to the mimic-code hour before matching (0 = pre-specified alignment)."""
    cols = ", ".join(f"o.{a}, m.{b}" for a, b in COMP)
    return con.execute(f"""SELECT o.stay_id, o.hr, {cols} FROM ours o JOIN mc_sofa m
        ON m.stay_id = o.stay_id AND date_trunc('hour', m.starttime) + INTERVAL ({shift}) HOUR = o.hr""").df()


def component_agreement(j):
    rows = []
    for a, b in COMP:
        x = j[[a, b]].dropna()
        rows.append(dict(component=a, mimic_code=b, n=len(x), exact_match=float((x[a] == x[b]).mean()) if len(x) else np.nan,
                         within_1_point=float(((x[a] - x[b]).abs() <= 1).mean()) if len(x) else np.nan,
                         spearman=float(spearmanr(x[a], x[b]).correlation) if len(x) > 2 and x[a].nunique() > 1 and x[b].nunique() > 1 else np.nan))
    return pd.DataFrame(rows)


def vaso_hours(con):
    """mimic-code vasopressor flag per stay-hour of `ours`"""
    run = " OR ".join(f"coalesce(v.{p}, 0) > 0" for p in PRESSORS)
    return con.execute(f"""SELECT o.stay_id, o.hr, o.any_pressor AS ours,
               (EXISTS (SELECT 1 FROM mc_vaso v WHERE v.stay_id = o.stay_id AND ({run})
                        AND v.starttime < o.hr + INTERVAL 1 HOUR AND v.endtime > o.hr))::INT AS mc
        FROM ours o""").df()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
    ap.add_argument("--mimic_root", default="/content/mimic")
    ap.add_argument("--mc_dir", default=None, help="folder with sepsis3/sofa/vasoactive_agent parquet (default <out>/mimic_code)")
    ap.add_argument("--sofa_auroc", action="store_true", help="part 5 (uses outcome labels): only after the code freeze")
    a = ap.parse_args()
    MC = a.mc_dir or os.path.join(a.out, "mimic_code"); RT = os.path.join(a.out, "rt_cohort")
    OD = os.path.join(a.out, "concordance"); os.makedirs(OD, exist_ok=True)
    log = open(os.path.join(OD, "concordance_log.txt"), "w")
    def say(*s):
        msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()
    for f in ("sepsis3", "sofa", "vasoactive_agent"):
        if not os.path.exists(os.path.join(MC, f + ".parquet")):
            sys.exit(f"STOP: {f}.parquet not found in {MC}; run get_mimic_code_tables.py first.")
    if os.path.exists(os.path.join(MC, "mimic_code_metadata.csv")):
        say("mimic-code metadata:\n" + pd.read_csv(os.path.join(MC, "mimic_code_metadata.csv")).to_string(index=False))
    hits = glob.glob(os.path.join(a.mimic_root, "**", "icustays.csv.gz"), recursive=True)
    if len(hits) != 1: sys.exit(f"STOP: expected one icustays.csv.gz under {a.mimic_root}, found {hits}")
    base = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    P = lambda folder, name: f"{base}/{folder}/{name}.csv/{name}.csv.gz"
    con = pc.newcon(); pc.load_sources(con, a.out, RT)
    icu = con.execute(f"""SELECT i.stay_id, i.hadm_id, p.anchor_age + (year(a.admittime) - p.anchor_year) AS age
        FROM read_csv('{P('ICU','icustays')}', header=true) i JOIN read_csv('{P('Hosp','admissions')}', header=true) a USING (hadm_id)
        JOIN read_csv('{P('Hosp','patients')}', header=true) p ON p.subject_id = i.subject_id""").df()
    icu = icu[icu.age >= 18]
    rt = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet")
    s3 = pd.read_parquet(os.path.join(MC, "sepsis3.parquet"))
    s3 = s3[s3.sepsis3.astype(bool)] if "sepsis3" in s3 else s3
    s3h = s3.merge(icu[["stay_id", "hadm_id"]], on="stay_id")
    summary = []
    def add(block, measure, value):
        summary.append(dict(block=block, measure=measure, value=value))

    # 1. membership
    po, k, tab = membership(icu.hadm_id, set(rt.hadm_id), set(s3h.hadm_id))
    say(f"1. Sepsis-3 membership (admissions): agreement {po:.3f}, kappa {k:.3f}, {tab}")
    add("1 Sepsis-3 membership (admission level)", "agreement", po); add("1 Sepsis-3 membership (admission level)", "Cohen kappa", k)
    for kk, v in tab.items(): add("1 Sepsis-3 membership (admission level)", kk, v)
    # 2. suspected-infection time
    d = si_difference(rt[["stay_id", "si_time"]], s3[["stay_id", "suspected_infection_time"]])
    say(f"2. suspected-infection time, stays in both: {d}")
    for kk, v in d.items(): add("2 suspected-infection time (h)", kk, v)
    # 3. hourly SOFA, 4. vasopressor hours
    con.register("rt_df", rt[["stay_id", "intime", "outtime"]])
    con.execute("""CREATE OR REPLACE TABLE ours AS SELECT s.stay_id, s.hr, s.s_resp, s.s_coag, s.s_liver, s.s_cv, s.s_cns, s.s_renal,
                          s.sofa, s.any_pressor
                   FROM sofa s JOIN rt_df r USING (stay_id)
                   WHERE s.hr >= date_trunc('hour', r.intime) AND s.hr < r.outtime""")
    con.execute(f"CREATE OR REPLACE TABLE mc_sofa AS SELECT * FROM read_parquet('{os.path.join(MC, 'sofa.parquet')}')")
    con.execute(f"CREATE OR REPLACE TABLE mc_vaso AS SELECT * FROM read_parquet('{os.path.join(MC, 'vasoactive_agent.parquet')}')")
    n_ours = con.execute("SELECT COUNT(*) FROM ours").fetchone()[0]
    comps = []
    for shift in (0, -1, 1):
        j = hourly_join(con, shift)
        c = component_agreement(j).assign(alignment_h=shift, stay_hours_ours=n_ours, stay_hours_matched=len(j))
        comps.append(c)
        tot = c[c.component == "sofa"].iloc[0]
        say(f"3. hourly SOFA, alignment {shift:+d} h: {len(j):,} of {n_ours:,} stay-hours matched; total exact {tot.exact_match:.3f}, "
            f"Spearman {tot.spearman:.3f}")
    comps = pd.concat(comps); comps.to_csv(os.path.join(OD, "concordance_sofa_components.csv"), index=False)
    c0 = comps[comps.alignment_h == 0]
    say(c0.round(3).to_string(index=False))
    for r in c0.itertuples():
        add("3 hourly SOFA (alignment 0)", f"{r.component} exact match", r.exact_match)
        add("3 hourly SOFA (alignment 0)", f"{r.component} Spearman", r.spearman)
    low = [r.component for r in c0.itertuples() if r.component != "sofa" and r.exact_match < 0.90]
    say(f"   components with exact agreement below 90%: {low if low else 'none'}")
    add("3 hourly SOFA (alignment 0)", "components with exact agreement below 90%", ";".join(low) if low else "none")
    v = vaso_hours(con)
    po, k, tab = kappa(v.ours, v.mc)
    say(f"4. vasopressor hours: agreement {po:.3f}, kappa {k:.3f}, {tab}")
    add("4 vasopressor hours", "agreement", po); add("4 vasopressor hours", "Cohen kappa", k)
    for kk, val in tab.items(): add("4 vasopressor hours", kk, val)

    # 5. SOFA AUROC (labels; after the freeze only)
    if a.sofa_auroc:
        m = rt[rt.keep_primary].merge(pd.read_parquet(f"{RT}/static_rt_mimic.parquet")[["stay_id", "anchor_year_group"]], on="stay_id")
        m = m[(m.outtime >= m.index_time + pd.Timedelta(hours=7)) & ~m.anchor_year_group.isin(pc.DEV_GROUPS)]
        y = ((m.shock == 1) & (m.hours_to_shock <= 6)).astype(int)
        con.register("t0_df", m[["stay_id", "index_time"]])
        j = con.execute(f"""SELECT t.stay_id, o.*, {", ".join('m.' + b for _, b in COMP)} FROM t0_df t
                            LEFT JOIN ours o ON o.stay_id = t.stay_id AND o.hr = t.index_time
                            LEFT JOIN mc_sofa m ON m.stay_id = t.stay_id AND date_trunc('hour', m.starttime) = t.index_time""").df()
        j = m[["stay_id"]].assign(y=y.values).merge(j.loc[:, ~j.columns.duplicated()], on="stay_id", how="left")
        ok = j.sofa.notna() & j.sofa_24hours.notna()
        say(f"5. SOFA AUROC, H = 6 h, MIMIC-IV temporal test: {int(ok.sum()):,} of {len(j):,} stays with both scores; events {int(j.y[ok].sum())}")
        variants = {"this study's SOFA": j.sofa, "mimic-code sofa_24hours": j.sofa_24hours}
        for a_, b_ in COMP[:-1]:
            if a_ in low:
                variants[f"this study's SOFA with {a_} replaced by {b_}"] = j.sofa - j[a_] + j[b_]
        for name, sc in variants.items():
            au = roc_auc_score(j.y[ok], sc[ok]) if j.y[ok].nunique() == 2 else np.nan
            say(f"   AUROC {name}: {au:.3f}"); add("5 SOFA AUROC (labels; after the freeze)", name, au)
    pd.DataFrame(summary).to_csv(os.path.join(OD, "concordance_summary.csv"), index=False)
    say("DONE. concordance_summary.csv, concordance_sofa_components.csv and concordance_log.txt are aggregated and may be shared.")


if __name__ == "__main__":
    main()
