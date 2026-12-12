#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sensitivity_cohorts.py -- cohort and label variants for the registered sensitivity analyses (OSF https://osf.io/rbkyv;
protocol Section 10).  Run once after rt_cohort.py and rt_features_check.py.  Fits no model.

Each variant changes ONE choice of the primary real-time (RT) cohort and is written next to it, with the same columns, so
that study1_rt.py / study2_onset.py read it with --cohort <name>:

  SA1  (Study 1)  Prevalent-shock exclusion uses only data at or before t0.  A stay is excluded only if the shock rule
                  (vasopressor at hour h AND lactate > 2 within h-6 .. h+6) is already met using hours <= t0 alone.  Stays
                  whose labelled onset is at or before t0 but could not be known at t0 (the lactate that completes the rule
                  comes after t0) are kept and counted as events for every horizon (hours_to_shock <= 0).
                  -> cohort_rt_mimic_SA1.parquet, cohort_rt_eicu_SA1.parquet
  SA3  (both)     eICU-CRD infection from antibiotic plus culture only: the diagnosis route is removed (e_dx empty), all
                  other rules unchanged; t0 is recomputed, so stays may move later or leave the cohort.
                  -> cohort_rt_eicu_SA3.parquet   (needs --eicu_src)
  SA4  (both)     Strict-lactate outcome (primary_post of v1.3.3): only lactate charted in hours after t0 can qualify an
                  event.  Same cohort as the primary analysis; only the onset changes (it can move later or disappear).
                  -> cohort_rt_mimic_SA4.parquet, cohort_rt_eicu_SA4.parquet
  SA9  (both)     Date-only cultures.  Decided from the audit files of rt_cohort.py: if no specimen is date-only, no
                  midnight timestamp is treated as date-only and no pair takes its known time from a date-only record,
                  both SA9 variants are identical to the primary cohort and SA9 is reported as not applicable.
  SA2             eMAR administration times: built by rt_cohort.py --variant SA2 (it needs the raw tables).

Self-checks (the script STOPS if one fails):
  - the primary onset re-derived here from the hourly tables equals shock_time / shock_hr of the RT cohort files, and the
    hourly grids have no gaps (the +/-6-row window must be +/-6 h);
  - SA1: every stay excluded under SA1 is also excluded in the primary cohort (knowable shock is labelled shock);
  - SA3: eicu_rt() on the reloaded raw tables WITH the diagnosis route reproduces cohort_rt_eicu.parquet exactly;
  - SA4: every SA4 onset is at or after the primary onset of the same stay;
  - every variant stay has static predictors and hourly data (feature coverage), as in the primary cohort.
Outputs (in --out/rt_cohort): the parquet files above (PRIVATE, patient level); sa_flow.csv and sa_log.txt (aggregated).
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc
import outcome_definitions as od
import rt_cohort as rc


def known_onset(con, src, index, hr_is_ts):
    """First hour h <= index at which the shock rule is met using ONLY hours <= index (protocol SA1).
    src: hourly table (stay_id, hr, lactate, any_pressor); index: Series stay_id -> index hour."""
    con.register("_kidx", pd.DataFrame({"stay_id": index.index.values, "idx": index.values}))
    return con.execute(f"""SELECT stay_id, MIN(hr) AS onset FROM (
        SELECT s.stay_id, s.hr, s.any_pressor, i.idx,
               MAX(CASE WHEN s.hr <= i.idx THEN s.lactate END)
                   OVER (PARTITION BY s.stay_id ORDER BY s.hr ROWS BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS lac_win
        FROM {src} s JOIN _kidx i USING (stay_id))
        WHERE any_pressor = 1 AND hr <= idx AND lac_win > 2 GROUP BY stay_id""").df()


def sa1_frame(rt, known_ids, db):
    """Primary RT frame -> SA1 frame.  keep_primary := in ICU at the prediction time and shock NOT knowable at t0."""
    out = rt.copy()
    known = out.stay_id.isin(known_ids).values
    if db == "eICU-CRD":                       # labels re-derived so that onsets at or before t0 count as events
        out["shock"] = out.shock_hr.notna().astype(int)
        out["hours_to_shock"] = (out.shock_hr - out.t0_hr).astype(float)
    else:
        out["shock"] = out.shock_time.notna().astype(int)
    out["shock_known_at_t0"] = known
    out["keep_primary"] = out.in_icu_at_pred.values & ~known
    return out


def sa4_frame(rt, onset_post, db):
    """Primary RT frame -> SA4 frame: same stays (keep_primary unchanged), onset from the strict-lactate rule."""
    out = rt.copy()
    on = onset_post.set_index("stay_id")["onset"].reindex(out.stay_id.values)
    if db == "eICU-CRD":
        out["shock_hr"] = on.values
        out["hours_to_shock"] = (on.values - out.t0_hr.values).astype(float)
    else:
        out["shock_time"] = on.values
        out["hours_to_shock"] = (pd.Series(on.values) - pd.Series(out.index_time.values)).dt.total_seconds().values / 3600.0
    out["shock"] = pd.notna(on.values).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
    ap.add_argument("--eicu_src", default="/content/eicu/eicu-collaborative-research-database-2.0/eicu-collaborative-research-database-2.0")
    ap.add_argument("--skip_sa3", action="store_true", help="do not build SA3 (eICU-CRD raw tables not available)")
    a = ap.parse_args()
    RT = os.path.join(a.out, "rt_cohort")
    log = open(os.path.join(RT, "sa_log.txt"), "w")
    def say(*s):
        msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()
    def stop(msg):
        say("STOP: " + msg); sys.exit("STOP: " + msg)
    flow = []
    def add(variant, db, step, n):
        flow.append(dict(variant=variant, database=db, step=step, n=int(n)))

    con = pc.newcon(); pc.load_sources(con, a.out, RT)
    m = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet")
    e = pd.read_parquet(f"{RT}/cohort_rt_eicu.parquet")
    sm = pd.read_parquet(f"{RT}/static_rt_mimic.parquet", columns=["stay_id"]).stay_id
    se = pd.read_parquet(f"{RT}/static_rt_eicu.parquet", columns=["stay_id"]).stay_id
    say(f"RT cohort files: MIMIC-IV {len(m):,} rows ({int(m.keep_primary.sum()):,} primary); "
        f"eICU-CRD {len(e):,} rows ({int(e.keep_primary.sum()):,} primary)")

    # ---------------------------------------------------------------- 0. self-checks of the hourly tables and labels
    con.register("m_ids", m[["stay_id"]]); con.register("e_ids", e[["stay_id"]])
    con.execute("CREATE OR REPLACE TABLE sofa_c AS SELECT stay_id, hr, lactate, any_pressor FROM sofa WHERE stay_id IN (SELECT stay_id FROM m_ids)")
    con.execute("CREATE OR REPLACE TABLE esofa_c AS SELECT stay_id, hr, lactate, any_pressor FROM esofa WHERE stay_id IN (SELECT stay_id FROM e_ids)")
    gm, ge = od.grid_gaps(con, "sofa_c", True), od.grid_gaps(con, "esofa_c", False)
    say(f"0. hourly grid gaps: MIMIC-IV {gm}, eICU-CRD {ge} (both must be 0)")
    if gm or ge: stop("the hourly tables have gaps, so a +/-6-row window is not +/-6 h.")
    pm = od.onset_frame(con, "sofa_c", "primary", True).set_index("stay_id")["onset"]
    pe = od.onset_frame(con, "esofa_c", "primary", False).set_index("stay_id")["onset"]
    a_m = pm.reindex(m.stay_id.values).values; b_m = m.shock_time.values
    a_e = pe.reindex(e.stay_id.values).values.astype(float); b_e = e.shock_hr.values.astype(float)
    dm = int((~((pd.isna(a_m) & pd.isna(b_m)) | (a_m == b_m))).sum())
    de = int((~((np.isnan(a_e) & np.isnan(b_e)) | (a_e == b_e))).sum())
    say(f"0. primary onset re-derived from the hourly tables: differences MIMIC-IV {dm}, eICU-CRD {de} (both must be 0)")
    if dm or de: stop("the primary onset cannot be reproduced; the variants would not be comparable with the primary cohort.")
    for db, d, s in [("MIMIC-IV", m, sm), ("eICU-CRD", e, se)]:
        miss = int((~d.stay_id.isin(s)).sum())
        if miss: stop(f"{db}: {miss} cohort rows without static predictors (rerun rt_features_check.py).")
    have_m = set(con.execute("SELECT DISTINCT stay_id FROM chart_sub").df().stay_id)
    have_e = set(con.execute("SELECT DISTINCT stay_id FROM vitp").df().stay_id) | set(con.execute("SELECT DISTINCT stay_id FROM vita").df().stay_id)

    def coverage(db, ids_primary, ids_added, have):
        cp = float(np.mean([i in have for i in ids_primary])) if len(ids_primary) else float("nan")
        ca = float(np.mean([i in have for i in ids_added])) if len(ids_added) else float("nan")
        say(f"   {db} vital-sign coverage: primary stays {cp:.3f}; stays added by the variant {ca:.3f} (n = {len(ids_added):,})")
        if len(ids_added) and ca < cp - 0.05:
            stop(f"{db}: stays added by the variant lack vital-sign data; their subsets were not extracted.")

    # ---------------------------------------------------------------- SA1
    say("SA1. prevalent-shock exclusion from data at or before t0 (Study 1)")
    km = known_onset(con, "sofa_c", m.set_index("stay_id").index_time, True)
    ke = known_onset(con, "esofa_c", e.set_index("stay_id").t0_hr, False)
    for db, d, k in [("MIMIC-IV", m, km), ("eICU-CRD", e, ke)]:
        bad = int((~d.set_index("stay_id").loc[k.stay_id, "shock_at_or_before_t0"]).sum()) if len(k) else 0
        if bad: stop(f"{db}: {bad} stays with shock knowable at t0 are not labelled shock at or before t0.")
    m1, e1 = sa1_frame(m, set(km.stay_id), "MIMIC-IV"), sa1_frame(e, set(ke.stay_id), "eICU-CRD")
    for db, d0, d1, have in [("MIMIC-IV", m, m1, have_m), ("eICU-CRD", e, e1, have_e)]:
        added = d1.loc[d1.keep_primary & ~d0.keep_primary.values, "stay_id"]
        lost = int((d0.keep_primary.values & ~d1.keep_primary.values).sum())
        if lost: stop(f"{db}: SA1 removed {lost} primary stays; it can only add stays.")
        k1 = d1[d1.keep_primary]
        add("SA1", db, "in ICU at the prediction time", int(d0.in_icu_at_pred.sum()))
        add("SA1", db, "excluded in the primary cohort: labelled onset at or before t0", int((d0.in_icu_at_pred & d0.shock_at_or_before_t0).sum()))
        add("SA1", db, "excluded under SA1: shock knowable from data at or before t0", int((d1.in_icu_at_pred & d1.shock_known_at_t0).sum()))
        add("SA1", db, "kept under SA1 although labelled onset at or before t0 (events for every horizon)", len(added))
        add("SA1", db, "SA1 cohort", len(k1))
        add("SA1", db, "SA1 events at H = 6 h", int(((k1.shock == 1) & (k1.hours_to_shock <= 6)).sum()))
        add("SA1", db, "primary events at H = 6 h", int(((d0[d0.keep_primary].shock == 1) & (d0[d0.keep_primary].hours_to_shock <= 6)).sum()))
        say(f"   {db}: primary {int(d0.keep_primary.sum()):,} -> SA1 {len(k1):,} stays ({len(added):,} added)")
        coverage(db, d0.loc[d0.keep_primary, "stay_id"], added, have)
    m1.to_parquet(f"{RT}/cohort_rt_mimic_SA1.parquet", index=False); e1.to_parquet(f"{RT}/cohort_rt_eicu_SA1.parquet", index=False)

    # ---------------------------------------------------------------- SA4
    say("SA4. strict-lactate outcome: only lactate from hours after t0 can qualify an event")
    qm = od.onset_frame(con, "sofa_c", "primary_post", True, index=m.set_index("stay_id").index_time)
    qe = od.onset_frame(con, "esofa_c", "primary_post", False, index=e.set_index("stay_id").t0_hr)
    m4, e4 = sa4_frame(m, qm, "MIMIC-IV"), sa4_frame(e, qe, "eICU-CRD")
    for db, d0, d4 in [("MIMIC-IV", m, m4), ("eICU-CRD", e, e4)]:
        k0, k4 = d0[d0.keep_primary], d4[d4.keep_primary]
        both = k0.shock.values.astype(bool) & k4.shock.values.astype(bool)
        if (k4.shock.values.astype(bool) & ~k0.shock.values.astype(bool)).any() or (k4.hours_to_shock.values[both] < k0.hours_to_shock.values[both] - 1e-9).any():
            stop(f"{db}: an SA4 onset precedes the primary onset; the strict rule must be stricter.")
        if (k4.hours_to_shock.dropna() <= 0).any(): stop(f"{db}: SA4 onset at or before t0.")
        add("SA4", db, "cohort (unchanged)", len(k4))
        add("SA4", db, "primary events (any time after t0)", int(k0.shock.sum()))
        add("SA4", db, "SA4 events (any time after t0)", int(k4.shock.sum()))
        add("SA4", db, "events lost under SA4", int((k0.shock.values.astype(bool) & ~k4.shock.values.astype(bool)).sum()))
        add("SA4", db, "events whose onset moved later", int((both & (k4.hours_to_shock.values > k0.hours_to_shock.values + 1e-9)).sum()))
        add("SA4", db, "SA4 events at H = 6 h", int(((k4.shock == 1) & (k4.hours_to_shock <= 6)).sum()))
        add("SA4", db, "SA4 Study 2 events (onset >= 7 h)", int(((k4.shock == 1) & (k4.hours_to_shock >= 7)).sum()))
        say(f"   {db}: events {int(k0.shock.sum()):,} (primary) -> {int(k4.shock.sum()):,} (SA4)")
    m4.to_parquet(f"{RT}/cohort_rt_mimic_SA4.parquet", index=False); e4.to_parquet(f"{RT}/cohort_rt_eicu_SA4.parquet", index=False)

    # ---------------------------------------------------------------- SA3
    if a.skip_sa3:
        say("SA3. skipped (--skip_sa3)")
    else:
        say("SA3. eICU-CRD infection from antibiotic plus culture only (diagnosis route removed)")
        if not os.path.exists(os.path.join(a.eicu_src, "patient.csv.gz")):
            stop(f"eICU-CRD raw tables not found in {a.eicu_src} (needed for SA3; or run with --skip_sa3).")
        sofa_e = os.path.join(a.out, "sofa_hourly_eicu.parquet")
        rc.load_eicu_raw(con, a.eicu_src, sofa_e, use_dx=True); rc.eicu_rt(con)
        chk = rc.eicu_frame(con)
        mm = e[["stay_id", "t0_hr", "keep_primary"]].merge(chk[["stay_id", "t0_hr", "keep_primary"]], on="stay_id", how="outer",
                                                          suffixes=("_f", "_n"), indicator=True)
        d = int((mm._merge != "both").sum() + (mm.t0_hr_f != mm.t0_hr_n)[mm._merge == "both"].sum()
                + (mm.keep_primary_f != mm.keep_primary_n)[mm._merge == "both"].sum())
        say(f"   reproduction of cohort_rt_eicu.parquet from the raw tables: differences {d} (must be 0)")
        if d: stop("the eICU-CRD RT cohort cannot be reproduced from the raw tables.")
        n_dx = con.execute("SELECT COUNT(*) FROM e_dx").fetchone()[0]
        rc.load_eicu_raw(con, a.eicu_src, sofa_e, use_dx=False); rc.eicu_rt(con)
        e3 = rc.eicu_frame(con)
        if not set(e3.stay_id) <= set(e.stay_id): stop("SA3 produced stays that are not RT candidates.")
        x = e[e.keep_primary][["stay_id", "t0_hr"]].merge(e3[e3.keep_primary][["stay_id", "t0_hr"]], on="stay_id", how="outer",
                                                          suffixes=("_p", "_s"), indicator=True)
        add("SA3", "eICU-CRD", "diagnosis records removed", n_dx)
        add("SA3", "eICU-CRD", "primary cohort", int(e.keep_primary.sum()))
        add("SA3", "eICU-CRD", "SA3 cohort", int(e3.keep_primary.sum()))
        add("SA3", "eICU-CRD", "stays in primary only", int((x._merge == "left_only").sum()))
        add("SA3", "eICU-CRD", "stays in SA3 only", int((x._merge == "right_only").sum()))
        add("SA3", "eICU-CRD", "stays in both with t0 later under SA3", int(((x.t0_hr_s > x.t0_hr_p) & (x._merge == "both")).sum()))
        add("SA3", "eICU-CRD", "SA3 events (any time after t0)", int(e3[e3.keep_primary].shock.sum()))
        add("SA3", "eICU-CRD", "SA3 hospitals", int(e3[e3.keep_primary].hospitalid.nunique()))
        say(f"   eICU-CRD: primary {int(e.keep_primary.sum()):,} -> SA3 {int(e3.keep_primary.sum()):,} stays")
        coverage("eICU-CRD", e.loc[e.keep_primary, "stay_id"], e3.loc[e3.keep_primary & ~e3.stay_id.isin(e[e.keep_primary].stay_id), "stay_id"], have_e)
        e3.to_parquet(f"{RT}/cohort_rt_eicu_SA3.parquet", index=False)

    # ---------------------------------------------------------------- SA9
    say("SA9. date-only cultures")
    try:
        dto = pd.read_csv(f"{RT}/rt_dateonly.csv").iloc[0]; aud = pd.read_csv(f"{RT}/rt_timestamp_audit.csv")
        flags = aud.midnight_treated_as_date_only.dropna().astype(str).str.lower().eq("true").any() if "midnight_treated_as_date_only" in aud else False
        n_do = int(dto.date_only_specimens) + int(dto.pairs_known_time_from_date_only_record) + int(dto.rt_stays_t0_set_by_date_only_pair)
        if n_do == 0 and not flags:
            say("   no date-only specimen, no midnight flag, no pair or t0 set by a date-only record: SA9(a) and SA9(b) are "
                "identical to the primary cohort -> SA9 not applicable (reported as such)")
            add("SA9", "MIMIC-IV", "records that SA9 would change", 0)
        else:
            say(f"   date-only records present ({n_do}; midnight flag {flags}): SA9 must be built before the freeze")
            add("SA9", "MIMIC-IV", "records that SA9 would change", n_do)
    except FileNotFoundError:
        say("   rt_dateonly.csv / rt_timestamp_audit.csv not found: SA9 status unknown")

    pd.DataFrame(flow).to_csv(f"{RT}/sa_flow.csv", index=False)
    say(pd.DataFrame(flow).to_string(index=False))
    say("DONE. Share sa_flow.csv and sa_log.txt only; the parquet files are patient level and private.")


if __name__ == "__main__":
    main()
