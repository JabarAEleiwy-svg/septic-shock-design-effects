#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
study2_onset.py -- pre-registered Study 2 (OSF https://osf.io/rbkyv; protocol Sections 3, 7, 8, 9, 10).
Onset-anchored window-end analysis in the real-time cohort.

Sampling (Section 7): events = RT stays with onset hour o >= 7 after t0 and still in the ICU at t0 + o + 4 h; reference hour
r = o.  For each event, 5 controls drawn without replacement from its risk set: stays in the same fold with no onset up to
t0 + r + 4 h and still in the ICU at t0 + r + 4 h (incidence-density sampling; seed derived from 42 and the event's stay_id).
Folds: patients assigned once to five folds (StratifiedGroupKFold, grouped by subject_id, stratified by ever-event); events and
controls are sampled within a fold.  The SAME sampled rows, folds and bootstrap resamples are used for every window end and input set.
Window ends: delta in {-6,-4,-2,-1,0,+1,+2,+4} h; predictors from the window of `win` hours ending at t0 + r + delta.
Models: random forest (Study 1 settings), fitted on four folds and predicting the fifth, averaged over seeds 42, 43, 44;
A(delta) = AUROC of pooled out-of-fold predictions.
PRIMARY estimand (input set X - OD-ext):  Theta = [A(+2) - A(-1)] - [A(-1) - A(-4)];  paired cluster bootstrap by patient
(2,000 resamples), two-sided p.  Secondary: Theta for the other input sets (S1, S2), components (S3), full curves (S4),
eICU-CRD replication with MIMIC-trained models (S5; bootstrap by hospital), TOST of A(-1) - A(-4) (S9).
Sensitivity switches: --win 6 (SA5), --model LightGBM (SA6), --scheme temporal (SA7), per-fold mean AUROC always reported (SA8),
--no_indicators (SA10).  Exploratory (--exploratory): fixed model trained at delta = -1; controls at random reference hours.

Usage in Colab (after rt_cohort.py and rt_features_check.py):  !cd /content/repo && python scripts/study2_onset.py
UNDER THE PROTOCOL THIS SCRIPT IS RUN ON REAL LABELS ONLY AFTER THE CODE FREEZE (release v2.0.0-prereg), ONCE.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc

DELTAS = [-6, -4, -2, -1, 0, 1, 2, 4]
PRIMARY_SET = "X-OD-ext"
THETA_DELTAS = (-4, -1, 2)
FLOOR = 0.60          # DEVIATIONS.md D1: p of Theta not interpreted if A(-4), A(-1) and A(+2) are ALL below this value
CLIP = (0.001, 0.999) # DEVIATIONS.md D2: AUROC bounded before the probit transform (bootstrap AUROC can reach 1.0)


def dprime(a):
    """d' = sqrt(2) * probit(AUROC): linear in the separation of two equal-variance normal score distributions."""
    return np.sqrt(2.0) * norm.ppf(np.clip(np.asarray(a, float), *CLIP))


def assign_folds(st, scheme, seed=42):
    """st: one row per stay (stay_id, subject_id, ever, part_hint).  crossfit -> 0..4; temporal -> 'dev'/'test'."""
    if scheme == "temporal":
        return np.where(st.anchor_year_group.isin(pc.DEV_GROUPS), 0, 1)
    f = np.empty(len(st), int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(st, st.ever, st.subject_id)):
        f[te] = k
    return f


def sample(st, ratio=5, random_time=False, seed=42):
    """Incidence-density sampling within each fold.  st needs stay_id, subject_id, o (onset hour or NaN), icu_h, fold.
    Returns rows: rid, stay_id, subject_id, r, y, fold."""
    rows = []
    for f, d in st.groupby("fold", sort=True):
        ev = d[d.o.notna() & (d.o >= 7) & (d.icu_h >= d.o + 4)].sort_values("stay_id")
        for e in ev.itertuples():
            r = int(e.o)
            risk = d[(d.o.isna() | (d.o > r + 4)) & (d.icu_h >= r + 4)]
            rng = np.random.default_rng([seed, int(e.stay_id)])
            pick = risk.iloc[rng.choice(len(risk), size=min(ratio, len(risk)), replace=False)] if len(risk) else risk
            rows.append((int(e.stay_id), int(e.subject_id), r, 1, f))
            for c in pick.itertuples():
                rr = r
                if random_time:                                     # exploratory: control reference hour uniform over its stay
                    hi = int(np.floor(c.icu_h - 4)) if np.isnan(c.o) else int(min(np.floor(c.icu_h - 4), c.o - 5))
                    rr = int(rng.integers(7, hi + 1)) if hi >= 7 else r
                rows.append((int(c.stay_id), int(c.subject_id), rr, 0, f))
    out = pd.DataFrame(rows, columns=["stay_id", "subject_id", "r", "y", "fold"])
    out.insert(0, "rid", np.arange(len(out)))
    return out


def curves(S, F, sets, folds_list, deltas, model, seeds, indicators, trees, eval_rows=None, fixed_delta=None):
    """Out-of-fold predictions for every delta and input set.  F[delta] = feature frame aligned with S (same row order).
    Returns P[(set, delta)] -> predictions aligned with S.  If fixed_delta is given, the model trained at that delta is applied
    to the features of every delta (exploratory fixed-model variant)."""
    P = {}
    y = S.y.values
    for sname, cols in sets.items():
        for f in folds_list:
            tr = (S.fold != f).values if folds_list != ["temporal"] else (S.fold == 0).values
            te = (S.fold == f).values if folds_list != ["temporal"] else (S.fold == 1).values
            train_deltas = [fixed_delta] if fixed_delta is not None else deltas
            for dt in train_deltas:
                targets = deltas if fixed_delta is not None else [dt]
                preds = pc.fit_predict(F[dt].loc[tr, cols], y[tr], [F[t].loc[te, cols] for t in targets],
                                       model=model, seeds=seeds, indicators=indicators, trees=trees)
                for t, p in zip(targets, preds):
                    P.setdefault((sname, t), np.full(len(S), np.nan))[te] = p
    return P


def evaluate(S, P, sets, deltas, clusters, nboot, seed, db, folds_list):
    """AUROC curve with CIs, Theta and components with paired bootstrap; per-fold mean AUROC (SA8)."""
    y = S.y.values; mask = ~np.isnan(P[(list(sets)[0], deltas[0])])
    idxs = pc.boot_indices(clusters[mask], nboot, seed)
    yy = y[mask]
    curve, theta = [], []
    Bs = {}
    for sname in sets:
        for dt in deltas:
            p = P[(sname, dt)][mask]
            Bs[(sname, dt)] = pc.auc_boot(yy, p, idxs)
            v = Bs[(sname, dt)][~np.isnan(Bs[(sname, dt)])]
            pf = [roc_auc_score(y[(S.fold == f).values], P[(sname, dt)][(S.fold == f).values])
                  for f in folds_list if f != "temporal" and 0 < y[(S.fold == f).values].sum() < (S.fold == f).sum()]
            curve.append({"database": db, "input_set": sname, "delta": dt, "auroc": roc_auc_score(yy, p),
                          "ci95_lo": np.percentile(v, 2.5), "ci95_hi": np.percentile(v, 97.5),
                          "per_fold_mean_auroc": float(np.mean(pf)) if pf else np.nan, "rows": int(mask.sum()), "events": int(yy.sum())})
        if all(d in deltas for d in THETA_DELTAS):
            A = {d: roc_auc_score(yy, P[(sname, d)][mask]) for d in THETA_DELTAS}
            interpretable = not all(A[d] < FLOOR for d in THETA_DELTAS)          # D1
            comps = {"onset step A(+2)-A(-1)": (A[2] - A[-1], Bs[(sname, 2)] - Bs[(sname, -1)]),
                     "pre-onset step A(-1)-A(-4)": (A[-1] - A[-4], Bs[(sname, -1)] - Bs[(sname, -4)]),
                     "Theta": ((A[2] - A[-1]) - (A[-1] - A[-4]), (Bs[(sname, 2)] - Bs[(sname, -1)]) - (Bs[(sname, -1)] - Bs[(sname, -4)]))}
            D = {d: dprime(A[d]) for d in THETA_DELTAS}; DB = {d: dprime(Bs[(sname, d)]) for d in THETA_DELTAS}
            comps["Theta, d' scale (exploratory, D2)"] = ((D[2] - D[-1]) - (D[-1] - D[-4]), (DB[2] - DB[-1]) - (DB[-1] - DB[-4]))
            for cname, (pt, d) in comps.items():
                r = pc.summarise_diff(pt, d, nboot)
                role = "secondary"
                if cname.startswith("Theta, d'"): role = "exploratory (D2)"
                elif cname == "Theta" and sname == PRIMARY_SET and db == "MIMIC-IV": role = "PRIMARY E2 (Theta)"
                elif cname == "Theta" and sname == "X": role = "S1"
                elif cname == "Theta" and sname == "X-OD-ext-HD": role = "S2"
                elif cname != "Theta": role = "S3" + (" / S9 (TOST)" if cname.startswith("pre-onset") and sname == PRIMARY_SET else "")
                if db != "MIMIC-IV" and cname == "Theta": role = "S5 replication"
                r.update({"database": db, "input_set": sname, "quantity": cname, "role": role,
                          "A_minus4": A[-4], "A_minus1": A[-1], "A_plus2": A[2],
                          "theta_interpretable": bool(interpretable), "floor_rule": f"D1: not interpretable if A(-4), A(-1), A(+2) all < {FLOOR}"})
                theta.append(r)
    return pd.DataFrame(curve), pd.DataFrame(theta)


def run(m, e, feats, prov_m, prov_e, deltas=DELTAS, nboot=2000, model="RF", seeds=(42, 43, 44), indicators=True, trees=500,
        win=24, scheme="crossfit", ratio=5, exploratory=True, do_eicu=True, say=print, min_events=None):
    """m: MIMIC-IV RT frame (stay_id, subject_id, t0, outtime, shock, hours_to_shock, anchor_year_group, age, male);
    e: eICU-CRD RT frame (stay_id, t0_hr, outoffset, shock, hours_to_shock, hospitalid, age, male);
    prov_m(rows_with_wend, win) / prov_e(rows_with_wend_hr, win): predictors keyed by rid."""
    min_events = pc.MIN_EVENTS if min_events is None else min_events
    sets = pc.input_sets(feats)
    st = m.copy()
    st["o"] = st.hours_to_shock.where(st.shock == 1)
    st["icu_h"] = (st.outtime - st.t0) / pd.Timedelta(hours=1)
    st["ever"] = st.o.notna().astype(int)
    st["fold"] = assign_folds(st, scheme)
    folds_list = sorted(st.fold.unique().tolist()) if scheme == "crossfit" else ["temporal"]
    S = sample(st, ratio)
    if S.y.sum() < min_events:
        raise SystemExit(f"STOP: MIMIC-IV has {int(S.y.sum())} sampled events, fewer than {min_events} (D7): Study 2 not estimable in this cohort.")
    say(f"Study 2 MIMIC-IV sampling ({scheme}): {int(S.y.sum()):,} events, {int((S.y == 0).sum()):,} control rows, "
        f"{S.stay_id.nunique():,} distinct stays")
    samp = [{"database": "MIMIC-IV", "fold": str(f), "events": int(d.y.sum()), "controls": int((d.y == 0).sum())} for f, d in S.groupby("fold")]
    base = S.merge(st[["stay_id", "t0", "intime", "age", "male"]], on="stay_id", how="left")
    F = {}
    for dt in deltas:
        w = base.assign(wend=base.t0 + pd.to_timedelta(base.r + dt, unit="h"))
        F[dt] = pc.clean(base[["rid", "age", "male"]].merge(prov_m(w, win), on="rid", how="left").sort_values("rid").reset_index(drop=True))
        assert (F[dt].rid.values == S.rid.values).all()
    P = curves(S, F, sets, folds_list, deltas, model, seeds, indicators, trees)
    curve, theta = evaluate(S, P, sets, deltas, S.subject_id.values, nboot, 2024, "MIMIC-IV", folds_list)
    prim = theta[theta.role == "PRIMARY E2 (Theta)"]
    primary = prim.iloc[0].to_dict() if len(prim) else {}
    if primary and not primary["theta_interpretable"]:
        say(f"D1: A(-4), A(-1), A(+2) all below {FLOOR}: the p-value of the primary Theta is NOT interpreted")
    if primary:
        say(f"PRIMARY Theta ({PRIMARY_SET}) = {primary['estimate']:+.4f} (95% CI {primary['ci95_lo']:+.4f} to "
            f"{primary['ci95_hi']:+.4f}), p = {primary['p_two_sided']:.4f}")
    expl = []
    if exploratory and scheme == "crossfit":
        Pf = curves(S, F, {PRIMARY_SET: sets[PRIMARY_SET]}, folds_list, deltas, model, seeds, indicators, trees, fixed_delta=-1)
        c, _ = evaluate(S, Pf, {PRIMARY_SET: sets[PRIMARY_SET]}, deltas, S.subject_id.values, nboot, 2025, "MIMIC-IV", folds_list)
        expl.append(c.assign(variant="fixed model trained at delta=-1 (exploratory)"))
        Sr = sample(st, ratio, random_time=True)
        br = Sr.merge(st[["stay_id", "t0", "intime", "age", "male"]], on="stay_id", how="left")
        Fr = {}
        for dt in deltas:
            w = br.assign(wend=br.t0 + pd.to_timedelta(br.r + dt, unit="h"))
            Fr[dt] = pc.clean(br[["rid", "age", "male"]].merge(prov_m(w, win), on="rid", how="left").sort_values("rid").reset_index(drop=True))
        Pr = curves(Sr, Fr, {PRIMARY_SET: sets[PRIMARY_SET]}, folds_list, deltas, model, seeds, indicators, trees)
        c, t = evaluate(Sr, Pr, {PRIMARY_SET: sets[PRIMARY_SET]}, deltas, Sr.subject_id.values, nboot, 2026, "MIMIC-IV", folds_list)
        expl.append(c.assign(variant="controls at random reference hours (exploratory)"))
    if do_eicu and e is not None and len(e):
        se = e.copy()
        se["o"] = se.hours_to_shock.where(se.shock == 1)
        se["icu_h"] = se.outoffset / 60.0 - se.t0_hr
        se["fold"] = 0
        Se = sample(se.assign(subject_id=se.stay_id), ratio)
        Se = Se.merge(se[["stay_id", "hospitalid"]], on="stay_id", how="left")
        say(f"Study 2 eICU-CRD sampling: {int(Se.y.sum()):,} events, {int((Se.y == 0).sum()):,} control rows")
        samp.append({"database": "eICU-CRD", "fold": "all", "events": int(Se.y.sum()), "controls": int((Se.y == 0).sum())})
        if Se.y.sum() < min_events:
            say(f"eICU-CRD: {int(Se.y.sum())} events, fewer than {min_events}: replication NOT ESTIMATED (D7)")
            samp[-1]["estimable"] = f"no: fewer than {min_events} events (D7)"
        else:
            be = Se.merge(se[["stay_id", "t0_hr", "age", "male"]], on="stay_id", how="left")
            Fe = {}
            for dt in deltas:
                w = be.assign(wend_hr=be.t0_hr + be.r + dt)
                Fe[dt] = pc.clean(be[["rid", "age", "male"]].merge(prov_e(w, win), on="rid", how="left").sort_values("rid").reset_index(drop=True))
            Pe = {}
            for sname, cols in sets.items():
                for dt in deltas:              # models fitted on ALL MIMIC-IV sampled rows for the same delta and input set
                    Pe[(sname, dt)] = pc.fit_predict(F[dt][cols], S.y.values, [Fe[dt][cols]], model=model, seeds=seeds,
                                                     indicators=indicators, trees=trees)[0]
            ce, te_ = evaluate(Se.assign(fold=0), Pe, sets, deltas, Se.hospitalid.values, nboot, 2027, "eICU-CRD", ["temporal"])
            curve = pd.concat([curve, ce]); theta = pd.concat([theta, te_])
    return curve, theta, pd.DataFrame(samp), (pd.concat(expl) if expl else pd.DataFrame()), primary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--model", default="RF", choices=["RF", "LightGBM"])
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--win", type=int, default=24, help="predictor window in hours (SA5: 6)")
    ap.add_argument("--scheme", default="crossfit", choices=["crossfit", "temporal"], help="SA7: temporal")
    ap.add_argument("--no_indicators", action="store_true", help="SA10")
    ap.add_argument("--no_exploratory", action="store_true")
    ap.add_argument("--skip_eicu", action="store_true")
    ap.add_argument("--trees", type=int, default=500, help="random-forest trees (500 in the protocol; fewer only for tests)")
    ap.add_argument("--permute_labels", action="store_true",
                    help="DRY RUN (protocol Section 12): shock labels permuted within each database (seed 2026); results are not interpretable")
    ap.add_argument("--cohort", default="primary", choices=list(pc.COHORTS),
                    help="cohort variant of protocol Section 10 (SA1, SA2, SA2ref, SA3, SA4); output folder gets its name")
    ap.add_argument("--min_events", type=int, default=pc.MIN_EVENTS, help="D7 rule (100); lower values only for synthetic tests")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cohort != "primary": a.tag = a.cohort + (("_" + a.tag) if a.tag else "")
    if a.cohort in ("SA1",): sys.exit("STOP: SA1 applies to Study 1 only (protocol Section 10).")
    if a.permute_labels: a.tag = "dryrun_permuted" + (("_" + a.tag) if a.tag else "")
    RT = os.path.join(a.out, "rt_cohort"); OD = os.path.join(a.out, "study2" + (("_" + a.tag) if a.tag else "")); os.makedirs(OD, exist_ok=True)
    log = open(os.path.join(OD, "study2_log.txt"), "w")
    def say(*s):
        msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()
    m, e, extra_dirs, note = pc.load_cohort(a.out, a.cohort)
    say(note)
    if a.permute_labels:                                  # labels move together (shock and onset time), stays keep their own data
        for d in (m, e):
            perm = np.random.default_rng(2026).permutation(len(d))
            d[["shock", "hours_to_shock"]] = d[["shock", "hours_to_shock"]].values[perm]
        say("*** DRY RUN WITH PERMUTED LABELS: every AUROC should be near 0.5; nothing here is a study result ***")
    fm_cols = pd.read_parquet(f"{a.out}/features_mimic.parquet").columns
    DROP = ["stay_id", "subject_id", "hadm_id", "anchor_year_group", "race", "gender", "shock", "hours_to_shock"]
    feats = [c for c in fm_cols if c not in DROP]
    con = pc.newcon(); pc.load_sources(con, a.out, RT, extra_dirs)
    prov_m = lambda w, win: pc.features_mimic(con, w, win)
    prov_e = lambda w, win: pc.features_eicu(con, w, win)
    say(f"Study 2: model {a.model} | seeds {a.seeds} | window {a.win} h | scheme {a.scheme} | indicators {not a.no_indicators} | nboot {a.nboot}")
    curve, theta, samp, expl, prim = run(m, e, feats, prov_m, prov_e, nboot=a.nboot, model=a.model,
                                         seeds=tuple(int(x) for x in a.seeds.split(",")), indicators=not a.no_indicators,
                                         win=a.win, scheme=a.scheme, exploratory=not a.no_exploratory, do_eicu=not a.skip_eicu, trees=a.trees, say=say, min_events=a.min_events)
    if a.cohort != "primary" or a.permute_labels or a.tag:    # only the registered primary run carries the label PRIMARY
        theta["role"] = theta.role.str.replace("PRIMARY E2 (Theta)", f"E2 in run '{a.tag}'", regex=False); prim["run"] = a.tag
    curve.to_csv(f"{OD}/study2_curve.csv", index=False); theta.to_csv(f"{OD}/study2_theta.csv", index=False)
    samp.to_csv(f"{OD}/study2_sampling.csv", index=False)
    if len(expl): expl.to_csv(f"{OD}/study2_exploratory.csv", index=False)
    json.dump({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in prim.items()}, open(f"{OD}/study2_primary.json", "w"), indent=2, default=str)
    say(theta[["database", "input_set", "quantity", "role", "estimate", "ci95_lo", "ci95_hi", "p_two_sided"]].round(4).to_string(index=False))
    say(f"Done. Results in {OD}")


if __name__ == "__main__":
    main()
