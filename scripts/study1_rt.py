#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
study1_rt.py -- pre-registered Study 1 (OSF https://osf.io/rbkyv; protocol Sections 3, 6, 8, 9).
The controlled experiment of ladder_analysis.py repeated in the real-time cohort.

Primary estimand E1 = AUROC(C-PL) - AUROC(B-PL), H = 6 h, random forest, MIMIC-IV temporal test (2017-2022), stays still in
the ICU at t0 + 7 h; paired cluster bootstrap by patient (2,000 resamples); two-sided p; TOST within +/-0.02.
Secondary: all ladder designs at H = 6 and 24 h in MIMIC-IV test and eICU-CRD (S5, S6, S8); B/C with X - OD-ext; S10 = E1 by
five-fold patient-grouped cross-fitting over all MIMIC-IV years.
Design B: predictors end at t0 + 1 h.  Design C: predictors end at t0 + H + 1 h.  -P / -L / -PL: vasopressor-derived inputs,
lactate, or both removed (P + L = OD of protocol Section 5).

Usage in Colab (after rt_cohort.py and rt_features_check.py):  !cd /content/repo && python scripts/study1_rt.py
UNDER THE PROTOCOL THIS SCRIPT IS RUN ON REAL LABELS ONLY AFTER THE CODE FREEZE (release v2.0.0-prereg), ONCE.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc


def designs(feats):
    S = pc.input_sets(feats)
    press = [c for c in ["on_pressor", "s_cv", "sofa_total"] if c in feats]
    lac = [c for c in feats if c.startswith("lactate_")]
    drop = lambda cols: [c for c in feats if c not in cols]
    return {"B": ("B", feats), "C": ("C", feats),
            "B-P": ("B", drop(press)), "B-L": ("B", drop(lac)), "B-PL": ("B", drop(press + lac)),
            "C-P": ("C", drop(press)), "C-L": ("C", drop(lac)), "C-PL": ("C", drop(press + lac)),
            "B-ODext": ("B", S["X-OD-ext"]), "C-ODext": ("C", S["X-OD-ext"])}


CONTRASTS = [("C", "B"), ("C-PL", "B-PL"), ("C-P", "B-P"), ("C-L", "B-L"), ("C-ODext", "B-ODext")]


def run(m, e, feats, prov_m, prov_e, horizons=(6, 24), nboot=2000, model="RF", indicators=True, trees=500,
        crossfit=True, say=print, min_events=None):
    """m: MIMIC-IV RT frame (stay_id, subject_id, t0, outtime, shock, hours_to_shock, anchor_year_group, age, male);
    e: eICU-CRD RT frame (stay_id, t0_hr, outoffset, shock, hours_to_shock, hospitalid, age, male);
    prov_m(df, k) / prov_e(df, k): predictors with the window ending at t0 + k h (one row per stay_id)."""
    min_events = pc.MIN_EVENTS if min_events is None else min_events
    D = designs(feats)
    auroc_rows, contrast_rows, ns, primary = [], [], [], {}
    for H in horizons:
        kB, kC = 1, H + 1
        mm = m[m.outtime >= m.t0 + pd.Timedelta(hours=kC)].sort_values("stay_id").reset_index(drop=True)
        ee = e[e.outoffset >= (e.t0_hr + kC) * 60].sort_values("stay_id").reset_index(drop=True)
        Fm = {k: pc.clean(mm[["stay_id", "age", "male"]].merge(prov_m(mm, k), on="stay_id", how="left")) for k in (kB, kC)}
        Fe = {k: pc.clean(ee[["stay_id", "age", "male"]].merge(prov_e(ee, k), on="stay_id", how="left")) for k in (kB, kC)}
        for k in (kB, kC):
            assert (Fm[k].stay_id.values == mm.stay_id.values).all() and (Fe[k].stay_id.values == ee.stay_id.values).all()
        ym = ((mm.shock == 1) & (mm.hours_to_shock <= H)).astype(int).values
        ye = ((ee.shock == 1) & (ee.hours_to_shock <= H)).astype(int).values
        dev = mm.anchor_year_group.isin(pc.DEV_GROUPS).values
        parts = {"MIMIC-IV temporal test": (~dev, mm.subject_id.values), "eICU-CRD external": (None, ee.hospitalid.values)}
        for nm, (mask, _) in parts.items():
            y = ym[mask] if mask is not None else ye
            est = int(y.sum()) >= min_events
            ns.append({"H": H, "dataset": nm, "n": len(y), "events": int(y.sum()),
                       "estimable": est if est else f"no: fewer than {min_events} events (D7)"})
            say(f"H={H} {nm}: n={len(y):,} events={int(y.sum()):,}" + ("" if est else f"  -> NOT ESTIMATED (fewer than {min_events} events, D7)"))
        ns.append({"H": H, "dataset": "MIMIC-IV development", "n": int(dev.sum()), "events": int(ym[dev].sum())})
        P = {nm: {} for nm in parts}
        for code, (des, cols) in D.items():
            k = kB if des == "B" else kC
            p_te, p_ev = pc.fit_predict(Fm[k].loc[dev, cols], ym[dev], [Fm[k].loc[~dev, cols], Fe[k][cols]],
                                        model=model, seeds=(42,), indicators=indicators, trees=trees)
            P["MIMIC-IV temporal test"][code], P["eICU-CRD external"][code] = p_te, p_ev
        for nm, (mask, cl) in parts.items():
            y = ym[mask] if mask is not None else ye
            cl = cl[mask] if mask is not None else cl
            if int(y.sum()) < min_events:
                continue
            idxs = pc.boot_indices(cl, nboot, 42 + H * 7 + (0 if mask is not None else 1))
            B = {code: pc.auc_boot(y, P[nm][code], idxs) for code in D}
            for code in D:
                v = B[code][~np.isnan(B[code])]
                auroc_rows.append({"H": H, "dataset": nm, "design": code, "auroc": roc_auc_score(y, P[nm][code]),
                                   "ci95_lo": np.percentile(v, 2.5), "ci95_hi": np.percentile(v, 97.5), "n": len(y), "events": int(y.sum())})
            for a_, b_ in CONTRASTS:
                point = roc_auc_score(y, P[nm][a_]) - roc_auc_score(y, P[nm][b_])
                r = pc.summarise_diff(point, B[a_] - B[b_], nboot)
                r.update({"H": H, "dataset": nm, "contrast": f"{a_} minus {b_}",
                          "role": "PRIMARY E1" if (H == 6 and nm == "MIMIC-IV temporal test" and a_ == "C-PL") else "secondary"})
                contrast_rows.append(r)
                if r["role"] == "PRIMARY E1":
                    primary = {"estimand": "E1 = AUROC(C-PL) - AUROC(B-PL), H = 6 h, MIMIC-IV temporal test", **r,
                               "n": len(y), "events": int(y.sum())}
                    say(f"PRIMARY E1 = {point:+.4f} (95% CI {r['ci95_lo']:+.4f} to {r['ci95_hi']:+.4f}), p = {r['p_two_sided']:.4f}")
        if crossfit and H == 6:                        # S10: E1 cross-fitted over all MIMIC-IV years
            folds = np.empty(len(mm), int)
            for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(mm, ym, mm.subject_id)):
                folds[te] = f
            oof = {c: np.zeros(len(mm)) for c in ("B-PL", "C-PL")}
            for code in oof:
                des, cols = D[code]; k = kB if des == "B" else kC
                for f in range(5):
                    tr, te = folds != f, folds == f
                    oof[code][te] = pc.fit_predict(Fm[k].loc[tr, cols], ym[tr], [Fm[k].loc[te, cols]], model=model, seeds=(42,),
                                                   indicators=indicators, trees=trees)[0]
            idxs = pc.boot_indices(mm.subject_id.values, nboot, 4242)
            d = pc.auc_boot(ym, oof["C-PL"], idxs) - pc.auc_boot(ym, oof["B-PL"], idxs)
            point = roc_auc_score(ym, oof["C-PL"]) - roc_auc_score(ym, oof["B-PL"])
            r = pc.summarise_diff(point, d, nboot)
            r.update({"H": 6, "dataset": "MIMIC-IV all years, 5-fold cross-fitted", "contrast": "C-PL minus B-PL", "role": "S10"})
            contrast_rows.append(r)
            say(f"S10 (cross-fitted E1) = {point:+.4f} (95% CI {r['ci95_lo']:+.4f} to {r['ci95_hi']:+.4f}); "
                f"TOST within 0.02: {r['tost_equivalent_within_0.02']}")
    return pd.DataFrame(auroc_rows), pd.DataFrame(contrast_rows), pd.DataFrame(ns), primary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--model", default="RF", choices=["RF", "LightGBM"])
    ap.add_argument("--no_indicators", action="store_true", help="SA10: no missing-value indicators")
    ap.add_argument("--horizons", default="6,24")
    ap.add_argument("--trees", type=int, default=500, help="random-forest trees (500 in the protocol; fewer only for tests)")
    ap.add_argument("--permute_labels", action="store_true",
                    help="DRY RUN (protocol Section 12): shock labels permuted within each database (seed 2026); results are not interpretable")
    ap.add_argument("--cohort", default="primary", choices=list(pc.COHORTS),
                    help="cohort variant of protocol Section 10 (SA1, SA2, SA2ref, SA3, SA4); output folder gets its name")
    ap.add_argument("--min_events", type=int, default=pc.MIN_EVENTS, help="D7 rule (100); lower values only for synthetic tests")
    ap.add_argument("--tag", default="", help="suffix of the output folder for sensitivity runs")
    a = ap.parse_args()
    if a.cohort != "primary": a.tag = a.cohort + (("_" + a.tag) if a.tag else "")
    if a.permute_labels: a.tag = "dryrun_permuted" + (("_" + a.tag) if a.tag else "")
    RT = os.path.join(a.out, "rt_cohort"); OD = os.path.join(a.out, "study1" + (("_" + a.tag) if a.tag else "")); os.makedirs(OD, exist_ok=True)
    log = open(os.path.join(OD, "study1_log.txt"), "w")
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
    prov_m = lambda df, k: pc.features_mimic(con, df.assign(rid=df.stay_id, wend=df.t0 + pd.Timedelta(hours=k))).rename(columns={"rid": "stay_id"})
    prov_e = lambda df, k: pc.features_eicu(con, df.assign(rid=df.stay_id, wend_hr=df.t0_hr + k)).rename(columns={"rid": "stay_id"})
    say(f"Study 1: MIMIC-IV RT {len(m):,} stays | eICU-CRD RT {len(e):,} stays | {len(feats)} predictors | model {a.model} | "
        f"indicators {not a.no_indicators} | nboot {a.nboot}")
    au, co, ns, prim = run(m, e, feats, prov_m, prov_e, horizons=[int(x) for x in a.horizons.split(",")], nboot=a.nboot,
                           model=a.model, indicators=not a.no_indicators, trees=a.trees, say=say, min_events=a.min_events)
    if a.cohort != "primary" or a.permute_labels or a.tag:    # only the registered primary run carries the label PRIMARY
        co["role"] = co.role.str.replace("PRIMARY E1", f"E1 in run '{a.tag}'", regex=False); prim["run"] = a.tag
    au.to_csv(f"{OD}/study1_auroc.csv", index=False); co.to_csv(f"{OD}/study1_contrasts.csv", index=False)
    ns.to_csv(f"{OD}/study1_ns.csv", index=False); json.dump(prim, open(f"{OD}/study1_primary.json", "w"), indent=2)
    say(co[["H", "dataset", "contrast", "role", "estimate", "ci95_lo", "ci95_hi", "p_two_sided", "tost_equivalent_within_0.02"]].round(4).to_string(index=False))
    say(f"Done. Results in {OD}")


if __name__ == "__main__":
    main()
