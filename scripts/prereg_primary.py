#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prereg_primary.py -- the two co-primary hypotheses together (OSF https://osf.io/rbkyv; protocol Sections 8 and 9).
Reads study1/study1_primary.json and study2/study2_primary.json, applies Holm across H1 and H2 (family-wise alpha 0.05),
and states, for each, the conclusion that Section 9 fixed in advance.  The wording below is copied from the protocol.
Usage:  !cd /content/repo && python scripts/prereg_primary.py
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_common as pc

H1_TEXT = {"rejected": "The input-matched window effect persists when cohort entry and the index hour use only information available at the prediction time",
           "equivalent": "In the real-time cohort the input-matched window effect is within +/-0.02 of zero; the v1.3.3 residual depended on how the cohort was built",
           "inconclusive": "Inconclusive: the data neither show the effect nor exclude an effect of 0.02",
           "opposite": "Significant difference in the opposite direction (E1 < 0); H1 not supported"}
H2_TEXT = {"rejected_hd_excludes0": "Crossing onset adds discrimination beyond the outcome-defining, acid-base and haemodynamic inputs; other post-onset information contributes",
           "rejected_hd_mainly": "The onset gain is carried mainly by the haemodynamic response to treatment; post-onset windows measure recognition of treated shock, not prediction",
           "rejected_other": "Onset gain beyond the outcome-defining and acid-base inputs; the haemodynamic share is undetermined",
           "equivalent": "No concentration of discrimination at onset beyond +/-0.02: discrimination accrues gradually",
           "inconclusive": "Inconclusive",
           "opposite": ("Theta < 0 on the AUROC scale; H2 not supported. Because AUROC saturates (VALIDATION_simulations.md), a negative "
                        "Theta is not interpreted as slower accrual at onset; see Theta on the d' scale (exploratory, D2)"),
           "not_interpretable": ("Theta not interpreted (DEVIATIONS.md D1): A(-4), A(-1) and A(+2) are all below 0.60, so the models do not "
                                 "discriminate at the window ends that define Theta and the fixed-model bootstrap is not reliable")}


def decide(r, p_adj):
    if p_adj <= 0.05 and r["estimate"] > 0: return "rejected"
    if p_adj <= 0.05 and r["estimate"] < 0: return "opposite"
    return "equivalent" if r["tost_equivalent_within_0.02"] else "inconclusive"


def interpret(e1, th, th_hd):
    p = [e1["p_two_sided"], th["p_two_sided"]]
    adj = pc.holm(p)
    d1 = decide(e1, adj[0]); d2 = decide(th, adj[1])
    if not th.get("theta_interpretable", True): d2 = "not_interpretable"   # D1; Holm family unchanged (p of H2 stays in it)
    if d2 == "rejected":
        if th_hd is None: d2 = "rejected_other"
        elif th_hd["ci95_lo"] > 0: d2 = "rejected_hd_excludes0"
        elif th_hd["ci95_lo"] <= 0 <= th_hd["ci95_hi"] and th_hd["estimate"] < 0.5 * th["estimate"]: d2 = "rejected_hd_mainly"
        else: d2 = "rejected_other"
    return pd.DataFrame([
        {"hypothesis": "H1: E1 > 0", "estimate": e1["estimate"], "ci95_lo": e1["ci95_lo"], "ci95_hi": e1["ci95_hi"],
         "p_two_sided": p[0], "p_holm": adj[0], "tost_within_0.02": e1["tost_equivalent_within_0.02"], "pattern": d1, "conclusion": H1_TEXT[d1]},
        {"hypothesis": "H2: Theta > 0", "estimate": th["estimate"], "ci95_lo": th["ci95_lo"], "ci95_hi": th["ci95_hi"],
         "p_two_sided": p[1], "p_holm": adj[1], "tost_within_0.02": th["tost_equivalent_within_0.02"], "pattern": d2, "conclusion": H2_TEXT[d2]}])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project"); a = ap.parse_args()
    e1 = json.load(open(os.path.join(a.out, "study1", "study1_primary.json")))
    th = json.load(open(os.path.join(a.out, "study2", "study2_primary.json")))
    t = pd.read_csv(os.path.join(a.out, "study2", "study2_theta.csv"))
    hd = t[(t.database == "MIMIC-IV") & (t.input_set == "X-OD-ext-HD") & (t.quantity == "Theta")]
    if isinstance(th.get("theta_interpretable"), str): th["theta_interpretable"] = th["theta_interpretable"] == "True"
    res = interpret(e1, th, hd.iloc[0].to_dict() if len(hd) else None)
    dp = t[(t.database == "MIMIC-IV") & (t.input_set == "X-OD-ext") & (t.quantity.str.startswith("Theta, d'"))]
    if len(dp):
        r = dp.iloc[0]
        print(f"Exploratory (D2) Theta on the d' scale, X - OD-ext: {r.estimate:+.3f} (95% CI {r.ci95_lo:+.3f} to {r.ci95_hi:+.3f})")
    res.to_csv(os.path.join(a.out, "prereg_primary_results.csv"), index=False)
    pd.set_option("display.max_colwidth", 200); print(res.T.to_string())


if __name__ == "__main__":
    main()
