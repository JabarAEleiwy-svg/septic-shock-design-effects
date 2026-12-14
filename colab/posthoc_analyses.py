"""posthoc_analyses.py -- analyses added AFTER the single registered run (DEVIATIONS.md D10 and D11).  Frozen code unchanged.

Every function of the frozen release (scripts/*.py, SHA-256 checked before anything runs) is IMPORTED, never edited.  Outputs are
aggregated only (no patient-level rows) and go to <out>/posthoc_<part>/.

  --part s7          Registered secondary estimand S7 (protocol Section 3), not implemented in the frozen code (D10):
                     landmark random-forest AUROC and AUPRC (design B, all 77 inputs) with the registered comparators: a seven-variable
                     logistic model (age, male, SOFA total, last lactate, minimum MAP, last creatinine, vasopressor; v1.3.3
                     extended_analysis_v3.py), lactate alone and SOFA alone.  H = 6 h (S7 horizon of Study 1) and 24 h.
                     CHECK: the random forest must reproduce the registered design-B AUROC (study1/study1_auroc.csv) within 0.002.
  --part continuous  POST HOC (D11): E1 under repeated-landmark evaluation.  Landmarks j = 0, step, ..., max_h hours after t0; at
                     landmark j a stay is at risk if it has no onset up to t0 + j h and is in the ICU at t0 + j + H + 1 h; event if onset
                     falls in (t0 + j, t0 + j + H].  Design B: window ends at t0 + j + 1 h; design C: at t0 + j + H + 1 h; -PL as Study 1.
                     Models fitted on development-year rows, evaluated on temporal-test rows and on eICU-CRD; AUROC pooled over
                     landmarks; paired cluster bootstrap by patient (hospital in eICU-CRD).
                     CHECK: landmark 0 must contain exactly the stays of the registered Study 1 analysis set (study1/study1_ns.csv).
  --part theta_cv    POST HOC (D11): Theta with training and partition variability.  The registered estimator (Study 2: five folds,
                     incidence-density sampling, three training seeds averaged) is repeated R times with new fold partitions and new
                     seed triples.  Within-repetition variance: cluster bootstrap; between-repetition variance: spread of the R
                     estimates; combined with Rubin's rules (T = W + (1 + 1/R) B, t reference with Barnard-Rubin df).
                     Default input set: X-OD-ext (the primary estimand).
                     CHECK: a first run with the registered folds (seed 42) and seeds 42-44 must reproduce the registered Theta
                     (study2/study2_primary.json) within 0.002.
  --part versions    Records the Python and package versions of this runtime (feedback: software versions).

Usage in Colab:  !cd /content/repo && python colab/posthoc_analyses.py --part s7     (run_posthoc.py runs all parts in order)
"""
import argparse, glob, hashlib, json, os, platform, sys
import numpy as np, pandas as pd

REPO = os.environ.get("RT_REPO", "/content/repo")
sys.path.insert(0, os.path.join(REPO, "scripts"))
FROZEN = "7de74a7ffe8363942b60ec8f2b3c15691603af07f9fd3341dbe00dfffabbad60"
TOL = 0.002          # one tenth of the SESOI; re-runs agree to about 1e-4 (D9)


# ------------------------------------------------------------------------------------------------ helpers
def frozen_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(REPO, "scripts", "*.py"))):
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()


def cluster_weights(clusters, nb, seed):
    """Cluster bootstrap as multiplicity weights per row (equivalent to resampling whole clusters with replacement)."""
    codes, _ = pd.factorize(pd.Series(clusters)); G = codes.max() + 1; rng = np.random.default_rng(seed)
    for _ in range(nb):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G)
        yield cnt[codes].astype(float)


class FastAUC:
    """Weighted AUROC (ties count one half) in O(n) per bootstrap replicate after one np.unique per score vector."""
    def __init__(self, y, p):
        self.y = np.asarray(y, float); self.vals, self.inv = np.unique(np.asarray(p, float), return_inverse=True)
    def __call__(self, w=None):
        w = np.ones_like(self.y) if w is None else w
        pos = np.bincount(self.inv, weights=w * self.y, minlength=len(self.vals))
        neg = np.bincount(self.inv, weights=w * (1 - self.y), minlength=len(self.vals))
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0: return np.nan
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def weighted_ap(y, p, w):
    """Weighted average precision (AUPRC), as sklearn.metrics.average_precision_score with sample_weight."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p, sample_weight=w)) if (w * y).sum() > 0 else np.nan


def summarise(point, boot):
    v = np.asarray(boot, float); v = v[~np.isnan(v)]
    lo, hi = np.percentile(v, [2.5, 97.5]); p = max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / len(v))
    return dict(estimate=float(point), ci95_lo=float(lo), ci95_hi=float(hi), p_two_sided=float(p), n_boot_valid=int(len(v)))


def setup(a, part):
    import prereg_common as pc
    OD = os.path.join(a.out, "posthoc_" + part); os.makedirs(OD, exist_ok=True)
    log = open(os.path.join(OD, f"posthoc_{part}_log.txt"), "w")
    def say(*s):
        m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
    say(f"POST-HOC part '{part}' (DEVIATIONS.md D10/D11); frozen code SHA-256 {frozen_hash()}")
    m, e, extra, note = pc.load_cohort(a.out, "primary"); say(note)
    fm_cols = pd.read_parquet(f"{a.out}/features_mimic.parquet").columns
    DROP = ["stay_id", "subject_id", "hadm_id", "anchor_year_group", "race", "gender", "shock", "hours_to_shock"]
    feats = [c for c in fm_cols if c not in DROP]
    con = pc.newcon(); pc.load_sources(con, a.out, os.path.join(a.out, "rt_cohort"), extra)
    return pc, OD, say, m, e, feats, con


# ------------------------------------------------------------------------------------------------ part S7 (registered; D10)
def part_s7(a):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score
    pc, OD, say, m, e, feats, con = setup(a, "s7")
    reg = pd.read_csv(os.path.join(a.out, "study1", "study1_auroc.csv"))
    prov_m = lambda df, k: pc.features_mimic(con, df.assign(rid=df.stay_id, wend=df.t0 + pd.Timedelta(hours=k))).rename(columns={"rid": "stay_id"})
    prov_e = lambda df, k: pc.features_eicu(con, df.assign(rid=df.stay_id, wend_hr=df.t0_hr + k)).rename(columns={"rid": "stay_id"})
    core = [c for c in ["age", "male", "sofa_total", "lactate_last", "map_min", "creat_last", "on_pressor"] if c in feats]
    say(f"S7 comparators: seven-variable logistic on {core}; lactate alone (lactate_last, development median imputed); "
        f"SOFA alone (sofa_total, missing = 0); random forest = design B with all {len(feats)} inputs")
    rows, diffs, checks = [], [], []
    for H in (6, 24):
        kC = H + 1
        mm = m[m.outtime >= m.t0 + pd.Timedelta(hours=kC)].sort_values("stay_id").reset_index(drop=True)
        ee = e[e.outoffset >= (e.t0_hr + kC) * 60].sort_values("stay_id").reset_index(drop=True)
        Fm = pc.clean(mm[["stay_id", "age", "male"]].merge(prov_m(mm, 1), on="stay_id", how="left"))
        Fe = pc.clean(ee[["stay_id", "age", "male"]].merge(prov_e(ee, 1), on="stay_id", how="left"))
        ym = ((mm.shock == 1) & (mm.hours_to_shock <= H)).astype(int).values
        ye = ((ee.shock == 1) & (ee.hours_to_shock <= H)).astype(int).values
        dev = mm.anchor_year_group.isin(pc.DEV_GROUPS).values
        rf_te, rf_ev = pc.fit_predict(Fm.loc[dev, feats], ym[dev], [Fm.loc[~dev, feats], Fe[feats]], seeds=(42,), trees=a.trees)
        lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        lr.fit(Fm.loc[dev, core], ym[dev])
        med = Fm.loc[dev, feats].median()
        P = {"MIMIC-IV temporal test": dict(y=ym[~dev], cl=mm.subject_id.values[~dev], F=Fm.loc[~dev], RF=rf_te),
             "eICU-CRD external": dict(y=ye, cl=ee.hospitalid.values, F=Fe, RF=rf_ev)}
        for ds, d in P.items():
            preds = {"Random forest, design B (77 inputs)": d["RF"],
                     "Seven-variable logistic": lr.predict_proba(d["F"][core])[:, 1],
                     "Lactate alone": d["F"].lactate_last.fillna(med.lactate_last).values.astype(float),
                     "SOFA alone": d["F"].sofa_total.fillna(0).values.astype(float)}
            for k in list(preds):                      # a comparator without values is dropped and logged, never imputed further
                if not np.isfinite(preds[k]).all():
                    say(f"H={H} {ds}: comparator '{k}' has missing values after the registered imputation (e.g. no lactate in the "
                        f"development data); it is not reported"); preds.pop(k)
            y = d["y"]; ev = int(y.sum())
            r0 = reg[(reg.H == H) & (reg.dataset == ds) & (reg.design == "B")]
            if len(r0):
                got = roc_auc_score(y, preds["Random forest, design B (77 inputs)"]); want = float(r0.auroc.iloc[0])
                ok = abs(got - want) <= TOL; checks.append(dict(H=H, dataset=ds, registered_B_auroc=want, reproduced=got, ok=ok))
                say(f"CHECK H={H} {ds}: design-B AUROC {got:.5f} vs registered {want:.5f} -> {'OK' if ok else 'MISMATCH'}")
                if not ok and not a.test_mode:
                    sys.exit("STOP: the S7 random forest does not reproduce the registered design-B AUROC; nothing is reported.")
            if ev < a.min_events:
                say(f"H={H} {ds}: {ev} events < {a.min_events}: not estimated (D7)"); continue
            fa = {k: FastAUC(y, p) for k, p in preds.items()}
            BA = {k: [] for k in preds}; BP = {k: [] for k in preds}
            for w in cluster_weights(d["cl"], a.nboot, 700 + H):
                for k, p in preds.items():
                    BA[k].append(fa[k](w)); BP[k].append(weighted_ap(y, p, w))
            for k, p in preds.items():
                va, vp = np.array(BA[k]), np.array(BP[k])
                rows.append(dict(H=H, dataset=ds, model=k, n=len(y), events=ev, prevalence=ev / len(y),
                                 auroc=roc_auc_score(y, p), auroc_lo=np.nanpercentile(va, 2.5), auroc_hi=np.nanpercentile(va, 97.5),
                                 auprc=average_precision_score(y, p), auprc_lo=np.nanpercentile(vp, 2.5), auprc_hi=np.nanpercentile(vp, 97.5)))
                if k.startswith("Random forest"): continue
                r = summarise(roc_auc_score(y, preds["Random forest, design B (77 inputs)"]) - roc_auc_score(y, p),
                              np.array(BA["Random forest, design B (77 inputs)"]) - va)
                diffs.append(dict(H=H, dataset=ds, contrast=f"Random forest minus {k} (AUROC)", **r))
            say(f"H={H} {ds}: n={len(y):,} events={ev:,} done")
    out = pd.DataFrame(rows); dd = pd.DataFrame(diffs)
    out.to_csv(f"{OD}/s7_performance.csv", index=False); dd.to_csv(f"{OD}/s7_differences.csv", index=False)
    pd.DataFrame(checks).to_csv(f"{OD}/s7_checks.csv", index=False)
    say("\nS7 (registered secondary estimand; computed after the run, D10)\n" + out.round(3).to_string(index=False))
    say("\n" + dd.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part continuous (post hoc; D11)
def landmarks_mimic(m, H, step, max_h):
    st = m.copy(); st["o"] = st.hours_to_shock.where(st.shock == 1); st["icu_h"] = (st.outtime - st.t0) / pd.Timedelta(hours=1)
    out = []
    for j in range(0, max_h + 1, step):
        at = st[(st.o.isna() | (st.o > j)) & (st.icu_h >= j + H + 1)]
        out.append(at.assign(j=j, y=((at.o.notna()) & (at.o <= j + H)).astype(int)))
    L = pd.concat(out, ignore_index=True); L.insert(0, "rid", np.arange(len(L))); return L


def landmarks_eicu(e, H, step, max_h):
    st = e.copy(); st["o"] = st.hours_to_shock.where(st.shock == 1); st["icu_h"] = st.outoffset / 60.0 - st.t0_hr
    out = []
    for j in range(0, max_h + 1, step):
        at = st[(st.o.isna() | (st.o > j)) & (st.icu_h >= j + H + 1)]
        out.append(at.assign(j=j, y=((at.o.notna()) & (at.o <= j + H)).astype(int)))
    L = pd.concat(out, ignore_index=True); L.insert(0, "rid", np.arange(len(L))); return L


def part_continuous(a):
    from sklearn.metrics import roc_auc_score
    import study1_rt
    pc, OD, say, m, e, feats, con = setup(a, "continuous")
    H = 6; D = study1_rt.designs(feats); codes = ["B", "C", "B-PL", "C-PL"]
    Lm = landmarks_mimic(m, H, a.step, a.max_h); Le = landmarks_eicu(e, H, a.step, a.max_h)
    ns1 = pd.read_csv(os.path.join(a.out, "study1", "study1_ns.csv"))
    dev_stays = m.anchor_year_group.isin(pc.DEV_GROUPS)
    j0 = Lm[Lm.j == 0]; n_test0 = int((~j0.anchor_year_group.isin(pc.DEV_GROUPS)).sum())
    want = ns1[(ns1.H == H) & (ns1.dataset == "MIMIC-IV temporal test")]
    if len(want):
        ok = n_test0 == int(want.n.iloc[0]); say(f"CHECK landmark 0 = registered Study 1 test set: {n_test0:,} vs {int(want.n.iloc[0]):,} -> {'OK' if ok else 'MISMATCH'}")
        if not ok and not a.test_mode: sys.exit("STOP: landmark 0 does not reproduce the registered Study 1 analysis set.")
    say(f"landmarks every {a.step} h from 0 to {a.max_h} h; MIMIC-IV rows {len(Lm):,} ({Lm.stay_id.nunique():,} stays, {int(Lm.y.sum()):,} event rows); "
        f"eICU-CRD rows {len(Le):,} ({Le.stay_id.nunique():,} stays, {int(Le.y.sum()):,} event rows)")
    F = {}
    for des, k in (("B", 1), ("C", H + 1)):
        w = Lm.assign(wend=Lm.t0 + pd.to_timedelta(Lm.j + k, unit="h"))
        F[("m", des)] = pc.clean(Lm[["rid", "age", "male"]].merge(pc.features_mimic(con, w), on="rid", how="left").sort_values("rid").reset_index(drop=True))
        we = Le.assign(wend_hr=Le.t0_hr + Le.j + k)
        F[("e", des)] = pc.clean(Le[["rid", "age", "male"]].merge(pc.features_eicu(con, we), on="rid", how="left").sort_values("rid").reset_index(drop=True))
        say(f"features design {des} built")
    dev = Lm.anchor_year_group.isin(pc.DEV_GROUPS).values; ym = Lm.y.values; ye = Le.y.values
    P = {"MIMIC-IV temporal test": {}, "eICU-CRD external": {}}
    for c in codes:
        des, cols = D[c]
        pt, pe = pc.fit_predict(F[("m", des)].loc[dev, cols], ym[dev], [F[("m", des)].loc[~dev, cols], F[("e", des)][cols]], seeds=(42,), trees=a.trees)
        P["MIMIC-IV temporal test"][c], P["eICU-CRD external"][c] = pt, pe; say(f"model {c} fitted")
    sets = {"MIMIC-IV temporal test": (ym[~dev], Lm.subject_id.values[~dev], Lm.j.values[~dev]),
            "eICU-CRD external": (ye, Le.hospitalid.values, Le.j.values)}
    nstays = {"MIMIC-IV temporal test": Lm.stay_id[~dev].nunique(), "eICU-CRD external": Le.stay_id.nunique()}
    au, co, byj = [], [], []
    for ds, (y, cl, jj) in sets.items():
        ev = int(y.sum())
        if ev < a.min_events: say(f"{ds}: {ev} event rows < {a.min_events}: not estimated (D7)"); continue
        fa = {c: FastAUC(y, P[ds][c]) for c in codes}; B = {c: [] for c in codes}
        for w in cluster_weights(cl, a.nboot, 900 + len(ds)):
            for c in codes: B[c].append(fa[c](w))
        B = {c: np.array(v) for c, v in B.items()}
        for c in codes:
            au.append(dict(dataset=ds, design=c, auroc=fa[c](), ci95_lo=np.nanpercentile(B[c], 2.5), ci95_hi=np.nanpercentile(B[c], 97.5),
                           rows=len(y), event_rows=ev, stays=int(nstays[ds])))
        for x, z in (("C", "B"), ("C-PL", "B-PL")):
            r = summarise(fa[x]() - fa[z](), B[x] - B[z])
            co.append(dict(dataset=ds, contrast=f"{x} minus {z}", role="post hoc (D11)" + (": E1 analogue" if x == "C-PL" else ""), **r))
        for j in sorted(np.unique(jj)):
            s = jj == j
            if a.min_events <= y[s].sum() < s.sum() and y[s].sum() > 0:     # D7 applies to every reported estimate
                byj.append(dict(dataset=ds, landmark_h=int(j), rows=int(s.sum()), event_rows=int(y[s].sum()),
                                C_PL_minus_B_PL=roc_auc_score(y[s], P[ds]["C-PL"][s]) - roc_auc_score(y[s], P[ds]["B-PL"][s]),
                                C_minus_B=roc_auc_score(y[s], P[ds]["C"][s]) - roc_auc_score(y[s], P[ds]["B"][s])))
        say(f"{ds}: rows {len(y):,}, event rows {ev:,} done")
    au, co, byj = pd.DataFrame(au), pd.DataFrame(co), pd.DataFrame(byj)
    au.to_csv(f"{OD}/continuous_auroc.csv", index=False); co.to_csv(f"{OD}/continuous_contrasts.csv", index=False)
    byj.to_csv(f"{OD}/continuous_by_landmark.csv", index=False)
    say("\nCONTINUOUS (repeated-landmark) EVALUATION, H = 6 h -- POST HOC (D11)\n" + au.round(4).to_string(index=False))
    say("\n" + co.round(4).to_string(index=False)); say("\nby landmark (point estimates)\n" + byj.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part theta_cv (post hoc; D11)
def part_theta_cv(a):
    from scipy.stats import t as tdist
    import study2_onset as s2
    pc, OD, say, m, e, feats, con = setup(a, "theta_cv")
    allsets = pc.input_sets(feats); sets = {k: allsets[k] for k in a.theta_sets.split(",")}
    deltas = [-4, -1, 2]
    st = m.copy(); st["o"] = st.hours_to_shock.where(st.shock == 1); st["icu_h"] = (st.outtime - st.t0) / pd.Timedelta(hours=1)
    st["ever"] = st.o.notna().astype(int)
    reg = json.load(open(os.path.join(a.out, "study2", "study2_primary.json")))
    runs = [("registered", 42, (42, 43, 44))] + [(f"rep{r + 1:02d}", 1000 + r, (100 + 3 * r, 101 + 3 * r, 102 + 3 * r)) for r in range(a.reps)]
    rows = []
    done_f = os.path.join(OD, "theta_cv_reps.csv")
    if os.path.exists(done_f):
        rows = pd.read_csv(done_f).to_dict("records"); say(f"resuming: {len(rows)} rows already done")
    for name, fseed, seeds in runs:
        if any(r["run"] == name for r in rows): say(f"finished {name}"); continue
        st["fold"] = s2.assign_folds(st, "crossfit", seed=fseed); folds_list = sorted(st.fold.unique().tolist())
        S = s2.sample(st, 5, seed=42)
        base = S.merge(st[["stay_id", "t0", "intime", "age", "male"]], on="stay_id", how="left")
        F = {}
        for dt in deltas:
            w = base.assign(wend=base.t0 + pd.to_timedelta(base.r + dt, unit="h"))
            F[dt] = pc.clean(base[["rid", "age", "male"]].merge(pc.features_mimic(con, w, 24), on="rid", how="left").sort_values("rid").reset_index(drop=True))
        P = s2.curves(S, F, sets, folds_list, deltas, "RF", seeds, True, a.trees)
        y = S.y.values; fa = {(s, d): FastAUC(y, P[(s, d)]) for s in sets for d in deltas}
        boot = {s: [] for s in sets}
        for w in cluster_weights(S.subject_id.values, a.nboot, 5000 + fseed):
            for s in sets:
                A = {d: fa[(s, d)](w) for d in deltas}; boot[s].append((A[2] - A[-1]) - (A[-1] - A[-4]))
        for s in sets:
            A = {d: fa[(s, d)]() for d in deltas}; th = (A[2] - A[-1]) - (A[-1] - A[-4]); b = np.array(boot[s])
            rows.append(dict(run=name, fold_seed=fseed, seeds=" ".join(map(str, seeds)), input_set=s, events=int(y.sum()),
                             control_rows=int((y == 0).sum()), A_minus4=A[-4], A_minus1=A[-1], A_plus2=A[2], theta=th,
                             boot_var=float(np.nanvar(b, ddof=1)), ci95_lo=float(np.nanpercentile(b, 2.5)), ci95_hi=float(np.nanpercentile(b, 97.5))))
            if name == "registered" and s == "X-OD-ext":
                ok = abs(th - reg["estimate"]) <= TOL
                say(f"CHECK registered folds and seeds: Theta {th:.5f} vs registered {reg['estimate']:.5f} -> {'OK' if ok else 'MISMATCH'}")
                if not ok and not a.test_mode:
                    pd.DataFrame(rows).to_csv(done_f, index=False)
                    sys.exit("STOP: the registered Theta is not reproduced; the repetitions are not run.")
        pd.DataFrame(rows).to_csv(done_f, index=False)
        say(f"{name}: " + ", ".join(f"{r['input_set']} {r['theta']:+.4f}" for r in rows if r["run"] == name))
    R = pd.DataFrame(rows); reps = R[R.run != "registered"]; summ = []
    for s in sets:
        q = reps[reps.input_set == s]; k = len(q)
        if k < 2: continue
        Qbar, W, Bv = q.theta.mean(), q.boot_var.mean(), q.theta.var(ddof=1); T = W + (1 + 1 / k) * Bv
        r_ = (1 + 1 / k) * Bv / W if W > 0 else np.inf; df = (k - 1) * (1 + 1 / r_) ** 2 if np.isfinite(r_) else k - 1
        half = tdist.ppf(0.975, df) * np.sqrt(T); half90 = tdist.ppf(0.95, df) * np.sqrt(T)
        summ.append(dict(input_set=s, repetitions=k, theta_mean=Qbar, theta_min=q.theta.min(), theta_max=q.theta.max(),
                         within_var_W=W, between_var_B=Bv, total_var_T=T, df=df, ci95_lo=Qbar - half, ci95_hi=Qbar + half,
                         ci90_lo=Qbar - half90, ci90_hi=Qbar + half90, tost_within_0_02=bool(Qbar - half90 > -0.02 and Qbar + half90 < 0.02),
                         reps_with_boot_ci_excluding_0=int((q.ci95_lo > 0).sum() + (q.ci95_hi < 0).sum()),
                         share_of_variance_from_training=(1 + 1 / k) * Bv / T))
    summ = pd.DataFrame(summ); summ.to_csv(f"{OD}/theta_cv_summary.csv", index=False)
    say("\nTHETA WITH TRAINING AND PARTITION VARIABILITY (Rubin's rules) -- POST HOC (D11)\n" + summ.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part versions
def part_versions(a):
    OD = os.path.join(a.out, "posthoc_versions"); os.makedirs(OD, exist_ok=True)
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "duckdb", "pyarrow"):
        try: v[mod] = __import__(mod).__version__
        except Exception as ex: v[mod] = f"not available ({type(ex).__name__})"
    v["frozen_scripts_sha256"] = frozen_hash()
    json.dump(v, open(os.path.join(OD, "versions.json"), "w"), indent=2)
    print("VERSIONS\n" + "\n".join(f"  {k}: {x}" for k, x in v.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["s7", "continuous", "theta_cv", "versions"])
    ap.add_argument("--out", default=os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project"))
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--step", type=int, default=4, help="continuous: hours between landmarks")
    ap.add_argument("--max_h", type=int, default=48, help="continuous: last landmark (hours after t0)")
    ap.add_argument("--theta_sets", default="X-OD-ext", help="theta_cv: input sets (primary X-OD-ext; add X-OD-ext-HD,X if time allows)")
    ap.add_argument("--reps", type=int, default=10, help="theta_cv: repetitions besides the registered check run")
    ap.add_argument("--min_events", type=int, default=100, help="D7 rule; lower only for synthetic tests")
    ap.add_argument("--test_mode", action="store_true", help="synthetic tests only: no frozen-hash stop, checks reported but not enforced")
    a = ap.parse_args()
    if frozen_hash() != FROZEN and not a.test_mode:
        sys.exit(f"STOP: scripts/*.py are not the frozen release v2.0.0-prereg (SHA-256 {frozen_hash()}).")
    {"s7": part_s7, "continuous": part_continuous, "theta_cv": part_theta_cv, "versions": part_versions}[a.part](a)


if __name__ == "__main__":
    main()
