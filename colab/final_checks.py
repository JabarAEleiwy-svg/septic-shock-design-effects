"""final_checks.py -- post-hoc checks added after the run (DEVIATIONS.md D13).  Plan written and uploaded before this script is run.
The frozen code (scripts/*.py, SHA-256 checked) is imported, never edited.  Printed and saved results are aggregated.

Usage in Colab (one line):   %run /content/repo/colab/final_checks.py
Parts, in this order; a finished part is skipped when the script is started again:
  labs     laboratory values with their release time (storetime), read once from the MIMIC-IV archive on Drive
  study1   (a) E1 without haemodynamic inputs; (b) eICU-CRD hospitals that recorded a vasopressor; (d) calibration and net
           benefit of design B; (e) non-events with a vasopressor but no qualifying lactate left out; (f) sex and age groups
  release  (c) E1 with laboratory values placed at their release time
  theta    Theta with release times (MIMIC-IV) and in the recording hospitals (eICU-CRD)
Each part first reproduces the registered estimates (tolerance 0.002) and stops if it cannot.  Exception (amendment of D13): Theta in
eICU-CRD, whose run-to-run range is measured with five rebuilds and reported next to the registered value."""
import argparse, glob, json, os, subprocess, sys, time, zipfile
if os.path.isdir("/content") and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive; drive.mount("/content/drive")
import numpy as np, pandas as pd
REPO = os.environ.get("RT_REPO", "/content/repo"); os.environ["RT_REPO"] = REPO
sys.path.insert(0, os.path.join(REPO, "scripts")); sys.path.insert(0, os.path.join(REPO, "colab"))
import warnings; warnings.filterwarnings("ignore")
import prereg_common as pc, posthoc_analyses as ph, study1_rt, study2_onset as s2
from sklearn.model_selection import StratifiedGroupKFold
H, TOL = 6, 0.002
TEST, EICU, CV = "MIMIC-IV temporal test", "eICU-CRD external", "MIMIC-IV all years, cross-fitted"
DROP = ["stay_id", "subject_id", "hadm_id", "anchor_year_group", "race", "gender", "shock", "hours_to_shock"]


# ------------------------------------------------------------------------------------------------ helpers
class Out:
    def __init__(s, a, part):
        s.d = os.path.join(a.out, "final_checks", part); os.makedirs(s.d, exist_ok=True); s.log = open(os.path.join(s.d, "log.txt"), "w")
    def say(s, *x):
        t = " ".join(map(str, x)); print(t, flush=True); s.log.write(t + "\n"); s.log.flush()
    def save(s, df, name): df.to_csv(os.path.join(s.d, name + ".csv"), index=False)


def stop_or_warn(ok, a, say, text):
    say(("CHECK OK       " if ok else "CHECK MISMATCH ") + text)
    if not ok and not a.test_mode: sys.exit("STOP: a registered result was not reproduced; nothing further is reported. Send these lines to Claude.")


def small(n): return str(int(n)) if n == 0 or n >= 10 else "<10"


def diff_boot(y, cl, pairs, nb, seed):
    """pairs: name -> (p1, p0).  Paired cluster bootstrap of AUROC(p1) - AUROC(p0); same resamples for every pair."""
    f = {k: (ph.FastAUC(y, p), ph.FastAUC(y, q)) for k, (p, q) in pairs.items()}; B = {k: [] for k in f}
    for w in ph.cluster_weights(cl, nb, seed):
        for k, (u, v) in f.items(): B[k].append(u(w) - v(w))
    return {k: (f[k][0](), f[k][1](), np.array(B[k])) for k in f}


def rows_from(res, y, cl, nb, **extra):
    out = []
    for k, (a1, a0, b) in res.items():
        r = pc.summarise_diff(a1 - a0, b, nb)
        out.append(dict(extra, analysis=k, n=len(y), events=int(y.sum()), clusters=int(pd.Series(cl).nunique()), auroc_C=a1, auroc_B=a0, **r))
    return out


def study1_frames(a, con, m, e):
    kC = H + 1
    mm = m[m.outtime >= m.t0 + pd.Timedelta(hours=kC)].sort_values("stay_id").reset_index(drop=True)
    ee = e[e.outoffset >= (e.t0_hr + kC) * 60].sort_values("stay_id").reset_index(drop=True)
    fm = lambda c, k: pc.clean(mm[["stay_id", "age", "male"]].merge(pc.features_mimic(c, mm.assign(rid=mm.stay_id, wend=mm.t0 + pd.Timedelta(hours=k))).rename(columns={"rid": "stay_id"}), on="stay_id", how="left"))
    fe = lambda c, k: pc.clean(ee[["stay_id", "age", "male"]].merge(pc.features_eicu(c, ee.assign(rid=ee.stay_id, wend_hr=ee.t0_hr + k)).rename(columns={"rid": "stay_id"}), on="stay_id", how="left"))
    ym = ((mm.shock == 1) & (mm.hours_to_shock <= H)).astype(int).values; ye = ((ee.shock == 1) & (ee.hours_to_shock <= H)).astype(int).values
    dev = mm.anchor_year_group.isin(pc.DEV_GROUPS).values
    folds = np.empty(len(mm), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(mm, ym, mm.subject_id)): folds[te] = f
    return mm, ee, fm, fe, ym, ye, dev, folds


def oof(F, cols, y, folds, trees, keep=None):
    keep = np.ones(len(y), bool) if keep is None else keep; p = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = (folds != f) & keep, (folds == f) & keep
        p[te] = pc.fit_predict(F.loc[tr, cols], y[tr], [F.loc[te, cols]], seeds=(42,), trees=trees)[0]
    return p


def setup(a, part):
    o = Out(a, part); o.say(f"PART {part} (post hoc, D13); frozen code SHA-256 {ph.frozen_hash()}")
    m, e, extra, note = pc.load_cohort(a.out, "primary"); o.say(note)
    feats = [c for c in pd.read_parquet(f"{a.out}/features_mimic.parquet").columns if c not in DROP]
    con = pc.newcon(); pc.load_sources(con, a.out, os.path.join(a.out, "rt_cohort"), extra)
    return o, m, e, feats, con


def recording_hospitals(a, con):
    """Hospitals with at least one vasopressor hour in any candidate stay (the rule of registered_counts.py, D12)."""
    c = pd.read_parquet(f"{a.out}/rt_cohort/cohort_rt_eicu.parquet", columns=["stay_id", "hospitalid", "keep_primary"]); con.register("cand", c)
    h = con.execute("""SELECT c.hospitalid, COALESCE(MAX(s.any_pressor), 0) AS v, COUNT(DISTINCT CASE WHEN c.keep_primary THEN c.stay_id END) AS n
                       FROM cand c LEFT JOIN esofa s USING (stay_id) GROUP BY 1""").df(); h = h[h.n > 0]
    return set(h[h.v > 0].hospitalid), len(h), int((h.v == 0).sum()), int(h[h.v == 0].n.sum())


# ------------------------------------------------------------------------------------------------ part labs
def lab_file(a): return os.path.join(a.out, "final_checks", "labs", "lab_release.parquet")


def part_labs(a):
    o = Out(a, "labs"); src = glob.glob("/content/mimic/**/labevents.csv.gz", recursive=True) if not a.labevents else [a.labevents]
    if not src:
        z = os.path.join(os.path.dirname(a.out), "MIMIC IV.zip")
        if not os.path.exists(z): sys.exit(f"STOP: {z} not found.")
        o.say("reading labevents.csv.gz from 'MIMIC IV.zip' (about 5-15 min)")
        with zipfile.ZipFile(z) as f:
            n = [x for x in f.namelist() if os.path.basename(x) == "labevents.csv.gz"]
            if len(n) != 1: sys.exit(f"STOP: expected one labevents.csv.gz in the archive, found {n}")
            import shutil
            os.makedirs("/content/lab", exist_ok=True)
            with f.open(n[0]) as r, open("/content/lab/labevents.csv.gz", "wb") as w: shutil.copyfileobj(r, w, 1 << 24)
        src = ["/content/lab/labevents.csv.gz"]
    m, _, _, _ = pc.load_cohort(a.out, "primary"); con = pc.newcon(); con.register("k", m[["stay_id", "subject_id", "intime", "outtime"]])
    items = sorted(set(pc.M_LAB.values()) | {50816}); tmp = lab_file(a) + ".tmp"
    o.say("filtering the laboratory table (about 10-20 min)")
    con.execute(f"""COPY (SELECT DISTINCT l.labevent_id, l.subject_id, l.charttime, l.storetime, l.itemid, l.valuenum
        FROM read_csv('{src[0]}', header=true, strict_mode=false, ignore_errors=true,
             types={{'charttime':'TIMESTAMP','storetime':'TIMESTAMP','valuenum':'DOUBLE','itemid':'BIGINT'}}) l
        JOIN k ON k.subject_id = l.subject_id
        WHERE l.itemid IN ({','.join(map(str, items))}) AND l.charttime BETWEEN k.intime - INTERVAL '96 hours' AND k.outtime)
        TO '{tmp}' (FORMAT PARQUET)"""); os.replace(tmp, lab_file(a))
    q = con.execute(f"""SELECT COUNT(*) AS n, AVG((storetime IS NULL)::INT) AS missing, AVG((storetime < charttime)::INT) AS before,
        quantile_cont(date_diff('minute', charttime, storetime), [0.25, 0.5, 0.75, 0.95]) AS q FROM read_parquet('{lab_file(a)}') WHERE valuenum IS NOT NULL""").fetchone()
    d = pd.DataFrame([dict(values=q[0], pct_without_release_time=100 * q[1], pct_release_before_specimen=100 * (q[2] or 0), delay_min_p25=q[3][0], delay_min_median=q[3][1], delay_min_p75=q[3][2], delay_min_p95=q[3][3])])
    o.save(d, "delay"); o.say(d.round(2).to_string(index=False))


def released(a, con, m, release):
    """A connection table set in which laboratory values, and the SOFA components computed from them, use the chosen clock."""
    t = "GREATEST(charttime, COALESCE(storetime, charttime))" if release else "charttime"
    con.execute(f"CREATE OR REPLACE TABLE lab_sub AS SELECT subject_id, {t} AS charttime, itemid, valuenum FROM read_parquet('{lab_file(a)}')")
    con.register("coh_df", m[["stay_id", "subject_id", "intime", "outtime"]]); con.execute("CREATE OR REPLACE TABLE cohort AS SELECT * FROM coh_df")
    con.execute("CREATE OR REPLACE TABLE vaso_sub (stay_id BIGINT, starttime TIMESTAMP, endtime TIMESTAMP, itemid BIGINT, rate DOUBLE)")
    import rt_cohort; rt_cohort.sofa_from_subsets(con)          # vasopressor columns are empty here: only sets without them are used
    con.execute("CREATE OR REPLACE TABLE sofa AS SELECT * FROM sofa_new")


def compare(F0, F1, cols):
    r = []
    for c in cols:
        x, y = F0[c].values.astype(float), F1[c].values.astype(float); r.append((c, float((np.isclose(x, y, atol=1e-6) | (np.isnan(x) & np.isnan(y))).mean())))
    return pd.DataFrame(r, columns=["predictor", "share_equal"])


# ------------------------------------------------------------------------------------------------ calibration
def expit(x): return 1 / (1 + np.exp(-x))
def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def wlogit(X, y, w, off=0.0, it=30):
    """Weighted logistic regression by Newton steps; X includes the constant if wanted."""
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = expit(X @ b + off); g = X.T @ (w * (y - p)); I = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b))
        s = np.linalg.solve(I, g); b = b + s
        if np.abs(s).max() < 1e-8: break
    return b


def cal_stats(y, p, w):
    L = logit(p); one = np.ones((len(y), 1)); prev = np.average(y, weights=w); br = np.average((y - p) ** 2, weights=w)
    return dict(observed_risk=prev, mean_predicted=np.average(p, weights=w), O_E=prev / np.average(p, weights=w), intercept=wlogit(one, y, w, L)[0],
                slope=wlogit(np.c_[one, L], y, w)[1], brier=br, scaled_brier=1 - br / (prev * (1 - prev)))


def groups(y, p):
    """Risk groups from low to high risk; tenths are merged upwards until each holds at least 10 events."""
    i = np.argsort(p, kind="stable"); parts = np.array_split(i, 10); out, cur = [], np.array([], int)
    for g in parts:
        cur = np.r_[cur, g]
        if y[cur].sum() >= 10: out.append(cur); cur = np.array([], int)
    if len(cur): out[-1] = np.r_[out[-1], cur]
    return [dict(group=k + 1, stays=len(g), events=int(y[g].sum()), mean_predicted=p[g].mean(), observed=y[g].mean()) for k, g in enumerate(out)]


def calibration(a, o, sets, devpred):
    st, gr, nb = [], [], []
    for model, (py, pp) in devpred.items():
        c = wlogit(np.c_[np.ones(len(py)), logit(pp)], py.astype(float), np.ones(len(py)))
        o.say(f"recalibration of {model} from cross-fitted development predictions: intercept {c[0]:+.3f}, slope {c[1]:.3f}")
        for ds, (y, cl, P) in sets.items():
            y = y.astype(float); raw = P[model]; rec = expit(c[0] + c[1] * logit(raw))
            for ver, p in (("raw", raw), ("recalibrated", rec)):
                s = cal_stats(y, p, np.ones(len(y))); B = pd.DataFrame([cal_stats(y, p, w) for w in ph.cluster_weights(cl, a.nboot, 6100)])
                for k in s: st.append(dict(dataset=ds, model=model, version=ver, measure=k, estimate=s[k], ci95_lo=np.nanpercentile(B[k], 2.5), ci95_hi=np.nanpercentile(B[k], 97.5)))
            gr += [dict(dataset=ds, model=model, **g) for g in groups(y, rec)]
            for t in (0.02, 0.05, 0.10, 0.20):
                f = lambda q, w: (np.sum(w * y * (q >= t)) - np.sum(w * (1 - y) * (q >= t)) * t / (1 - t)) / w.sum()
                w1 = np.ones(len(y)); al = np.ones(len(y)); W = list(ph.cluster_weights(cl, a.nboot, 6200))
                ref = lambda w: max(0.0, f(al, w)); d = [f(rec, w) - ref(w) for w in W]
                nb.append(dict(dataset=ds, model=model, threshold=t, net_benefit_model=f(rec, w1), net_benefit_all=f(al, w1), gain_over_best_default=f(rec, w1) - ref(w1),
                               ci95_lo=np.percentile(d, 2.5), ci95_hi=np.percentile(d, 97.5)))
    for n, x in (("calibration", st), ("calibration_groups", gr), ("net_benefit", nb)):
        x = pd.DataFrame(x); o.save(x, n); o.say(f"\n{n}\n" + x.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part study1
def part_study1(a):
    o, m, e, feats, con = setup(a, "study1"); say = o.say
    mm, ee, fm, fe, ym, ye, dev, folds = study1_frames(a, con, m, e)
    FM = {"B": fm(con, 1), "C": fm(con, H + 1)}; FE = {"B": fe(con, 1), "C": fe(con, H + 1)}; say("features built")
    D = study1_rt.designs(feats); S = pc.input_sets(feats); hd = [c for c in S["X-OD-ext"] if c not in S["X-OD-ext-HD"]]
    say(f"haemodynamic inputs removed in (a): {len(hd)}: {', '.join(hd)}")
    C = {"all inputs": feats, "-PL (E1)": D["B-PL"][1], "-PL -HD": [c for c in D["B-PL"][1] if c not in hd], "-ODext -HD": S["X-OD-ext-HD"]}
    PT, PE = {}, {}
    for k, cols in C.items():
        for d in "BC":
            PT[k, d], PE[k, d] = pc.fit_predict(FM[d].loc[dev, cols], ym[dev], [FM[d].loc[~dev, cols], FE[d][cols]], seeds=(42,), trees=a.trees)
        say(f"models fitted: {k} ({len(cols)} inputs)")
    reg = pd.read_csv(f"{a.out}/study1/study1_auroc.csv"); reg = reg[reg.H == H].set_index(["dataset", "design"]).auroc
    for ds, y, P in ((TEST, ym[~dev], PT), (EICU, ye, PE)):
        for k, d, code in (("all inputs", "B", "B"), ("all inputs", "C", "C"), ("-PL (E1)", "B", "B-PL"), ("-PL (E1)", "C", "C-PL")):
            if (ds, code) in reg.index:
                g = ph.FastAUC(y, P[k, d])(); stop_or_warn(abs(g - reg[ds, code]) <= TOL, a, say, f"{ds} {code}: {g:.4f} (registered {reg[ds, code]:.4f})")
    cv = {(k, d): oof(FM[d], C[k], ym, folds, a.trees) for k in list(C)[1:] for d in "BC"}; say("cross-fitted models done")
    cl = {TEST: mm.subject_id.values[~dev], EICU: ee.hospitalid.values, CV: mm.subject_id.values}
    ys = {TEST: ym[~dev], EICU: ye, CV: ym}; PP = {TEST: PT, EICU: PE, CV: cv}
    R = []
    for i, ds in enumerate(ys):
        if ys[ds].sum() < a.min_events: say(f"{ds}: fewer than {a.min_events} events, not estimated (D7)"); continue
        ks = [k for k in C if (k, "B") in PP[ds]]
        res = diff_boot(ys[ds], cl[ds], {k: (PP[ds][k, "C"], PP[ds][k, "B"]) for k in ks}, a.nboot, 6000 + i)
        R += rows_from(res, ys[ds], cl[ds], a.nboot, block="a. haemodynamic inputs", dataset=ds)
        for k in [q for q in ks if q not in ("all inputs", "-PL (E1)")]:
            b = res["-PL (E1)"][2] - res[k][2]; pt = (res["-PL (E1)"][0] - res["-PL (E1)"][1]) - (res[k][0] - res[k][1])
            R.append(dict(block="a. haemodynamic inputs", dataset=ds, analysis=f"E1 minus E1 with {k}", n=len(ys[ds]), events=int(ys[ds].sum()), **pc.summarise_diff(pt, b, a.nboot)))
    # (b) recording hospitals
    rec, nh, n0, s0 = recording_hospitals(a, con); stop_or_warn((nh, n0, s0) == (111, 40, 1264), a, say, f"eICU-CRD hospitals {nh}, without a recorded vasopressor {n0}, holding {s0} stays (D12: 111, 40, 1264)")
    k = ee.hospitalid.isin(rec).values
    if ye[k].sum() >= a.min_events:
        R += rows_from(diff_boot(ye[k], cl[EICU][k], {q: (PE[q, "C"][k], PE[q, "B"][k]) for q in C}, a.nboot, 6010), ye[k], cl[EICU][k], a.nboot, block="b. recording hospitals", dataset=EICU)
    # (e) non-events with a vasopressor in the outcome window but no qualifying lactate
    con.register("w_m", mm[["stay_id", "t0"]]); con.register("w_e", ee[["stay_id", "t0_hr"]])
    vm = set(con.execute(f"SELECT DISTINCT w.stay_id FROM w_m w JOIN sofa s USING (stay_id) WHERE s.any_pressor = 1 AND s.hr > w.t0 AND s.hr <= w.t0 + INTERVAL '{H} hours'").df().stay_id)
    ve = set(con.execute(f"SELECT DISTINCT w.stay_id FROM w_e w JOIN esofa s USING (stay_id) WHERE s.any_pressor = 1 AND s.hr > w.t0_hr AND s.hr <= w.t0_hr + {H}").df().stay_id)
    km = ~(mm.stay_id.isin(vm).values & (ym == 0)); ke = ~(ee.stay_id.isin(ve).values & (ye == 0))
    say(f"(e) non-events left out: MIMIC-IV development {small((~km & dev).sum())}, test {small((~km & ~dev).sum())}; eICU-CRD {small((~ke).sum())}")
    Q = {k2: {} for k2 in ("all inputs", "-PL (E1)", "-PL -HD")}
    for q in Q:
        for d in "BC": Q[q][d] = pc.fit_predict(FM[d].loc[dev & km, C[q]], ym[dev & km], [FM[d].loc[~dev & km, C[q]], FE[d].loc[ke, C[q]]], seeds=(42,), trees=a.trees)
    for i, (ds, y, c) in enumerate(((TEST, ym[~dev & km], mm.subject_id.values[~dev & km]), (EICU, ye[ke], ee.hospitalid.values[ke]))):
        if y.sum() >= a.min_events: R += rows_from(diff_boot(y, c, {q: (Q[q]["C"][i], Q[q]["B"][i]) for q in Q}, a.nboot, 6020 + i), y, c, a.nboot, block="e. unlabelled vasopressor stays left out", dataset=ds)
    ec = {(q, d): oof(FM[d], C[q], ym, folds, a.trees, km)[km] for q in ("-PL (E1)", "-PL -HD") for d in "BC"}
    R += rows_from(diff_boot(ym[km], mm.subject_id.values[km], {q: (ec[q, "C"], ec[q, "B"]) for q in ("-PL (E1)", "-PL -HD")}, a.nboot, 6029), ym[km], mm.subject_id.values[km], a.nboot, block="e. unlabelled vasopressor stays left out", dataset=CV)
    # (f) sex and age groups
    fr = {TEST: mm[~dev], EICU: ee, CV: mm}
    for ds in ys:
        for g, s in (("women", fr[ds].male.values == 0), ("men", fr[ds].male.values == 1), ("age under 65", fr[ds].age.values < 65), ("age 65 or over", fr[ds].age.values >= 65)):
            if ys[ds][s].sum() < a.min_events: say(f"(f) {ds}, {g}: {small(ys[ds][s].sum())} events, not estimated (D7)"); continue
            R += rows_from(diff_boot(ys[ds][s], cl[ds][s], {q: (PP[ds][q, "C"][s], PP[ds][q, "B"][s]) for q in ("all inputs", "-PL (E1)") if (q, "B") in PP[ds]}, a.nboot, 6040), ys[ds][s], cl[ds][s], a.nboot, block=f"f. {g}", dataset=ds)
    R = pd.DataFrame(R); o.save(R, "contrasts")
    say("\nCONTRASTS (design C minus design B)\n" + R[["block", "dataset", "analysis", "n", "events", "auroc_B", "auroc_C", "estimate", "ci95_lo", "ci95_hi", "p_two_sided"]].round(4).to_string(index=False))
    # (d) calibration of design B
    dv = np.flatnonzero(dev); fd = np.empty(len(dv), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(dv, ym[dev], mm.subject_id.values[dev])): fd[te] = f
    FB = FM["B"].loc[dev].reset_index(drop=True)
    devp = {n: (ym[dev], oof(FB, C[q], ym[dev], fd, a.trees)) for n, q in (("design B, all inputs", "all inputs"), ("design B, -PL", "-PL (E1)"))}
    nm = {"design B, all inputs": "all inputs", "design B, -PL": "-PL (E1)"}
    calibration(a, o, {ds: (ys[ds], cl[ds], {n: PP[ds][q, "B"] for n, q in nm.items()}) for ds in (TEST, EICU)}, devp)


# ------------------------------------------------------------------------------------------------ part release
LABSOFA = ["s_resp", "s_coag", "s_liver", "s_cns", "s_renal", "gcs_min", "pf_min"]
def check_clock(a, o, F0, F1, cols):
    lab = [c for c in cols if c.rsplit("_", 1)[0] in pc.M_LAB]; q = compare(F0, F1, lab + [c for c in LABSOFA if c in cols]); o.save(q, "rebuild_check")
    lim = np.where(q.predictor.str.endswith("_last"), 0.99, 0.999); stop_or_warn(bool((q.share_equal >= lim).all()), a, o.say, f"rebuilt with specimen time, laboratory and SOFA inputs equal the frozen ones: lowest share {q.share_equal.min():.4f} ({q.predictor[q.share_equal.idxmin()]})")


def part_release(a):
    o, m, e, feats, con = setup(a, "release"); say = o.say
    mm, ee, fm, fe, ym, ye, dev, folds = study1_frames(a, con, m, e); D = study1_rt.designs(feats); S = pc.input_sets(feats)
    hd = [c for c in S["X-OD-ext"] if c not in S["X-OD-ext-HD"]]; C = {"-PL (E1)": D["B-PL"][1], "-PL -HD": [c for c in D["B-PL"][1] if c not in hd]}
    F0 = {"B": fm(con, 1), "C": fm(con, H + 1)}; released(a, con, m, False); F1 = {"B": fm(con, 1), "C": fm(con, H + 1)}
    for d in "BC": check_clock(a, o, F0[d], F1[d], C["-PL (E1)"])
    released(a, con, m, True); F2 = {"B": fm(con, 1), "C": fm(con, H + 1)}
    say("share of stays whose last value differs under the release clock, design B: " + ", ".join(f"{c} {1 - s:.3f}" for c, s in compare(F1["B"], F2["B"], [c for c in ("creat_last", "plt_last", "bicarb_last", "ph_last", "wbc_last") if c in feats]).values))
    R = []
    for i, (ds, y, cl) in enumerate(((TEST, ym[~dev], mm.subject_id.values[~dev]), (CV, ym, mm.subject_id.values))):
        P = {}
        for q, cols in C.items():
            for d in "BC":
                P[q, d] = pc.fit_predict(F2[d].loc[dev, cols], ym[dev], [F2[d].loc[~dev, cols]], seeds=(42,), trees=a.trees)[0] if ds == TEST else oof(F2[d], cols, ym, folds, a.trees)
        if y.sum() >= a.min_events: R += rows_from(diff_boot(y, cl, {q: (P[q, "C"], P[q, "B"]) for q in C}, a.nboot, 6100 + i), y, cl, a.nboot, block="c. release time", dataset=ds)
        say(f"{ds} done")
    R = pd.DataFrame(R); o.save(R, "contrasts"); say("\nE1 WITH LABORATORY VALUES AT THEIR RELEASE TIME\n" + R[["dataset", "analysis", "n", "events", "auroc_B", "auroc_C", "estimate", "ci95_lo", "ci95_hi", "p_two_sided"]].round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------ part theta
def part_theta(a):
    o, m, e, feats, con = setup(a, "theta"); say = o.say; sets = {k: v for k, v in pc.input_sets(feats).items() if k in ("X", "X-OD-ext")}; pr = "X-OD-ext"
    dl = [-4, -1, 2]; seeds = (42, 43, 44); st = m.copy(); st["o"] = st.hours_to_shock.where(st.shock == 1); st["icu_h"] = (st.outtime - st.t0) / pd.Timedelta(hours=1)
    st["ever"] = st.o.notna().astype(int); st["fold"] = s2.assign_folds(st, "crossfit"); fl = sorted(st.fold.unique().tolist()); Sm = s2.sample(st, 5)
    base = Sm.merge(st[["stay_id", "t0", "intime", "age", "male"]], on="stay_id", how="left")
    def frames():
        return {d: pc.clean(base[["rid", "age", "male"]].merge(pc.features_mimic(con, base.assign(wend=base.t0 + pd.to_timedelta(base.r + d, unit="h")), 24), on="rid", how="left").sort_values("rid").reset_index(drop=True)) for d in dl}
    def theta(y, cl, P, seed, **ex):
        f = {d: ph.FastAUC(y, P[d]) for d in dl}; A = {d: f[d]() for d in dl}; b = []
        for w in ph.cluster_weights(cl, a.nboot, seed): z = {d: f[d](w) for d in dl}; b.append((z[2] - 2 * z[-1] + z[-4], z[-1] - z[-4]))
        b = np.array(b); return [dict(ex, quantity=q, events=int(y.sum()), control_rows=int((y == 0).sum()), A_minus4=A[-4], A_minus1=A[-1], A_plus2=A[2], **pc.summarise_diff(v, b[:, j], a.nboot))
                                 for j, (q, v) in enumerate((("Theta", A[2] - 2 * A[-1] + A[-4]), ("pre-onset step", A[-1] - A[-4])))]
    y = Sm.y.values; F0 = frames(); P0 = s2.curves(Sm, F0, {pr: sets[pr]}, fl, dl, "RF", seeds, True, a.trees); R = theta(y, Sm.subject_id.values, {d: P0[pr, d] for d in dl}, 6300, analysis="registered, repeated", database="MIMIC-IV", input_set=pr)
    want = json.load(open(f"{a.out}/study2/study2_primary.json"))["estimate"]; stop_or_warn(abs(R[0]["estimate"] - want) <= TOL, a, say, f"Theta {R[0]['estimate']:.4f} (registered {want:.4f})")
    # eICU-CRD before the release clock replaces the laboratory tables.  Amendment of D13 (2026-12-22): the frozen estimate rests on 147 events and
    # on "last" values that can be tied in time, so the run-to-run range is measured (a.repeats rebuilds) instead of stopping at 0.002.
    se = e.copy(); se["o"] = se.hours_to_shock.where(se.shock == 1); se["icu_h"] = se.outoffset / 60.0 - se.t0_hr; se["fold"] = 0; rec = recording_hospitals(a, con)[0]
    T = pd.read_csv(f"{a.out}/study2/study2_theta.csv"); T = T[(T.database == "eICU-CRD") & (T.quantity == "Theta")].set_index("input_set").estimate
    V, prev = [], {}
    for rep in range(a.repeats):
        Ftr = F0 if rep == 0 else frames(); use = sets if rep == 0 else {pr: sets[pr]}
        models = {(s, d): [pc.make_rf(k, True, a.trees).fit(Ftr[d][cols], y) for k in seeds] for s, cols in use.items() for d in dl}
        for name, d0 in (("all hospitals, repeated", se), ("recording hospitals", se[se.hospitalid.isin(rec)])):
            Se = s2.sample(d0.assign(subject_id=d0.stay_id), 5)
            if Se.y.sum() < a.min_events: say(f"eICU-CRD {name}: fewer than {a.min_events} events, not estimated (D7)"); continue
            be = Se.merge(d0[["stay_id", "hospitalid", "t0_hr", "age", "male"]], on="stay_id", how="left")
            Fe = {d: pc.clean(be[["rid", "age", "male"]].merge(pc.features_eicu(con, be.assign(wend_hr=be.t0_hr + be.r + d), 24), on="rid", how="left").sort_values("rid").reset_index(drop=True)) for d in dl}
            for s, cols in use.items():
                P = {d: np.mean([q.predict_proba(Fe[d][cols])[:, 1] for q in models[s, d]], axis=0) for d in dl}
                f = {d: ph.FastAUC(Se.y.values, P[d])() for d in dl}; th = f[2] - 2 * f[-1] + f[-4]
                dif = np.nan
                if rep and s == pr: dif = 1 - np.mean([compare(prev[name][d], Fe[d], cols).share_equal.mean() for d in dl])
                V.append(dict(repeat=rep + 1, hospitals=name, input_set=s, theta=th, A_minus4=f[-4], A_minus1=f[-1], A_plus2=f[2], registered=T.get(s, np.nan) if name.startswith("all") else np.nan, share_of_values_changed=dif))
                if rep == 0: R += theta(Se.y.values, be.hospitalid.values, P, 6310, analysis=name, database="eICU-CRD", input_set=s)
            if rep == 0: prev[name] = Fe
        if rep: say(f"repeat {rep + 1}: share of training values changed by the rebuild {1 - np.mean([compare(F0[d], Ftr[d], sets[pr]).share_equal.mean() for d in dl]):.6f}")
        o.save(pd.DataFrame(V), "theta_eicu_repeats"); o.save(pd.DataFrame(R), "theta")
    V = pd.DataFrame(V); say("\nTHETA IN eICU-CRD, REPEATED BUILDS AND FITS\n" + V.round(5).to_string(index=False)); q = V[V.hospitals.str.startswith("all") & (V.input_set == pr)].theta
    if len(q): say(f"registered {T.get(pr, np.nan):.4f}; range over {len(q)} repeats {q.min():.4f} to {q.max():.4f}")
    released(a, con, m, False); F1 = frames()
    for d in dl: check_clock(a, o, F0[d], F1[d], sets[pr])
    released(a, con, m, True); F2 = frames(); P2 = s2.curves(Sm, F2, {pr: sets[pr]}, fl, dl, "RF", seeds, True, a.trees)
    R += theta(y, Sm.subject_id.values, {d: P2[pr, d] for d in dl}, 6300, analysis="release time", database="MIMIC-IV", input_set=pr); say("release-time Theta done")
    R = pd.DataFrame(R); o.save(R, "theta"); say("\nTHETA\n" + R[["database", "analysis", "input_set", "quantity", "events", "control_rows", "A_minus4", "A_minus1", "A_plus2", "estimate", "ci95_lo", "ci95_hi", "p_two_sided"]].round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project"))
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--trees", type=int, default=500); ap.add_argument("--min_events", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5, help="rebuilds and refits of the eICU-CRD Theta")
    ap.add_argument("--labevents", default=""); ap.add_argument("--parts", default="labs,study1,release,theta"); ap.add_argument("--test_mode", action="store_true", help="synthetic tests only")
    a = ap.parse_args(argv)
    if ph.frozen_hash() != ph.FROZEN and not a.test_mode: sys.exit("STOP: scripts/*.py are not the frozen release v2.0.0-prereg.")
    P = a.parts.split(",")
    for p in P:
        done = os.path.join(a.out, "final_checks", p, "RUN_DONE.txt")
        if os.path.exists(done): print(f"already finished: {p}", flush=True); continue
        print(f"\n===== {p} (started {time.strftime('%H:%M')} UTC)", flush=True); t = time.time()
        {"labs": part_labs, "study1": part_study1, "release": part_release, "theta": part_theta}[p](a)
        open(done, "w").write("ok\n"); print(f"===== {p} finished in {(time.time() - t) / 60:.0f} min", flush=True)
    print("\n" + "=" * 90 + "\nFINAL SUMMARY: copy everything below to Claude\n" + "=" * 90)
    for p in P:
        for f in sorted(glob.glob(os.path.join(a.out, "final_checks", p, "*.csv"))):
            if "rebuild_check" in f: continue
            print(f"\n--- {p}/{os.path.basename(f)}\n" + pd.read_csv(f).round(4).to_csv(index=False))
    print("FINAL CHECKS FINISHED")


if __name__ == "__main__":
    main()
