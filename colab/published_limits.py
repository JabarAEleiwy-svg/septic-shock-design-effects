"""published_limits.py -- post-hoc sensitivity analysis (DEVIATIONS.md D15).  Plan written and uploaded before this script is run.
Question: do E1 and Theta depend on the limits used to pair antibiotics and cultures in MIMIC-IV?
  registered code (D14):  culture within 72 h after the antibiotic, or antibiotic within 24 h after the culture
  published rule:         culture within 24 h after the antibiotic, or antibiotic within 72 h after the culture
Only these two numbers change.  The frozen code (scripts/*.py, SHA-256 checked) is imported, never edited.

Usage in Colab (one line):   %run /content/repo_final/colab/published_limits.py
Parts, in this order; a finished part is skipped when the script is started again:
  cohort   rebuilds the registered MIMIC-IV cohort (must be identical), then builds the cohort with the published limits
  study1   E1 and the design ladder at 6 h with the frozen Study 1 code; E1 without haemodynamic inputs
  theta    Theta with the frozen Study 2 code
Printed results and the files in published_limits/ are aggregated.  rt_cohort_PUB/ is patient level and stays private."""
import argparse, glob, os, shutil, sys, time, zipfile
if os.path.isdir("/content") and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive; drive.mount("/content/drive")
import numpy as np, pandas as pd
REPO = os.environ.get("RT_REPO") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.environ["RT_REPO"] = REPO
sys.path.insert(0, os.path.join(REPO, "scripts")); sys.path.insert(0, os.path.join(REPO, "colab"))
import warnings; warnings.filterwarnings("ignore")
import prereg_common as pc, posthoc_analyses as ph, final_checks as fc, rt_cohort as rc, study1_rt, study2_onset as s2
PARTS = ("cohort", "study1", "theta")
RAW = ("icustays", "admissions", "patients", "labevents", "chartevents", "inputevents")
small = fc.small


class Out:
    def __init__(s, a, part):
        s.d = os.path.join(a.out, "published_limits", part); os.makedirs(s.d, exist_ok=True); s.log = open(os.path.join(s.d, "log.txt"), "w")
    def say(s, *x):
        t = " ".join(map(str, x)).replace("PRIMARY E1", "E1, published limits").replace("PRIMARY Theta", "Theta, published limits")
        print(t, flush=True); s.log.write(t + "\n"); s.log.flush()
    def save(s, df, name): df.to_csv(os.path.join(s.d, name + ".csv"), index=False)


def pub_dir(a): return os.path.join(a.out, "rt_cohort_PUB")


# ------------------------------------------------------------------------------------------------ the only change
class SwapLimits:
    """Passes SQL to the connection with the two limits of rt_cohort.mimic_pairs exchanged; refuses any other text."""
    def __init__(s, con): s.con = con
    def execute(s, q):
        if q.count("INTERVAL 72 HOUR") != 1 or q.count("INTERVAL 24 HOUR") != 1: sys.exit("STOP: mimic_pairs is not the frozen query.")
        return s.con.execute(q.replace("INTERVAL 72 HOUR", "INTERVAL @ HOUR").replace("INTERVAL 24 HOUR", "INTERVAL 72 HOUR").replace("INTERVAL @ HOUR", "INTERVAL 24 HOUR"))


def published_pairs(con): rc.mimic_pairs(SwapLimits(con))


# ------------------------------------------------------------------------------------------------ part cohort
def raw_base(a, say):
    find = lambda root: glob.glob(os.path.join(root, "**", "icustays.csv.gz"), recursive=True)
    hits = find(a.mimic_root); drive = os.path.dirname(a.out)
    if not hits:
        z = os.path.join(drive, "MIMIC IV.zip")
        if not os.path.exists(z): sys.exit(f"STOP: {z} not found.")
        say("unpacking six tables from 'MIMIC IV.zip' (about 5-10 min)"); tmp = a.mimic_root + "_unpacking"; shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(z) as f:
            for t in RAW:
                n = [x for x in f.namelist() if os.path.basename(x) == t + ".csv.gz"]
                if len(n) != 1: sys.exit(f"STOP: expected one {t}.csv.gz in the archive, found {n}")
                f.extract(n[0], tmp)
        if os.path.isdir(a.mimic_root): sys.exit(f"STOP: {a.mimic_root} exists but holds no icustays.csv.gz.")
        os.rename(tmp, a.mimic_root); hits = find(a.mimic_root)
    if len(hits) != 1: sys.exit(f"STOP: expected one icustays.csv.gz under {a.mimic_root}, found {hits}")
    base = os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))); paths = [os.path.join(drive, t + ".csv.gz") for t in ("prescriptions", "microbiologyevents")]
    need = paths + [f"{base}/{f}/{t}.csv/{t}.csv.gz" for f, t in (("Hosp", "admissions"), ("Hosp", "patients"), ("Hosp", "labevents"), ("ICU", "icustays"), ("ICU", "chartevents"), ("ICU", "inputevents"))]
    for p in need:
        if not os.path.exists(p): sys.exit(f"STOP: not found: {p}")
    return base, paths


def final_frame(con):
    """rt_final as rt_cohort.main writes it."""
    rc.mimic_rt(con); rc.mimic_rt_final(con); d = con.execute("SELECT * FROM rt_final").df()
    d["hours_to_shock"] = (d.shock_time - d.t0) / pd.Timedelta(hours=1); d["shock"] = d.shock_time.notna().astype(int)
    return d.rename(columns={"t0": "index_time", "def_time": "si_time"})


def flow(con, d, name):
    k = d[d.keep_primary]; n = lambda q: int(con.execute(q).fetchone()[0])
    return [dict(limits=name, step=s, n=small(v)) for s, v in (
        ("first stay of the admission with a qualifying pair in the infection window", n("SELECT COUNT(*) FROM stays")), ("with SOFA >= 2 in the window of a pair", len(d)),
        ("in the ICU at t0 + 1 h and before 168 h", int(d.in_icu_at_pred.sum())), ("excluded: shock at or before t0", int((d.in_icu_at_pred & d.shock_at_or_before_t0).sum())),
        ("cohort", len(k)), ("cohort: shock after t0", int(k.shock.sum())))]


def part_cohort(a):
    o = Out(a, "cohort"); say = o.say; say(f"PART cohort (post hoc, D15); frozen code SHA-256 {ph.frozen_hash()}")
    RT, OD = os.path.join(a.out, "rt_cohort"), pub_dir(a); os.makedirs(OD, exist_ok=True); base, (presc, micro) = raw_base(a, say); con = pc.newcon()
    P = rc.load_mimic_raw(con, base, presc, micro); ext0 = os.path.join(RT, "sofa_hourly_rt_extra.parquet")
    con.execute(f"CREATE OR REPLACE TABLE sofa AS SELECT * FROM read_parquet('{a.out}/sofa_hourly.parquet')" + (f" UNION ALL BY NAME SELECT * FROM read_parquet('{ext0}')" if os.path.exists(ext0) else ""))
    rc.mimic_shock(con); lim = rc.MIDNIGHT_RATIO_LIMIT
    rc.mimic_abx(con, bool(rc.midnight_ratio(con, "abx_raw", "abx_time")[0] > lim)); rc.mimic_cx(con, bool(rc.midnight_ratio(con, "micro_raw", "charttime")[0] > lim))
    # 1. the registered cohort must come back exactly
    rc.mimic_pairs(con); d0 = final_frame(con); old = pd.read_parquet(f"{RT}/cohort_rt_mimic.parquet"); c = ["index_time", "si_time", "shock_time", "keep_primary"]
    x = old[["stay_id"] + c].merge(d0[["stay_id"] + c], on="stay_id", how="outer", suffixes=("_a", "_b"), indicator=True); b = x._merge == "both"
    bad = {q: int((~((x[q + "_a"] == x[q + "_b"]) | (x[q + "_a"].isna() & x[q + "_b"].isna())))[b].sum()) for q in c}
    say(f"registered cohort rebuilt: {int(d0.keep_primary.sum()):,} stays, {int(d0[d0.keep_primary].shock.sum()):,} with shock; stays in one version only {int((~b).sum())}; differing values {bad}")
    if (~b).any() or any(bad.values()): sys.exit("STOP: the registered cohort was not reproduced; nothing further is reported. Send these lines to Claude.")
    say("CHECK OK       the registered cohort is reproduced exactly"); F = flow(con, d0, "registered code"); con.execute("CREATE TABLE stays0 AS SELECT * FROM stays")
    # 2. published limits
    published_pairs(con); rc.mimic_rt(con)
    new = con.execute("SELECT stay_id FROM stays WHERE stay_id NOT IN (SELECT DISTINCT stay_id FROM sofa) ORDER BY 1").df().stay_id
    say(f"candidates with the published limits {con.execute('SELECT COUNT(*) FROM stays').fetchone()[0]:,}; without hourly SOFA so far {small(len(new))}")
    if len(new):
        have = con.execute("SELECT DISTINCT stay_id FROM sofa ORDER BY 1").df().stay_id; chk = have.sample(min(200, len(have)), random_state=42)
        say("reading chartevents, labevents and inputevents for the new stays and 200 known stays (about 20-60 min; no output meanwhile)")
        s = rc.extend_mimic_sofa(con, P, pd.concat([new, chk]).tolist(), OD, say, check_n=0)
        con.register("chk_df", pd.DataFrame({"stay_id": chk})); q = con.execute("SELECT * FROM sofa WHERE stay_id IN (SELECT stay_id FROM chk_df)").df(); cols = [z for z in q.columns if z in s.columns]
        z = q[cols].merge(s.loc[s.stay_id.isin(chk), cols], on=["stay_id", "hr"], how="outer", suffixes=("_o", "_n"), indicator=True)
        bv = sum(int((~(((z[k + "_o"] - z[k + "_n"]).abs() <= 1e-9) | (z[k + "_o"].isna() & z[k + "_n"].isna()))).sum()) for k in cols if k not in ("stay_id", "hr") and pd.api.types.is_numeric_dtype(z[k + "_o"]))
        say(f"hourly SOFA of {len(chk)} known stays rebuilt: rows in one table only {int((z._merge != 'both').sum())}, differing values {bv} (both must be 0)")
        if bv or (z._merge != "both").any(): sys.exit("STOP: hourly SOFA was not reproduced. Send these lines to Claude.")
        s = s[s.stay_id.isin(new)]; s.to_parquet(f"{OD}/sofa_hourly_rt_extra.parquet", index=False); con.register("new_df", pd.DataFrame({"stay_id": new})); con.register("s_df", s)
        # chart_sub, lab_sub: left by extend_mimic_sofa, same items and windows as rt_features_check.py
        con.execute(f"COPY (SELECT * FROM chart_sub WHERE stay_id IN (SELECT stay_id FROM new_df)) TO '{OD}/chart_sub_rt_extra.parquet' (FORMAT PARQUET)")
        con.execute(f"""COPY (SELECT DISTINCT l.* FROM lab_sub l JOIN icu_all k ON k.subject_id = l.subject_id AND l.charttime BETWEEN k.intime - INTERVAL '24 hours' AND k.outtime
                        WHERE k.stay_id IN (SELECT stay_id FROM new_df)) TO '{OD}/lab_sub_rt_extra.parquet' (FORMAT PARQUET)""")
        con.execute("CREATE OR REPLACE TABLE sofa AS SELECT * FROM sofa UNION ALL BY NAME SELECT * FROM s_df"); rc.mimic_shock(con)
    d1 = final_frame(con); F += flow(con, d1, "published limits")
    k0, k1 = d0[d0.keep_primary], d1[d1.keep_primary]; j = k0.merge(k1, on="stay_id", how="outer", suffixes=("_0", "_1"), indicator=True)
    c0, c1 = (set(con.execute(f"SELECT stay_id FROM {t}").df().stay_id) for t in ("stays0", "stays")); L, E, B = (j[j._merge == q] for q in ("left_only", "right_only", "both"))
    V = [("in both cohorts", len(B), B.shock_0.sum()), ("leaves the cohort", len(L), L.shock_0.sum()), ("  of these: no qualifying pair under the published limits", (~L.stay_id.isin(c1)).sum(), L[~L.stay_id.isin(c1)].shock_0.sum()),
         ("enters the cohort", len(E), E.shock_1.sum()), ("  of these: no qualifying pair under the registered limits", (~E.stay_id.isin(c0)).sum(), E[~E.stay_id.isin(c0)].shock_1.sum())]
    V = pd.DataFrame([dict(group=g, stays=small(n), with_shock=small(s)) for g, n, s in V]); h = (B.index_time_1 - B.index_time_0) / pd.Timedelta(hours=1); ch = h[h != 0]
    T = pd.DataFrame([dict(shared_stays=len(h), t0_unchanged=small((h == 0).sum()), t0_later=small((h > 0).sum()), t0_earlier=small((h < 0).sum()), **({f"changed_h_p{q}": float(ch.quantile(q / 100)) for q in (25, 50, 75)} if len(ch) >= 10 else {}))])
    st = con.execute(f"""SELECT i.stay_id, p.anchor_age + (year(a.admittime) - p.anchor_year) AS age, (p.gender = 'M')::INT AS male, p.anchor_year_group
        FROM read_csv('{P('ICU', 'icustays')}', header=true) i JOIN read_csv('{P('Hosp', 'admissions')}', header=true) a USING (hadm_id) JOIN read_csv('{P('Hosp', 'patients')}', header=true) p ON p.subject_id = i.subject_id""").df()
    st = d1[["stay_id"]].merge(st, on="stay_id", how="left"); m = pd.read_parquet(f"{RT}/static_rt_mimic.parquet").merge(st, on="stay_id", suffixes=("_p", "_s")); bad = int(sum((m[q + "_p"] != m[q + "_s"]).sum() for q in ("age", "male", "anchor_year_group")))
    say(f"static predictors: mismatches on shared stays {bad}, missing {int(st.age.isna().sum())} (both must be 0)")
    if bad or st.age.isna().any(): sys.exit("STOP: static predictors.")
    st.to_parquet(f"{OD}/static_rt_mimic.parquet", index=False); d1.to_parquet(f"{OD}/cohort_rt_mimic.parquet", index=False); F = pd.DataFrame(F)
    for n, t in (("flow", F), ("overlap", V), ("t0_shift", T)): o.save(t, n); say(f"\n{n}\n" + t.to_string(index=False))


# ------------------------------------------------------------------------------------------------ parts study1, theta
def setup(a, part):
    o = Out(a, part); o.say(f"PART {part} (post hoc, D15); frozen code SHA-256 {ph.frozen_hash()}"); m0, e, _, note = pc.load_cohort(a.out, "primary"); o.say("registered " + note)
    m = pd.read_parquet(f"{pub_dir(a)}/cohort_rt_mimic.parquet"); m = m[m.keep_primary].rename(columns={"index_time": "t0"}).merge(pd.read_parquet(f"{pub_dir(a)}/static_rt_mimic.parquet"), on="stay_id", how="left")
    if m.age.isna().any(): sys.exit("STOP: stays without static predictors.")
    o.say(f"published limits: MIMIC-IV {len(m):,} stays ({int(m.shock.sum()):,} with shock after t0)")
    feats = [c for c in pd.read_parquet(f"{a.out}/features_mimic.parquet").columns if c not in fc.DROP]; con = pc.newcon(); pc.load_sources(con, a.out, os.path.join(a.out, "rt_cohort"), (pub_dir(a),))
    have = set(con.execute("SELECT DISTINCT stay_id FROM chart_sub").df().stay_id); v0, v1 = m0.stay_id.isin(have).mean(), m.stay_id.isin(have).mean(); o.say(f"stays with charted vital signs: registered {v0:.4f}, published limits {v1:.4f}")
    if v1 < v0 - 0.01: sys.exit("STOP: the new stays lack vital signs.")
    return o, m0, m, e, feats, con


def verdict(name, r):
    lo, hi = r["ci95_lo"], r["ci95_hi"]
    t = "above 0: the conclusion does not depend on the limits" if lo > 0 else "below 0: the sign changes with the limits; the conclusion is withdrawn for this rule" if hi < 0 else "includes 0: not shown with the published limits; the conclusion is narrowed"
    return f"READING RULE (D15) {name}: {r['estimate']:+.4f} ({lo:+.4f} to {hi:+.4f}), 95% interval {t}"


def part_study1(a):
    o, m0, m, e, feats, con = setup(a, "study1"); say = o.say; D = study1_rt.designs(feats); S = pc.input_sets(feats); hd = [c for c in S["X-OD-ext"] if c not in S["X-OD-ext-HD"]]; cols = [c for c in D["B-PL"][1] if c not in hd]
    # registered E1 models first
    reg = pd.read_csv(f"{a.out}/study1/study1_auroc.csv"); reg = reg[(reg.H == fc.H) & (reg.dataset == fc.TEST)].set_index("design").auroc; mm, _, fm, _, ym, _, dev, _ = fc.study1_frames(a, con, m0, e)
    for code, k in (("B-PL", 1), ("C-PL", fc.H + 1)):
        F = fm(con, k); c = D[code][1]; g = ph.FastAUC(ym[~dev], pc.fit_predict(F.loc[dev, c], ym[dev], [F.loc[~dev, c]], seeds=(42,), trees=a.trees)[0])()
        fc.stop_or_warn(abs(g - reg[code]) <= fc.TOL, a, say, f"registered cohort, temporal test, {code}: {g:.4f} (registered {reg[code]:.4f})")
    # the frozen Study 1 on the new cohort
    pm = lambda d, k: pc.features_mimic(con, d.assign(rid=d.stay_id, wend=d.t0 + pd.Timedelta(hours=k))).rename(columns={"rid": "stay_id"}); pe = lambda d, k: pc.features_eicu(con, d.assign(rid=d.stay_id, wend_hr=d.t0_hr + k)).rename(columns={"rid": "stay_id"})
    au, co, ns, prim = study1_rt.run(m, e, feats, pm, pe, horizons=(fc.H,), nboot=a.nboot, trees=a.trees, say=say, min_events=a.min_events); co["role"] = co.role.str.replace("PRIMARY E1", "E1, published limits", regex=False)
    R = pd.read_csv(f"{a.out}/study1/study1_contrasts.csv"); R = R[R.H == fc.H][["dataset", "contrast", "estimate", "ci95_lo", "ci95_hi"]]; q = co.merge(R, on=["dataset", "contrast"], how="left", suffixes=("", "_registered"))
    o.save(au, "auroc"); o.save(q, "contrasts"); o.save(ns, "ns"); say("\nCONTRASTS, published limits next to the registered cohort\n" + q[["dataset", "contrast", "estimate", "ci95_lo", "ci95_hi", "p_two_sided", "estimate_registered", "ci95_lo_registered", "ci95_hi_registered"]].round(4).to_string(index=False))
    # E1 without haemodynamic inputs (D13 a)
    mm, ee, fm, fe, ym, ye, dev, folds = fc.study1_frames(a, con, m, e); T, V, X = {}, {}, {}
    for d, k in (("B", 1), ("C", fc.H + 1)):
        F, G = fm(con, k), fe(con, k); T[d], X[d] = pc.fit_predict(F.loc[dev, cols], ym[dev], [F.loc[~dev, cols], G[cols]], seeds=(42,), trees=a.trees); V[d] = fc.oof(F, cols, ym, folds, a.trees)
    H = []
    for i, (ds, y, cl, p) in enumerate(((fc.TEST, ym[~dev], mm.subject_id.values[~dev], T), (fc.CV, ym, mm.subject_id.values, V), (fc.EICU, ye, ee.hospitalid.values, X))):
        if y.sum() >= a.min_events: H += fc.rows_from(fc.diff_boot(y, cl, {"-PL -HD": (p["C"], p["B"])}, a.nboot, 6400 + i), y, cl, a.nboot, dataset=ds)
    H = pd.DataFrame(H); o.save(H, "without_haemodynamics")
    if len(H): say("\nE1 WITHOUT HAEMODYNAMIC INPUTS, published limits\n" + H[["dataset", "n", "events", "auroc_B", "auroc_C", "estimate", "ci95_lo", "ci95_hi", "p_two_sided"]].round(4).to_string(index=False))
    say("\n" + (verdict("E1, temporal test", prim) if prim else "E1, temporal test: not estimated (D7)"))


def part_theta(a):
    o, _, m, e, feats, con = setup(a, "theta"); say = o.say
    _, th, sm, _, prim = s2.run(m, e, feats, lambda w, h: pc.features_mimic(con, w, h), lambda w, h: pc.features_eicu(con, w, h), deltas=[-4, -1, 2], nboot=a.nboot, trees=a.trees, exploratory=False, say=say, min_events=a.min_events)
    th["role"] = th.role.str.replace("PRIMARY E2 (Theta)", "Theta, published limits", regex=False); R = pd.read_csv(f"{a.out}/study2/study2_theta.csv")[["database", "input_set", "quantity", "estimate", "ci95_lo", "ci95_hi"]]
    q = th.merge(R, on=["database", "input_set", "quantity"], how="left", suffixes=("", "_registered")); o.save(q, "theta"); o.save(sm, "sampling")
    say("\nTHETA, published limits next to the registered cohort\n" + q[["database", "input_set", "quantity", "estimate", "ci95_lo", "ci95_hi", "p_two_sided", "estimate_registered", "ci95_lo_registered", "ci95_hi_registered"]].round(4).to_string(index=False)); say("\n" + verdict("Theta, X-OD-ext", prim))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project")); ap.add_argument("--mimic_root", default="/content/mimic")
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--trees", type=int, default=500); ap.add_argument("--min_events", type=int, default=100)
    ap.add_argument("--parts", default=",".join(PARTS)); ap.add_argument("--test_mode", action="store_true", help="synthetic tests only"); a = ap.parse_args(argv)
    if ph.frozen_hash() != ph.FROZEN: sys.exit("STOP: scripts/*.py are not the frozen release v2.0.0-prereg.")
    P = a.parts.split(","); D = os.path.join(a.out, "published_limits")
    for p in P:
        done = os.path.join(D, p, "RUN_DONE.txt")
        if os.path.exists(done): print(f"already finished: {p}", flush=True); continue
        print(f"\n===== {p} (started {time.strftime('%H:%M')} UTC)", flush=True); t = time.time(); {"cohort": part_cohort, "study1": part_study1, "theta": part_theta}[p](a)
        open(done, "w").write("ok\n"); print(f"===== {p} finished in {(time.time() - t) / 60:.0f} min", flush=True)
    print("\n" + "=" * 90 + "\nFINAL SUMMARY: copy everything below to Claude\n" + "=" * 90)
    for p in P:
        for f in sorted(glob.glob(os.path.join(D, p, "*.csv"))):
            try: print(f"\n--- {p}/{os.path.basename(f)}\n" + pd.read_csv(f).round(4).to_csv(index=False))
            except pd.errors.EmptyDataError: pass
        for l in open(os.path.join(D, p, "log.txt")):
            if l.startswith(("READING RULE", "CHECK", "registered cohort rebuilt", "hourly SOFA of")): print(l.rstrip())
    print("PUBLISHED LIMITS FINISHED")


if __name__ == "__main__":
    main()
