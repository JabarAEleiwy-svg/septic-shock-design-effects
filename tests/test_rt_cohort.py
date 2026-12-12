"""Tests of scripts/rt_cohort.py on hand-made synthetic tables (no patient data).
Every expected value below was worked out by hand from the rules of protocol Section 4 (OSF https://osf.io/rbkyv)
and from the v1.3.3 notebook.  Run:  python tests/test_rt_cohort.py"""
import os, sys
import numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import rt_cohort as rc

T = pd.Timestamp
FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond: FAIL.append(name)


# ------------------------------------------------------------------------------------------------ MIMIC-like tables
def mimic_tables():
    icu = []      # subject, hadm, stay, intime, outtime, age
    abx, micro = [], []
    def stay(sid, hadm, intime, los_h=120, age=60):
        icu.append(dict(subject_id=sid, hadm_id=hadm, stay_id=sid, intime=T(intime), outtime=T(intime) + pd.Timedelta(hours=los_h), age=age))
    # 1: antibiotic, then timed culture 5.5 h later -> def 09:10, known 14:40 -> t0 14:00 (v1.3.3 index 10:00)
    stay(1, 10, "2150-01-01 10:20"); abx.append((10, "2150-01-01 09:10")); micro.append((10, 101, "2150-01-01 14:40", "2150-01-01"))
    # 2: date-only culture, antibiotic 06:30 same day -> def 00:00, known 23:59:59 -> t0 23:00 (v1.3.3 index 02:00)
    stay(2, 20, "2150-02-01 02:00"); abx.append((20, "2150-02-01 06:30")); micro.append((20, 201, None, "2150-02-01"))
    # 3: one specimen with a timed (08:15) and an untimed row; antibiotic 07:00 -> specimen time 08:15 -> t0 08:00;
    #    v1.3.3 kept an extra midnight time for the same specimen -> index 06:00 (ICU admission hour)
    stay(3, 30, "2150-03-01 06:00"); abx.append((30, "2150-03-01 07:00"))
    micro += [(30, 301, "2150-03-01 08:15", "2150-03-01"), (30, 301, None, "2150-03-01")]
    # 4: valid pair but SOFA never >= 2 -> no t0
    stay(4, 40, "2150-04-01 10:00"); abx.append((40, "2150-04-01 10:30")); micro.append((40, 401, "2150-04-01 11:00", "2150-04-01"))
    # 5: several pairs -> minimum E(p) = 20:00 (antibiotic 10:00 + culture 20:00 the same day)
    stay(5, 50, "2150-05-01 09:30"); abx += [(50, "2150-05-01 10:00"), (50, "2150-05-01 22:00")]
    micro += [(50, 501, "2150-05-01 20:00", "2150-05-01"), (50, 502, "2150-05-03 09:00", "2150-05-03")]
    # 6: pair 3 days before ICU admission -> outside the infection window
    stay(6, 60, "2150-06-04 10:00"); abx.append((60, "2150-06-01 10:00")); micro.append((60, 601, "2150-06-01 11:00", "2150-06-01"))
    # 7 and 8: discharge at 12:30; known 11:50 -> t0 11:00, 12:00 < 12:30 kept; known 12:10 -> t0 12:00, 13:00 >= 12:30 not kept
    stay(7, 70, "2150-07-01 00:30", los_h=12); abx.append((70, "2150-07-01 00:40")); micro.append((70, 701, "2150-07-01 11:50", "2150-07-01"))
    stay(8, 80, "2150-08-01 00:30", los_h=12); abx.append((80, "2150-08-01 00:40")); micro.append((80, 801, "2150-08-01 12:10", "2150-08-01"))
    # 9: shock already running at t0 -> excluded from the primary cohort
    stay(9, 90, "2150-09-01 10:00"); abx.append((90, "2150-09-01 10:10")); micro.append((90, 901, "2150-09-01 10:20", "2150-09-01"))
    # 10/11: same admission; the first stay has no pair in its window, the second has -> stay 11 is the cohort stay
    stay(10, 100, "2150-10-01 00:00", los_h=24); stay(11, 100, "2150-10-05 01:00")
    abx.append((100, "2150-10-05 02:00")); micro.append((100, 1001, "2150-10-05 03:00", "2150-10-05"))
    # 12: younger than 18 -> excluded from icu_all by the loader rule (applied here by hand)
    icu_df = pd.DataFrame(icu)
    abx_df = pd.DataFrame(abx, columns=["hadm_id", "abx_time"]).assign(abx_time=lambda d: pd.to_datetime(d.abx_time))
    micro_df = pd.DataFrame(micro, columns=["hadm_id", "micro_specimen_id", "charttime", "chartdate"])
    micro_df["charttime"] = pd.to_datetime(micro_df.charttime); micro_df["chartdate"] = pd.to_datetime(micro_df.chartdate).dt.date
    # hourly SOFA: >= 2 everywhere except stay 4; vasopressor + lactate 3 from 2 h before t0 in stay 9, and 5 h after t0 in stay 1
    rows = []
    for r in icu_df.itertuples():
        hrs = pd.date_range(r.intime.floor("h") - pd.Timedelta(hours=24), min(r.outtime.floor("h"), r.intime.floor("h") + pd.Timedelta(hours=168)), freq="h")
        for h in hrs:
            sofa = 0 if r.stay_id == 4 else 3
            pressor, lac = 0, 1.0
            if r.stay_id == 9 and h >= T("2150-09-01 08:00"): pressor, lac = 1, 3.0
            if r.stay_id == 1 and h >= T("2150-01-01 19:00"): pressor, lac = 1, 3.0
            rows.append(dict(stay_id=r.stay_id, hr=h, sofa=sofa, lactate=lac, any_pressor=pressor))
    return icu_df, abx_df, micro_df, pd.DataFrame(rows)


def run_mimic(midnight_abx=False, midnight_cx=False, extra_abx=None):
    icu, abx, micro, sofa = mimic_tables()
    if extra_abx is not None: abx = pd.concat([abx, extra_abx], ignore_index=True)
    con = duckdb.connect()
    for n, d in [("icu_all", icu), ("abx_raw", abx), ("micro_raw", micro), ("sofa", sofa)]:
        con.register(n + "_df", d); con.execute(f"CREATE TABLE {n} AS SELECT * FROM {n}_df")
    con.execute("ALTER TABLE micro_raw ALTER chartdate TYPE DATE")
    rc.mimic_shock(con); rc.mimic_abx(con, midnight_abx); rc.mimic_cx(con, midnight_cx); rc.mimic_pairs(con)
    rc.mimic_rt(con); rc.mimic_rt_final(con); rc.mimic_legacy(con)
    return con


def test_mimic():
    con = run_mimic()
    rt = con.execute("SELECT * FROM rt_final").df().set_index("stay_id")
    leg = con.execute("SELECT * FROM legacy").df().set_index("stay_id")
    t0 = lambda s: rt.loc[s, "t0"] if s in rt.index else None
    check("culture after antibiotic: t0 = hour of the culture", t0(1) == T("2150-01-01 14:00"), t0(1))
    check("date-only culture: known at 23:59:59 -> t0 23:00", t0(2) == T("2150-02-01 23:00"), t0(2))
    check("date-only culture flagged as setting known time", bool(rt.loc[2, "known_from_dateonly"]), rt.loc[2, "known_from_dateonly"])
    check("mixed specimen: earliest timed row used -> t0 08:00", t0(3) == T("2150-03-01 08:00"), t0(3))
    cx = con.execute("SELECT * FROM cx WHERE micro_specimen_id = 301").df()
    check("mixed specimen: one row, flagged mixed, not date-only", len(cx) == 1 and bool(cx.mixed[0]) and not bool(cx.date_only[0]), cx)
    check("pair that never reaches SOFA >= 2 is dropped", 4 not in rt.index, rt.index.tolist())
    check("several pairs: minimum E(p) taken", t0(5) == T("2150-05-01 20:00"), t0(5))
    check("pair outside the infection window: no candidate", 6 not in rt.index and 6 not in leg.index)
    check("t0 + 1 h before discharge is kept", bool(rt.loc[7, "in_icu_at_pred"]), rt.loc[7, "in_icu_at_pred"])
    check("t0 + 1 h after discharge is not kept", t0(8) == T("2150-08-01 12:00") and not bool(rt.loc[8, "in_icu_at_pred"]), rt.loc[8])
    check("shock at or before t0 excluded from primary cohort", bool(rt.loc[9, "shock_at_or_before_t0"]) and not bool(rt.loc[9, "keep_primary"]))
    check("shock after t0 kept, onset 5 h later", bool(rt.loc[1, "keep_primary"]) and rt.loc[1, "shock_time"] - rt.loc[1, "t0"] == pd.Timedelta(hours=5))
    check("first qualifying stay of the admission is used (RT)", 11 in rt.index and 10 not in rt.index, rt.index.tolist())
    check("first qualifying stay of the admission is used (v1.3.3)", 11 in leg.index and 10 not in leg.index, leg.index.tolist())
    # v1.3.3 reproduction by hand
    check("v1.3.3 index, stay 1 = ICU admission hour 10:00", leg.loc[1, "index_time"] == T("2150-01-01 10:00"), leg.loc[1])
    check("v1.3.3 index, stay 2 = 02:00 (midnight culture)", leg.loc[2, "index_time"] == T("2150-02-01 02:00"), leg.loc[2])
    check("v1.3.3 index, stay 3 = 06:00 (extra midnight time)", leg.loc[3, "index_time"] == T("2150-03-01 06:00"), leg.loc[3])
    check("v1.3.3 excludes stay 9 (shock before index)", 9 not in leg.index)
    # no t0 is ever earlier than the v1.3.3 index for the same stay
    both = rt.join(leg, how="inner")
    check("RT t0 never earlier than v1.3.3 index", bool((both.t0 >= both.index_time).all()), both[["t0", "index_time"]])


def test_midnight_rules():
    con = duckdb.connect()
    ts = [T("2150-01-01") + pd.Timedelta(days=d) for d in range(46)]                       # 46 at 00:00:00
    ts += [T("2150-01-01") + pd.Timedelta(days=d, hours=h) for h in range(1, 24) for d in range(2)]   # 2 at each other hour
    ts += [T("2150-01-01 05:17:00")]                                                         # not a whole hour: ignored
    con.register("t_df", pd.DataFrame({"x": ts})); con.execute("CREATE TABLE t AS SELECT * FROM t_df")
    r, n0, nx = rc.midnight_ratio(con, "t", "x")
    check("midnight ratio = 46 / (46/23) = 23", abs(r - 23) < 1e-9 and n0 == 46 and nx == 46, (r, n0, nx))
    # antibiotic ordered at exactly 00:00:00 becomes date-only when the audit flags it
    extra = pd.DataFrame({"hadm_id": [70], "abx_time": [T("2150-07-01 00:00:00")]})
    con = run_mimic(midnight_abx=True, extra_abx=extra)
    a = con.execute("SELECT * FROM abx WHERE abx_time = TIMESTAMP '2150-07-01 00:00:00'").df()
    check("midnight antibiotic known at 23:59:59 when flagged", a.abx_known[0] == T("2150-07-01 23:59:59"), a)
    b = con.execute("SELECT * FROM abx WHERE abx_time = TIMESTAMP '2150-01-01 09:10:00'").df()
    check("timed antibiotic unchanged when flagged", b.abx_known[0] == T("2150-01-01 09:10:00"), b)


# ------------------------------------------------------------------------------------------------ eICU-like tables
def test_eicu():
    con = duckdb.connect()
    pat = pd.DataFrame(dict(stay_id=[1, 2, 3, 4, 5], outoffset=[5000, 5000, 5000, 5000, 100]))
    abx = pd.DataFrame(dict(stay_id=[1, 2, 3, 4, 5], abx_t=[30, -90, 60, 10, 10]))
    cx = pd.DataFrame(dict(stay_id=[1, 3, 5], cx_t=[300, 1000, 100]))
    dx = pd.DataFrame(dict(stay_id=[2, 3], dx_t=[-30, 200]))
    rows = []
    for r in pat.itertuples():
        for h in range(-24, min(int(np.floor(r.outoffset / 60)), 168) + 1):
            rows.append(dict(stay_id=r.stay_id, hr=h, sofa=3, lactate=1.0, any_pressor=0))
    for n, d in [("e_pat", pat), ("e_abx", abx), ("e_cx", cx), ("e_dx", dx), ("e_sofa", pd.DataFrame(rows))]:
        con.register(n + "_df", d); con.execute(f"CREATE TABLE {n} AS SELECT * FROM {n}_df")
    rc.eicu_rt(con)
    rt = con.execute("SELECT * FROM e_rt").df().set_index("stay_id"); leg = con.execute("SELECT * FROM e_legacy").df().set_index("stay_id")
    check("eICU: culture at 300 min -> known 300 -> t0 hour 5", rt.loc[1, "t0_hr"] == 5, rt.loc[1])
    check("eICU: v1.3.3 index for the same stay = 0", leg.loc[1, "index_hr"] == 0, leg.loc[1])
    check("eICU: negative offsets floor to negative hours, t0 = max(-1, SOFA, 0) = 0", rt.loc[2, "t0_hr"] == 0 and rt.loc[2, "known_t"] == -30, rt.loc[2])
    check("eICU: earliest of culture (1000) and diagnosis (200) -> known 200 -> hour 3", rt.loc[3, "t0_hr"] == 3 and rt.loc[3, "known_t"] == 200, rt.loc[3])
    check("eICU: no culture and no diagnosis -> not a candidate", 4 not in rt.index and 4 not in leg.index)
    check("eICU: t0 + 1 h after unit discharge -> not kept", rt.loc[5, "t0_hr"] == 1 and not bool(rt.loc[5, "in_icu_at_pred"]), rt.loc[5])


def test_sofa_port():
    """The port of notebook cell 23 on a two-hour toy stay: platelets 40 -> coagulation 3; norepinephrine 0.2 -> CV 4;
    no GCS charted -> CNS 0; PaO2 60 with FiO2 0.5 -> P/F 120 -> respiratory 3; creatinine 2.5 -> renal 2."""
    con = duckdb.connect()
    cohort = pd.DataFrame(dict(stay_id=[1], subject_id=[1], intime=[T("2150-01-02 00:10")], outtime=[T("2150-01-02 02:30")]))
    chart = pd.DataFrame(dict(stay_id=[1], charttime=[T("2150-01-02 00:20")], itemid=[223835], valuenum=[50.0]))
    lab = pd.DataFrame(dict(subject_id=[1, 1, 1], charttime=[T("2150-01-02 00:30")] * 3, itemid=[51265, 50821, 50912], valuenum=[40.0, 60.0, 2.5]))
    vaso = pd.DataFrame(dict(stay_id=[1], starttime=[T("2150-01-02 01:10")], endtime=[T("2150-01-02 02:00")], itemid=[221906], rate=[0.2]))
    for n, d in [("cohort", cohort), ("chart_sub", chart), ("lab_sub", lab), ("vaso_sub", vaso)]:
        con.register(n + "_df", d); con.execute(f"CREATE TABLE {n} AS SELECT * FROM {n}_df")
    rc.sofa_from_subsets(con)
    s = con.execute("SELECT * FROM sofa_new ORDER BY hr").df().set_index("hr")
    h0, h1 = s.loc[T("2150-01-02 00:00")], s.loc[T("2150-01-02 01:00")]
    check("SOFA port: grid starts 24 h before admission hour", s.index.min() == T("2150-01-01 00:00"), s.index.min())
    check("SOFA port: hour 00 components", (h0.s_coag, h0.s_resp, h0.s_renal, h0.s_cv, h0.s_cns) == (3, 3, 2, 0, 0), h0)
    check("SOFA port: hour 01 adds norepinephrine 0.2 -> CV 4, worst-of-24 h keeps the rest", (h1.s_cv, h1.sofa, h1.any_pressor) == (4, 12, 1), h1)


if __name__ == "__main__":
    test_mimic(); test_midnight_rules(); test_eicu(); test_sofa_port()
    print(f"\n{'ALL TESTS PASSED' if not FAIL else str(len(FAIL)) + ' FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)
