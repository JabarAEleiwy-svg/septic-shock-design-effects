"""registered_counts.py -- counts reported in DEVIATIONS.md D12 (added after the run; no model is fitted).
Usage in Colab:   %run /content/repo/colab/registered_counts.py
Prints aggregated counts only (counts below 10 as <10) and changes no file."""
import os, glob, sys
if os.path.isdir("/content") and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive; drive.mount("/content/drive")
import pandas as pd, duckdb
OUT = os.environ.get("RT_OUT", "/content/drive/MyDrive/sepsis_project"); RT = OUT + "/rt_cohort"
con = duckdb.connect(); show = lambda k: str(k) if k == 0 or k >= 10 else "<10"
m = pd.read_parquet(RT + "/cohort_rt_mimic.parquet"); e = pd.read_parquet(RT + "/cohort_rt_eicu.parquet")
m1, e1 = m[m.keep_primary], e[e.keep_primary]
print(f"Cohorts: MIMIC-IV {len(m1):,} (expected 31,026); eICU-CRD {len(e1):,} (expected 5,308)")

print("\n1) eICU-CRD IN-HOSPITAL DEATH")
src = None
for f in [OUT + "/cohort_eicu.parquet", OUT + "/features_eicu.parquet"] + glob.glob("/content/**/patient.csv.gz", recursive=True):
    if not os.path.exists(f): continue
    if f.endswith(".gz"):
        if "hospitaldischargestatus" not in pd.read_csv(f, nrows=0).columns: continue
        p = pd.read_csv(f, usecols=["patientunitstayid", "hospitaldischargestatus"]).rename(columns={"patientunitstayid": "stay_id"})
    else:
        c = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").df().column_name.tolist()
        if "hospitaldischargestatus" not in c or "stay_id" not in c: continue
        p = pd.read_parquet(f, columns=["stay_id", "hospitaldischargestatus"]).drop_duplicates("stay_id")
    if e1.stay_id.isin(p.stay_id).all(): src = f; break
if src is None:
    print("   NOT AVAILABLE: patient.csv.gz is needed.")
else:
    s = e1[["stay_id"]].merge(p, on="stay_id", how="left").hospitaldischargestatus.fillna("").astype(str).str.strip()
    d, a, n = int((s == "Expired").sum()), int((s == "Alive").sum()), len(s)
    print(f"   source {os.path.basename(src)}: expired {d:,}; alive {a:,}; status not recorded {show(n - d - a)}; deaths/all stays {100*d/n:.1f}%")

print("\n2) VASOPRESSOR AFTER t0 WITHOUT A QUALIFYING LACTATE (counted as non-events)")
R = lambda f: f"SELECT stay_id, hr, lactate, any_pressor FROM read_parquet('{f}')"
ms = R(OUT + "/sofa_hourly.parquet")
if os.path.exists(RT + "/sofa_hourly_rt_extra.parquet"): ms += " UNION ALL " + R(RT + "/sofa_hourly_rt_extra.parquet")
es = R(OUT + "/sofa_hourly_eicu.parquet")
for name, c, t0, q in (("MIMIC-IV", m1, "index_time", ms), ("eICU-CRD", e1, "t0_hr", es)):
    sk = c.shock_time.notna() if "shock_time" in c else c.shock_hr.notna()
    con.register("c", pd.DataFrame(dict(stay_id=c.stay_id.values, t0=c[t0].values, shock=sk.values)))
    v = con.execute(f"""WITH w AS (SELECT s.stay_id, s.hr, s.any_pressor, c.t0, c.shock,
          MAX(s.lactate) OVER (PARTITION BY s.stay_id ORDER BY s.hr ROWS BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS lac
          FROM ({q}) s JOIN c USING (stay_id))
        SELECT stay_id, BOOL_OR(shock) AS shock, MAX(lac) AS lac FROM w WHERE any_pressor = 1 AND hr > t0 GROUP BY stay_id""").df()
    x = v[~v.shock.astype(bool)]
    print(f"   {name}: vasopressor after t0 {show(len(v))}; of these, not a shock event {show(len(x))} "
          f"(no lactate within 6 h {show(int(x.lac.isna().sum()))}; lactate never above 2 {show(int(x.lac.notna().sum()))}); events {show(int(v.shock.sum()))}")

print("\n3) eICU-CRD HOSPITALS WITHOUT ANY RECORDED VASOPRESSOR")
con.register("h", e[["stay_id", "hospitalid", "keep_primary"]])
h = con.execute(f"""SELECT h.hospitalid, BOOL_OR(h.keep_primary) AS incohort, COALESCE(MAX(s.any_pressor), 0) AS v, COUNT(DISTINCT CASE WHEN h.keep_primary THEN h.stay_id END) AS n
    FROM h LEFT JOIN ({es}) s USING (stay_id) GROUP BY 1""").df(); h = h[h.incohort]
print(f"   {int((h.v == 0).sum())} of {len(h)} hospitals; they hold {show(int(h[h.v == 0].n.sum()))} of {len(e1):,} cohort stays")
print("\nFINISHED")
