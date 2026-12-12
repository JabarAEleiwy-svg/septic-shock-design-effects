"""rt_summary.py -- aggregated event counts of the real-time cohort (protocol Sections 4, 6, 7 and 8).
Counts only; no model is fitted (permitted dry run, protocol Section 12).
Usage in Colab (one line):   !python /content/rt_summary.py
Reads the private cohort files written by rt_cohort.py and writes rt_counts.csv (aggregated, safe to share)."""
import glob, os, sys
import numpy as np, pandas as pd

DRIVE = os.environ.get("RT_DRIVE", "/content/drive/MyDrive")
MIMIC_ROOT = os.environ.get("RT_MIMIC_ROOT", "/content/mimic")
EICU = os.environ.get("RT_EICU", "/content/eicu/eicu-collaborative-research-database-2.0"
                                 "/eicu-collaborative-research-database-2.0")
OD = os.path.join(DRIVE, "sepsis_project", "rt_cohort")
DEV = {"2008 - 2010", "2011 - 2013", "2014 - 2016"}

hits = glob.glob(os.path.join(MIMIC_ROOT, "**", "patients.csv.gz"), recursive=True)
if len(hits) != 1:
    sys.exit(f"STOP: expected one patients.csv.gz under {MIMIC_ROOT}, found {hits}")
pts = pd.read_csv(hits[0], usecols=["subject_id", "anchor_year_group"])

m = pd.read_parquet(os.path.join(OD, "cohort_rt_mimic.parquet"))
m = m[m.keep_primary].merge(pts, on="subject_id", how="left")
m["split"] = np.where(m.anchor_year_group.isin(DEV), "development 2008-2016", "temporal test 2017-2022")
m["o"] = m.hours_to_shock                                   # onset hour counted from t0 (NaN = no shock)
m["icu_h"] = (m.outtime - m.index_time) / pd.Timedelta(hours=1)   # hours from t0 to ICU discharge

e = pd.read_parquet(os.path.join(OD, "cohort_rt_eicu.parquet"))
e = e[e.keep_primary].copy()
ep = pd.read_csv(os.path.join(EICU, "patient.csv.gz"), usecols=["patientunitstayid", "unitdischargeoffset"])
e = e.merge(ep.rename(columns={"patientunitstayid": "stay_id"}), on="stay_id", how="left")
e["o"] = e.hours_to_shock.where(e.shock == 1)
e["icu_h"] = e.unitdischargeoffset / 60.0 - e.t0_hr

rows = []
def add(db, group, measure, value):
    rows.append(dict(database=db, group=group, measure=measure, value=value))

def summarise(db, d, group):
    ev = d[d.o.notna() & (d.o >= 1)]
    add(db, group, "stays", len(d)); add(db, group, "events (shock after t0)", len(ev))
    for H in (6, 24):                                        # Study 1 analysis set: in ICU until t0 + H + 1 h
        a = d[d.icu_h >= H + 1]
        add(db, group, f"Study 1 H={H}: analysis-set stays", len(a))
        add(db, group, f"Study 1 H={H}: events with onset in (t0, t0+{H}h]", int(((a.o >= 1) & (a.o <= H)).sum()))
    s2 = ev[(ev.o >= 7) & (ev.icu_h >= ev.o + 4)]            # Study 2 events: onset >= 7 h, in ICU until onset + 4 h
    add(db, group, "Study 2: events with onset >= 7 h and in ICU at onset + 4 h", len(s2))
    if len(ev):
        add(db, group, "onset hours after t0: median", float(ev.o.median()))
        add(db, group, "onset hours after t0: 25th percentile", float(ev.o.quantile(.25)))
        add(db, group, "onset hours after t0: 75th percentile", float(ev.o.quantile(.75)))
        for lo, hi in [(1, 3), (4, 6), (7, 12), (13, 24), (25, 72), (73, 10 ** 6)]:
            lab = f"{lo}-{hi} h" if hi < 10 ** 6 else f">{lo - 1} h"
            add(db, group, f"events with onset {lab}", int(((ev.o >= lo) & (ev.o <= hi)).sum()))

summarise("MIMIC-IV", m, "all years")
for g, d in m.groupby("split"):
    summarise("MIMIC-IV", d, g)
summarise("eICU-CRD", e, "all stays")
add("eICU-CRD", "all stays", "hospitals", int(e.hospitalid.nunique()))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OD, "rt_counts.csv"), index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(out.pivot_table(index="measure", columns=["database", "group"], values="value", aggfunc="first", sort=False).to_string())
print("\nSaved:", os.path.join(OD, "rt_counts.csv"), "(aggregated counts, safe to share)")
