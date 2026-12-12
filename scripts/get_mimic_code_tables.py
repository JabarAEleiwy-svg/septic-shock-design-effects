#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
get_mimic_code_tables.py -- downloads the MIMIC Code Repository concepts needed by concordance_mimic_code.py (protocol
Section 10, ancillary validation) from the official BigQuery dataset physionet-data.mimiciv_3_1_derived (the mimic-code concepts built from MIMIC-IV v3.1).
The release is checked from its _metadata table when readable, otherwise from the version-specific dataset name, and written
to mimic_code_metadata.csv.

Tables: sepsis3 (all rows), sofa and vasoactive_agent (only the stays of the RT candidate file, passed as a query parameter).
Needs: Colab, credentialed PhysioNet access linked to the Google account (BigQuery), and a Google Cloud project id for billing
(a free BigQuery sandbox project is enough; the queries scan a few GB).
Usage in Colab:  !cd /content/repo && python scripts/get_mimic_code_tables.py --project <your-project-id>
   (run   from google.colab import auth; auth.authenticate_user()   in a cell first)
Outputs (PRIVATE, patient level, in --out/mimic_code): sepsis3.parquet, sofa.parquet, vasoactive_agent.parquet;
         mimic_code_metadata.csv (aggregated).
"""
import argparse, os, sys
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Google Cloud project id used to run the queries")
    ap.add_argument("--out", default="/content/drive/MyDrive/sepsis_project")
    ap.add_argument("--dataset", default="physionet-data.mimiciv_3_1_derived")
    ap.add_argument("--require_version", default="3.1")
    a = ap.parse_args()
    from google.cloud import bigquery
    OD = os.path.join(a.out, "mimic_code"); os.makedirs(OD, exist_ok=True)
    cli = bigquery.Client(project=a.project)
    try:                                    # version table written by the mimic-code build (absent in some datasets)
        meta = cli.query(f"SELECT attribute, value FROM `{a.dataset}._metadata`").to_dataframe()
        ver = str(meta.set_index("attribute").value.get("mimic_version", ""))
    except Exception as ex:                 # version-specific dataset name (mimiciv_3_1_derived) states the release
        tag = a.dataset.split(".")[-1]
        ver = "3.1" if "3_1" in tag else ""
        meta = pd.DataFrame([dict(attribute="mimic_version", value=ver),
                               dict(attribute="source", value=f"dataset name {a.dataset} (no readable _metadata: {str(ex)[:80]})")])
    meta = pd.concat([meta, pd.DataFrame([dict(attribute="dataset", value=a.dataset)])], ignore_index=True)
    print(meta.to_string(index=False))
    meta.to_csv(os.path.join(OD, "mimic_code_metadata.csv"), index=False)
    if a.require_version and not ver.startswith(a.require_version):
        sys.exit(f"STOP: {a.dataset} is not identified as MIMIC-IV {a.require_version} (found '{ver}').")
    ids = pd.read_parquet(os.path.join(a.out, "rt_cohort", "cohort_rt_mimic.parquet"), columns=["stay_id"]).stay_id.astype(int).tolist()
    cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter("ids", "INT64", ids)])
    jobs = {"sepsis3": (f"SELECT * FROM `{a.dataset}.sepsis3`", None),
            "sofa": (f"""SELECT stay_id, hr, starttime, endtime, respiration_24hours, coagulation_24hours, liver_24hours,
                                cardiovascular_24hours, cns_24hours, renal_24hours, sofa_24hours
                         FROM `{a.dataset}.sofa` WHERE stay_id IN UNNEST(@ids)""", cfg),
            "vasoactive_agent": (f"SELECT * FROM `{a.dataset}.vasoactive_agent` WHERE stay_id IN UNNEST(@ids)", cfg)}
    for name, (q, c) in jobs.items():
        df = cli.query(q, job_config=c).to_dataframe()
        df.to_parquet(os.path.join(OD, name + ".parquet"), index=False)
        print(f"{name}: {len(df):,} rows, {df.stay_id.nunique():,} stays")
    print(f"DONE. Files in {OD} (patient level, private).  Next: python scripts/concordance_mimic_code.py")


if __name__ == "__main__":
    main()
