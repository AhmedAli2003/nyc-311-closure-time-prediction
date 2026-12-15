"""Download a small, reproducible sample of NYC 311 service requests.

Source: City of New York, "311 Service Requests from 2020 to Present"
Dataset ID: erm2-nwe9  (https://data.cityofnewyork.us/resource/erm2-nwe9)

What this script does
---------------------
1. For each month of 2024 it asks the official Socrata API for the CLOSED
   requests of the selected types whose `unique_key` ends in "37". Request
   numbers are given in order of arrival, so this is a ~1% systematic sample
   spread across every day and hour (not "the first N rows").
2. Inside each (request type, month) group at most 40 rows are kept, using a
   fixed random seed, so common types do not dominate and the sample is
   reproducible.
3. Only the columns needed for the project are requested. No addresses,
   coordinates, ZIP codes, free text or resolution descriptions are downloaded.
4. The result is saved to data/nyc_311_sample.csv plus a small provenance file.

Run:  python download_data.py
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
YEAR = 2024
ROWS_PER_TYPE_PER_MONTH = 40
KEY_SUFFIX = "37"   # keep requests whose unique_key ends with these digits
SEED = 42

# Request types chosen BEFORE modelling: common, physical/environmental city
# services handled by different agencies (no police noise/parking complaints,
# which usually close within hours). The choice was not based on model errors.
COMPLAINT_TYPES = [
    "Street Condition",          # DOT
    "Street Light Condition",    # DOT
    "Traffic Signal Condition",  # DOT
    "Water System",              # DEP
    "Sewer",                     # DEP
    "Rodent",                    # DOHMH
    "Dirty Condition",           # DSNY
    "Missed Collection",         # DSNY
    "Illegal Dumping",           # DSNY
    "Damaged Tree",              # DPR
    "HEAT/HOT WATER",            # HPD
    "UNSANITARY CONDITION",      # HPD
]

# Only the fields we need. `unique_key` is kept for de-duplication only.
FIELDS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "borough",
    "open_data_channel_type",
]

OUT_CSV = Path("data/nyc_311_sample.csv")
OUT_META = Path("data/sample_provenance.json")


def month_range(year, month):
    start = f"{year}-{month:02d}-01T00:00:00"
    if month == 12:
        end = f"{year + 1}-01-01T00:00:00"
    else:
        end = f"{year}-{month + 1:02d}-01T00:00:00"
    return start, end


def fetch_month(month):
    start, end = month_range(YEAR, month)
    types_sql = ", ".join("'" + t.replace("'", "''") + "'" for t in COMPLAINT_TYPES)
    params = {
        "$select": ",".join(FIELDS),
        "$where": (
            f"complaint_type in ({types_sql}) "
            f"AND created_date >= '{start}' AND created_date < '{end}' "
            f"AND closed_date IS NOT NULL "
            f"AND unique_key like '%{KEY_SUFFIX}'"
        ),
        "$order": "unique_key",
        "$limit": 50000,
    }
    for attempt in range(3):
        try:
            r = requests.get(API_URL, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as err:
            print(f"   retry {attempt + 1} after error: {err}")
            time.sleep(5)
    raise RuntimeError(f"Could not download month {month}")


def main():
    rows = []
    for month in range(1, 13):
        batch = fetch_month(month)
        rows.extend(batch)
        print(f"Month {month:2d}: {len(batch):5d} rows  (total {len(rows)})")

    df = pd.DataFrame(rows, columns=FIELDS)
    before = len(df)
    df = df.drop_duplicates(subset="unique_key")
    downloaded_unique = len(df)

    # Balance: at most N rows per (type, month), reproducible with a fixed seed.
    df["_month"] = df["created_date"].str[:7]
    df["_rand"] = df.sample(frac=1, random_state=SEED).groupby(["complaint_type", "_month"]).cumcount()
    df = df[df["_rand"] < ROWS_PER_TYPE_PER_MONTH].drop(columns=["_month", "_rand"])
    df = df.sort_values("created_date").reset_index(drop=True)

    OUT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    meta = {
        "source": "NYC Open Data - 311 Service Requests from 2020 to Present (erm2-nwe9)",
        "api_url": API_URL,
        "dataset_page": "https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9",
        "terms_of_use": "https://data.cityofnewyork.us/stories/s/Terms-of-Use/k9k7-3cje",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "period": f"created_date in calendar year {YEAR}",
        "filters": "closed_date IS NOT NULL; complaint_type in list below",
        "sampling": (
            f"unique_key ends with '{KEY_SUFFIX}' (~1% systematic sample), then at most "
            f"{ROWS_PER_TYPE_PER_MONTH} rows per complaint type per month (random_state={SEED})"
        ),
        "complaint_types": COMPLAINT_TYPES,
        "fields": FIELDS,
        "rows_downloaded": before,
        "rows_after_dedup": downloaded_unique,
        "rows_saved": len(df),
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"\nDownloaded {before} rows, {before - downloaded_unique} duplicates removed.")
    print(f"Saved {len(df)} balanced rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
