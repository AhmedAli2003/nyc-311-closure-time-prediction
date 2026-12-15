# AI-Based Public Service Request Completion Time Prediction

Individual course project by **Ahmed Iyad Abu Ali** (ID 120220776) for **BAIE 5230 — Artificial Intelligence for Government Operations** (First Semester 2026/2027).

A small prototype that estimates **how many days a new NYC 311 service request will take until its closure is recorded**.
A city customer-service employee enters a request, sees the estimate and an explanation, then **accepts or adjusts** it.
The estimate is advisory only: it is not a promised deadline, and it does not close, prioritise or deny any request.

> "Completion time" in the title means the **recorded closure time** in the 311 system
> (`closed_date − created_date`). A recorded closure does not always mean physical work was finished.

## Data

- **Source:** City of New York, *311 Service Requests from 2020 to Present*, NYC Open Data, dataset `erm2-nwe9`
  — https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9
- **Terms of use:** https://data.cityofnewyork.us/stories/s/Terms-of-Use/k9k7-3cje
- **Sample:** requests **created in 2024** and already closed, for **12 request types** handled by 6 agencies
  (DOT, DEP, DOHMH, DSNY, DPR, HPD). A ~1% systematic sample (`unique_key` ending in `37`), then at most
  40 rows per type per month (fixed seed). **4,624 rows** saved in `data/nyc_311_sample.csv`.
- Exact filters and the retrieval date are in `data/sample_provenance.json`.
- **Privacy:** only 7 columns are downloaded. No addresses, ZIP codes, coordinates, free text or resolution descriptions.

## Project files

| File | Purpose |
|---|---|
| `download_data.py` | Downloads the bounded sample from the official API and saves the CSV |
| `train_model.py` | Cleans data, chronological split, trains/compares 2 models, saves the model and results |
| `app.py` | Streamlit app: input → estimate → explanation → accept / adjust |
| `notebooks/analysis.ipynb` | Data dictionary, 6 quality checks, EDA, models, error analysis, fairness, explanation |
| `data/nyc_311_sample.csv` | Sanitised sample used for everything (works offline) |
| `models/closure_time_model.joblib` | Saved pipeline used by the app |
| `models/results.json` | All measured validation/test/fairness numbers |
| `project_docs/` | Course context, requirements and project plan |

## How to run

Requires Python 3.10–3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python download_data.py      # optional: re-download the sample (the CSV is already included)
python train_model.py        # train, evaluate, save the model
streamlit run app.py         # open http://localhost:8501
jupyter notebook notebooks/analysis.ipynb
```

## Method (short)

- **Target:** `closure_days = (closed_date − created_date)` in days. Rows with negative durations (10) are removed; long cases are kept.
- **Inputs (known after intake and agency assignment):** request type, agency, month received, weekday received.
  Borough was tested as an input but did not improve validation error, so it is used **only for the fairness check**.
- **Split:** chronological by creation date — train (Jan 1 – Sep 12), validation (Sep 13 – Nov 6), test (Nov 7 – Dec 31 2024).
- **Models:** `LinearRegression` and `RandomForestRegressor`, both with one-hot encoding in a scikit-learn pipeline and trained on `log(1 + days)` (chosen on validation).

## Measured results (test set, 685 requests, scored once)

| Model | MAE (days) | RMSE (days) | Mean signed error | Median abs. error |
|---|---:|---:|---:|---:|
| Median baseline (no ML) | 8.08 | 28.61 | −7.33 | 1.20 |
| **Linear Regression** (selected) | **7.39** | 26.98 | −5.38 | 1.09 |
| Random Forest | 7.53 | 27.20 | −5.48 | 1.17 |

- The two models are close; Linear Regression had the lower **validation** MAE and is easier to explain, so the app uses it.
- Both models are only slightly better than the median baseline. Typical errors are about 1 day, but a few requests stay open for
  months and the model **under-estimates** them (negative signed error).
- **Fairness (test, by borough):** median absolute error is similar (0.8–1.2 days), but mean error is higher in Manhattan (13.1) and
  the Bronx (10.9) than in Queens (3.8), driven by a few very long cases. See the notebook.

## Limitations

Closure is an administrative record; the sample is closed-only (requests still open are missing); few inputs; one year and 12 request
types; the app is a local demo with no connection to any city system. This is a teaching prototype, not a tool used by NYC.
