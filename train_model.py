"""Train and compare two regression models for 311 request closure time.

Target: closure_days = (closed_date - created_date) in days.
Inputs (known after the request is logged and assigned to an agency):
    complaint_type, agency, request_month, request_weekday  (+ borough, tested)

Steps
-----
1. Load data/nyc_311_sample.csv and clean it (documented rules).
2. Chronological split by created_date: 70% train / 15% validation / 15% test.
   All requests from the same day stay in the same split.
3. Choose settings (feature set, raw vs log target) on the VALIDATION set only.
4. Refit the chosen setup on train+validation and score the TEST set once.
5. Save the model pipeline and a JSON file with the measured results.

Run:  python train_model.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path("data/nyc_311_sample.csv")
MODEL_PATH = Path("models/closure_time_model.joblib")
RESULTS_PATH = Path("models/results.json")

CATEGORICAL = ["complaint_type", "agency"]
NUMERIC = ["request_month", "request_weekday"]
FEATURE_SETS = {
    "base": CATEGORICAL + NUMERIC,
    "base+borough": CATEGORICAL + ["borough"] + NUMERIC,
}
TARGET = "closure_days"


# ----------------------------------------------------------------------------
# Data loading and cleaning
# ----------------------------------------------------------------------------
def load_and_clean(path=DATA):
    df = pd.read_csv(path, parse_dates=["created_date", "closed_date"])
    log = {"rows_loaded": len(df)}

    df = df.drop_duplicates(subset="unique_key")
    log["after_dedup"] = len(df)

    df[TARGET] = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 86400.0

    # Invalid: closure recorded before creation.
    log["negative_durations_removed"] = int((df[TARGET] < 0).sum())
    df = df[df[TARGET] >= 0]

    # Borough "Unspecified" -> keep the row, mark as UNKNOWN.
    df["borough"] = df["borough"].replace("Unspecified", "UNKNOWN").fillna("UNKNOWN")

    # Features known at intake time (derived from created_date only).
    df["request_month"] = df["created_date"].dt.month
    df["request_weekday"] = df["created_date"].dt.day_of_week  # 0 = Monday
    df["created_day"] = df["created_date"].dt.normalize()

    # Long cases are KEPT (no cap). The log target below reduces their effect.
    log["rows_used"] = len(df)
    return df.sort_values("created_date").reset_index(drop=True), log


def chronological_split(df, train_frac=0.70, val_frac=0.15):
    """Split by calendar day so one day never appears in two splits."""
    days = np.sort(df["created_day"].unique())
    n = len(days)
    train_end = days[int(n * train_frac) - 1]
    val_end = days[int(n * (train_frac + val_frac)) - 1]
    train = df[df["created_day"] <= train_end]
    val = df[(df["created_day"] > train_end) & (df["created_day"] <= val_end)]
    test = df[df["created_day"] > val_end]
    return train, val, test


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_model(kind, features, log_target):
    cats = [c for c in features if c not in NUMERIC]
    nums = [c for c in features if c in NUMERIC]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
            ("num", "passthrough", nums),
        ]
    )
    if kind == "linear":
        reg = LinearRegression()
    else:
        reg = RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
        )
    pipe = Pipeline([("prep", pre), ("model", reg)])
    if log_target:
        # Train on log(1 + days); predictions are converted back to days.
        return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def predict_days(model, X):
    """Predictions in days, never negative (same rule used in the app)."""
    return np.clip(model.predict(X), 0, None)


def scores(y_true, y_pred):
    err = y_pred - y_true
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mean_signed_error": round(float(err.mean()), 2),
        "median_abs_error": round(float(np.median(np.abs(err))), 2),
    }


def main():
    df, clean_log = load_and_clean()
    train, val, test = chronological_split(df)
    print("Cleaning:", clean_log)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:10s} {len(part):5d} rows  "
              f"{part['created_date'].min():%Y-%m-%d} -> {part['created_date'].max():%Y-%m-%d}")

    # --- No-ML reference: training-set median ---------------------------------
    median_days = float(train[TARGET].median())
    val_rows = [{"model": "Median baseline (no ML)", "features": "-", "target": "-",
                 **scores(val[TARGET].values, np.full(len(val), median_days))}]

    # --- Model selection on validation only ---------------------------------
    for kind in ["linear", "forest"]:
        for fs_name, feats in FEATURE_SETS.items():
            for log_target in [False, True]:
                m = make_model(kind, feats, log_target)
                m.fit(train[feats], train[TARGET])
                s = scores(val[TARGET].values, predict_days(m, val[feats]))
                val_rows.append({"model": kind, "features": fs_name,
                                 "target": "log" if log_target else "raw", **s})

    val_table = pd.DataFrame(val_rows)
    print("\nVALIDATION results (used to choose settings):")
    print(val_table.to_string(index=False))

    # Best setting per model type by validation MAE.
    chosen = {}
    for kind in ["linear", "forest"]:
        best = val_table[val_table["model"] == kind].sort_values("MAE").iloc[0]
        chosen[kind] = {"features": best["features"], "log_target": best["target"] == "log"}
    print("\nChosen settings:", chosen)

    # --- Final test: refit on train+validation, score test ONCE ---------------
    trainval = pd.concat([train, val])
    median_tv = float(trainval[TARGET].median())
    test_rows = [{"model": "Median baseline (no ML)",
                  **scores(test[TARGET].values, np.full(len(test), median_tv))}]
    fitted, test_preds = {}, {}
    for kind, cfg in chosen.items():
        feats = FEATURE_SETS[cfg["features"]]
        m = make_model(kind, feats, cfg["log_target"])
        m.fit(trainval[feats], trainval[TARGET])
        pred = predict_days(m, test[feats])
        fitted[kind], test_preds[kind] = m, pred
        label = "Linear Regression" if kind == "linear" else "Random Forest"
        test_rows.append({"model": label, **scores(test[TARGET].values, pred)})

    test_table = pd.DataFrame(test_rows)
    print("\nTEST results (held-out, scored once):")
    print(test_table.to_string(index=False))

    # Pick the final model by VALIDATION MAE (not by test score).
    best_kind = min(chosen, key=lambda k: val_table[
        (val_table["model"] == k)
        & (val_table["features"] == chosen[k]["features"])
        & (val_table["target"] == ("log" if chosen[k]["log_target"] else "raw"))
    ]["MAE"].iloc[0])
    final_feats = FEATURE_SETS[chosen[best_kind]["features"]]
    print(f"\nSelected model (lowest validation MAE): {best_kind}")

    # --- Fairness: error by borough on the test set ---------------------------
    t = test.copy()
    t["pred"] = test_preds[best_kind]
    t["abs_err"] = (t["pred"] - t[TARGET]).abs()
    t["signed_err"] = t["pred"] - t[TARGET]
    by_borough = (
        t.groupby("borough")
        .agg(count=(TARGET, "size"), MAE=("abs_err", "mean"),
             median_abs_error=("abs_err", "median"),
             mean_signed_error=("signed_err", "mean"),
             median_actual_days=(TARGET, "median"))
        .round(2).reset_index()
    )
    print("\nTEST error by borough (selected model):")
    print(by_borough.to_string(index=False))

    # --- Save -----------------------------------------------------------------
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Average of each encoded input column on the training data. The app uses it
    # to explain a linear prediction relative to an "average" past request.
    final_pipe = fitted[best_kind].regressor_
    encoded = final_pipe.named_steps["prep"].transform(trainval[final_feats])
    encoded = encoded.toarray() if hasattr(encoded, "toarray") else encoded
    encoded_means = encoded.mean(axis=0).tolist()
    type_to_agency = (df.groupby("complaint_type")["agency"]
                      .agg(lambda s: s.mode().iloc[0]).to_dict())
    joblib.dump(
        {
            "model": fitted[best_kind],
            "model_name": "Random Forest" if best_kind == "forest" else "Linear Regression",
            "features": final_feats,
            "encoded_means": encoded_means,
            "type_to_agency": type_to_agency,
            "train_median_by_type": trainval.groupby("complaint_type")[TARGET].median().round(1).to_dict(),
            "train_range_by_type": {
                k: [round(float(g.quantile(0.25)), 1), round(float(g.quantile(0.75)), 1)]
                for k, g in trainval.groupby("complaint_type")[TARGET]
            },
            "test_mae": float(test_table.loc[test_table["model"].str.startswith(
                "Random" if best_kind == "forest" else "Linear"), "MAE"].iloc[0]),
        },
        MODEL_PATH,
    )
    results = {
        "cleaning": clean_log,
        "split": {n: {"rows": len(p),
                      "from": f"{p['created_date'].min():%Y-%m-%d}",
                      "to": f"{p['created_date'].max():%Y-%m-%d}"}
                  for n, p in [("train", train), ("validation", val), ("test", test)]},
        "validation": val_table.to_dict(orient="records"),
        "chosen_settings": chosen,
        "test": test_table.to_dict(orient="records"),
        "selected_model": best_kind,
        "fairness_by_borough_test": by_borough.to_dict(orient="records"),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved model to {MODEL_PATH} and results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
