from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RANDOM_SEED = 42
REVIEW_RATE = 0.05


def review_metrics(y_true: np.ndarray, review: np.ndarray) -> dict[str, float | int]:
    bad_total = int((y_true == 1).sum())
    bad_caught = int((review & (y_true == 1)).sum())
    good_dragged = int((review & (y_true == 0)).sum())
    review_count = int(review.sum())
    return {
        "review_count": review_count,
        "review_rate": float(review_count / len(y_true)),
        "bad_caught": bad_caught,
        "bad_total": bad_total,
        "recall": float(bad_caught / bad_total),
        "precision": float(precision_score(y_true, review, zero_division=0)),
        "good_dragged": good_dragged,
    }


def parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, dayfirst=True, format="mixed", errors="raise")


def application_features(merchant: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=merchant.index)
    reg = parse_date(merchant["Merchant_Registration_Date"])
    out["age"] = merchant["Age"].astype(float)
    out["gender"] = merchant["Gender"].astype("string")
    out["reg_year"] = reg.dt.year.astype(float)
    out["reg_month"] = reg.dt.month.astype(float)
    out["reg_day"] = reg.dt.day.astype(float)
    out["reg_hour"] = reg.dt.hour.astype(float)
    out["ip_first_octet"] = merchant["IP_Address"].str.split(".", n=1).str[0].astype("string")
    return out


def behavior_features(merchant: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    out = application_features(merchant)
    order = orders.copy()
    order_date = parse_date(order["Date_of_Order"])
    order["order_month"] = order_date.dt.month
    order["order_day"] = order_date.dt.day
    order["order_hour"] = order_date.dt.hour
    order["order_value"] = order["Order_Value_USD"].astype(float)
    order["order_source"] = order["Order_Source"].astype("string")
    order["payment_method"] = order["Order_Payment_Method"].astype("string")
    order["customer_id"] = order["Customer_ID"].astype("string")
    order["order_id"] = order["Order_ID"].astype("string")
    order = order[
        [
            "Merchant_ID",
            "order_value",
            "order_source",
            "payment_method",
            "order_month",
            "order_day",
            "order_hour",
            "customer_id",
            "order_id",
        ]
    ]
    order = order.set_index("Merchant_ID")
    order = order.reindex(merchant["Merchant_ID"]).reset_index(drop=True)
    out["order_value"] = order["order_value"].to_numpy()
    out["order_source"] = order["order_source"].to_numpy()
    out["payment_method"] = order["payment_method"].to_numpy()
    out["order_month"] = order["order_month"].to_numpy()
    out["order_day"] = order["order_day"].to_numpy()
    out["order_hour"] = order["order_hour"].to_numpy()
    return out


def make_model(numeric: list[str], categorical: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline(
        [
            ("prep", prep),
            (
                "logit",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def top_review(scores: np.ndarray, n: int) -> np.ndarray:
    review = np.zeros(len(scores), dtype=bool)
    review[np.argsort(-scores, kind="stable")[:n]] = True
    return review


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    merchant = pd.read_csv(DATA / "train_merchant.csv")
    orders = pd.read_csv(DATA / "train_order.csv")
    labels = pd.read_csv(DATA / "train_label.csv")
    if not merchant["Merchant_ID"].is_unique or not labels["Merchant_ID"].is_unique:
        raise ValueError("Merchant_ID must be unique in merchant and label tables")
    if not orders["Merchant_ID"].is_unique:
        raise ValueError("This script expects one order row per merchant")

    merged = merchant.merge(labels, on="Merchant_ID", validate="one_to_one")
    y = merged["Fraudster"].astype(int)
    fraud = merged[merged["Fraudster"] == 1]
    good = merged[merged["Fraudster"] == 0].sample(n=len(fraud), random_state=RANDOM_SEED)
    pd.concat([fraud, good], axis=0).sample(frac=1, random_state=RANDOM_SEED).to_csv(
        DATA / "sample_data.csv", index=False
    )
    X_app = application_features(merged)
    X_behavior = behavior_features(merged, orders)
    X_app_train, X_app_test, y_train, y_test = train_test_split(
        X_app, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )
    # Use the same train/test indices for both models.
    indices = np.arange(len(X_behavior))
    _, test_indices = train_test_split(
        indices,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    X_beh_test = X_behavior.iloc[test_indices]
    X_beh_train = X_behavior.iloc[np.setdiff1d(indices, test_indices)]

    app_numeric = ["age", "reg_year", "reg_month", "reg_day", "reg_hour"]
    app_categorical = ["gender", "ip_first_octet"]
    app_model = make_model(app_numeric, app_categorical)
    app_model.fit(X_app_train, y_train)
    app_scores = app_model.predict_proba(X_app_test)[:, 1]

    beh_numeric = app_numeric + [
        "order_value",
        "order_month",
        "order_day",
        "order_hour",
    ]
    beh_categorical = app_categorical + ["order_source", "payment_method"]
    beh_model = make_model(beh_numeric, beh_categorical)
    beh_model.fit(X_beh_train, y_train)
    beh_scores = beh_model.predict_proba(X_beh_test)[:, 1]

    y_test_array = y_test.to_numpy()
    review_n = int(round(REVIEW_RATE * len(y_test_array)))
    app_review = top_review(app_scores, review_n)
    beh_review = top_review(beh_scores, review_n)
    app_metrics = review_metrics(y_test_array, app_review)
    beh_metrics = review_metrics(y_test_array, beh_review)
    app_metrics.update(
        {
            "roc_auc": float(roc_auc_score(y_test_array, app_scores)),
            "pr_auc": float(average_precision_score(y_test_array, app_scores)),
            "score_threshold": float(np.min(app_scores[app_review])),
        }
    )
    beh_metrics.update(
        {
            "roc_auc": float(roc_auc_score(y_test_array, beh_scores)),
            "pr_auc": float(average_precision_score(y_test_array, beh_scores)),
            "score_threshold": float(np.min(beh_scores[beh_review])),
        }
    )

    age_cutoff = float(np.quantile(X_app_train["age"], 0.05))
    age_rule = (X_app_test["age"].to_numpy() < age_cutoff)
    rule_metrics = review_metrics(y_test_array, age_rule)
    rule_metrics["age_cutoff"] = age_cutoff

    profile = {
        "rows": int(len(merged)),
        "bad_count": int((y == 1).sum()),
        "good_count": int((y == 0).sum()),
        "bad_rate": float(y.mean()),
        "missing_cells": int(merged.isna().sum().sum()),
        "duplicate_rows": int(merged.duplicated().sum()),
        "order_rows": int(len(orders)),
        "order_merchant_unique": int(orders["Merchant_ID"].nunique()),
        "registration_date_min": str(parse_date(merchant["Merchant_Registration_Date"]).min()),
        "registration_date_max": str(parse_date(merchant["Merchant_Registration_Date"]).max()),
    }
    metrics = {
        "application_time_model": app_metrics,
        "behavior_model_with_order_leakage": beh_metrics,
        "age_rule": rule_metrics,
        "test_rows": int(len(y_test_array)),
        "test_bad": int((y_test_array == 1).sum()),
        "test_good": int((y_test_array == 0).sum()),
        "random_seed": RANDOM_SEED,
        "review_rate_target": REVIEW_RATE,
    }
    (RESULTS / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    test_output = X_app_test.copy()
    test_output["true_fraudster"] = y_test_array
    test_output["application_score"] = app_scores
    test_output["application_review"] = app_review.astype(int)
    test_output["behavior_score"] = beh_scores
    test_output["behavior_review"] = beh_review.astype(int)
    test_output["age_rule"] = age_rule.astype(int)
    test_output.to_csv(RESULTS / "test_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
