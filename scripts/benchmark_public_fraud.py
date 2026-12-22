"""Evaluate a real transaction review queue from OpenML's ULB/Worldline benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET = "https://www.openml.org/search?type=data&id=1597"
PARQUET = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
FEATURES = [f"V{i}" for i in range(1, 29)]
REVIEW_RATES = (.05, .1, .25, .5, 1, 2)


def run(path: Path):
    columns = ", ".join(f'"{name}"::DOUBLE AS "{name}"' for name in ("Time", *FEATURES, "Amount", "Class"))
    with duckdb.connect() as conn:
        conn.execute(f"CREATE TEMP TABLE source AS SELECT {columns} FROM read_parquet(?)", [str(path)])
        source_rows, source_fraud = conn.execute('SELECT count(*), sum("Class")::INT FROM source').fetchone()
        ordered = conn.execute('SELECT DISTINCT * FROM source ORDER BY "Time"').fetchnumpy()
        # Identical predictors at the same timestamp must agree on the source label.
        inputs = ", ".join(f'"{name}"' for name in ("Time", *FEATURES, "Amount"))
        conflicting = conn.execute(f"""
            SELECT count(*) FROM (
                SELECT {inputs} FROM source GROUP BY ALL HAVING count(DISTINCT "Class") > 1
            )
        """).fetchone()[0]
    if (source_rows, source_fraud) != (284807, 492):
        raise ValueError("Expected OpenML 1597 version 1 with 284,807 transactions and 492 positive rows")
    if conflicting:
        raise ValueError(f"Conflicting source labels: {conflicting}")
    times = ordered["Time"]
    amounts = ordered["Amount"]
    outcome = ordered["Class"].astype(np.int8)
    x = np.column_stack([*(ordered[name] for name in FEATURES), np.log1p(amounts)])
    if not np.isfinite(x).all() or not np.isfinite(times).all() or np.any(amounts < 0):
        raise ValueError("Unexpected missing or invalid predictors")
    if not set(np.unique(outcome)) <= {0, 1}:
        raise ValueError("Expected binary outcomes")

    # Whole timestamps go to one partition. Elapsed seconds are excluded as a feature.
    first = times[int(.6 * len(times))]
    second = times[int(.8 * len(times))]
    masks = {
        "train": times < first,
        "validation": (times >= first) & (times < second),
        "test": times >= second,
    }
    result = {
        "dataset": DATASET, "parquet": PARQUET, "sourceRows": source_rows,
        "sourceFraud": source_fraud, "duplicateRows": source_rows - len(times),
        "labelConflicts": conflicting, "rows": len(times), "fraudRows": int(outcome.sum()),
        "splits": {}, "evaluation": {},
    }
    for name, mask in masks.items():
        result["splits"][name] = {
            "rows": int(mask.sum()), "frauds": int(outcome[mask].sum()),
            "firstSecond": int(times[mask].min()), "lastSecond": int(times[mask].max()),
        }
    with path.open("rb") as file:
        result["sha256"] = hashlib.file_digest(file, "sha256").hexdigest()

    groups = np.floor_divide(times.astype(int), 3 * 3600)
    result["timeline"] = [
        [int(group * 3), int(np.count_nonzero(groups == group)), int(outcome[groups == group].sum())]
        for group in np.unique(groups)
    ]

    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "gradient": HistGradientBoostingClassifier(
            max_iter=120, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=35,
            early_stopping=False, random_state=42, l2_regularization=2.0,
        ),
    }
    train = masks["train"]
    validation = masks["validation"]
    test = masks["test"]
    for name, model in models.items():
        model.fit(x[train], outcome[train])
        validation_scores = model.predict_proba(x[validation])[:, 1]
        holdout_scores = model.predict_proba(x[test])[:, 1]
        actual = outcome[test] == 1
        ordered_scores = np.sort(validation_scores)[::-1]
        cases = []
        for percent in REVIEW_RATES:
            target = max(1, round(len(validation_scores) * percent / 100))
            threshold = ordered_scores[target - 1]
            alerted = holdout_scores >= threshold
            true_alerts = int(np.count_nonzero(alerted & actual))
            cases.append({
                "validationRate": percent,
                "validationReviews": int(np.count_nonzero(validation_scores >= threshold)),
                "reviews": int(alerted.sum()), "trueAlerts": true_alerts,
                "falseAlerts": int(alerted.sum()) - true_alerts, "missed": int(actual.sum()) - true_alerts,
            })
        result["evaluation"][name] = {
            "averagePrecision": float(average_precision_score(actual, holdout_scores)),
            "cases": cases,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/review/evidence.json"))
    args = parser.parse_args()
    report = run(args.parquet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"splits": report["splits"], "evaluation": report["evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
