# MapleGuard — Banking Transaction Risk Lakehouse

[![Validate MapleGuard](https://github.com/HazimAli07/mapleguard-banking-risk-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/HazimAli07/mapleguard-banking-risk-lakehouse/actions/workflows/ci.yml)
[![Live case study](https://img.shields.io/badge/Live_case_study-Portfolio-1769e0)](https://hazimali07.github.io/mapleguard-banking-risk-lakehouse/)

MapleGuard is a portfolio project by **Hazim Ali** with two transaction-risk studies.

- [Public payment review benchmark](https://hazimali07.github.io/mapleguard-banking-risk-lakehouse/review/) evaluates review thresholds on **284,807 real anonymized European transactions** from the Université Libre de Bruxelles / Worldline public release.
- [Synthetic banking lakehouse](https://hazimali07.github.io/mapleguard-banking-risk-lakehouse/) uses generated Canadian transaction data to exercise the Bronze, Silver and Gold pipeline, analyst review queue and Databricks dashboard.

## Public payment review benchmark

The OpenML snapshot contains **492 source fraud labels**. Removing 1,081 exact duplicate rows leaves 283,726 distinct rows and 473 fraud labels. The final chronological holdout includes 56,746 payments and 74 fraud labels. Training and validation follow earlier elapsed times, with transactions at the same timestamp assigned to the same split. Both models use the anonymized components and log-transformed amount.

| Holdout metric | Gradient boosting | Logistic regression |
| --- | ---: | ---: |
| Average precision | 79.11% | 69.46% |
| Fraud found at the 0.25% validation review target | 60 of 74 | 60 of 74 |
| Actual holdout reviews under that policy | 150 | 140 |
| False alerts under that policy | 90 | 80 |

The same validation review target can yield different holdout workloads. At 0.25%, both models found the same number of fraud labels and logistic regression needed fewer reviews. The browser exposes six validation targets and reports holdout results for each. The source covers two days and omits account identifiers and label-availability times. [Evaluation data](docs/review/evidence.json) · [Source and usage](DATA_NOTICE.md)

To reproduce the benchmark with Python 3.12 or later:

```bash
python -m pip install -r requirements-review.txt
curl --fail --location https://data.openml.org/datasets/0000/1597/dataset_1597.pq -o creditcard.pq
python scripts/benchmark_public_fraud.py creditcard.pq
```

## Synthetic banking lakehouse

![MapleGuard architecture](docs/architecture.svg)

## Tools

Python · PySpark · Databricks · Delta Lake · Spark SQL · scikit-learn · pytest · GitHub Actions

The lakehouse uses generated records. Its outputs demonstrate an analyst review workflow.

![MapleGuard dashboard preview](docs/mapleguard_dashboard_preview.png)

## Validated local run

| Check | Result |
|---|---:|
| Synthetic transactions | 60,000 |
| Monitored value | $7.31M CAD |
| Holdout rows | 18,000 |
| Holdout ROC AUC | 0.798 |
| Holdout recall | 0.542 |
| Holdout precision | 0.053 |
| Holdout false-positive rate | 0.118 |
| Automated tests | 2 passed |

The low precision and elevated false-positive rate are intentionally visible: this is a realistic operational trade-off to investigate, not a metric to hide. These results describe synthetic data only.

## Review workload at the selected threshold

The holdout contained 18,000 synthetic transactions. The selected threshold flagged 2,208 for review. It caught 116 simulated events, produced 2,092 false positives, and missed 98 simulated events.

The 5.3% precision and 54.2% recall apply to this synthetic holdout. The [holdout metrics CSV](data/generated/gold_model_metrics.csv) contains the counts and the threshold used.

## Why this project exists

The project brings data engineering, reporting automation and model evaluation together in one transaction-risk use case. It demonstrates Python and SQL workflows, data-quality controls, dashboard reporting, threshold trade-offs and a documented human-review process. The [requirements matrix](docs/bank_requirements_matrix.md) retains the original dated research context.

## What the project demonstrates

- **Data engineering:** reproducible ingestion, validation, enrichment, and medallion modelling
- **Analytics engineering:** durable Gold KPI tables and documented business definitions
- **Machine learning:** time-aware validation, class-imbalance handling, threshold selection, and holdout metrics
- **Risk operations:** prioritized alerts, transparent reason codes, and human-review workflow
- **Business intelligence:** recruiter-friendly KPIs, trends, segments, and drill-down tables
- **Communication:** explicit assumptions, limitations, data lineage, and decision-oriented documentation

## Lakehouse design

| Layer | Purpose | Main outputs |
|---|---|---|
| Bronze | Preserve synthetic source records | `bronze_transactions` |
| Silver | Validate and enrich behavioural features | `silver_transactions` |
| Gold | Serve decisions, monitoring, and reporting | daily KPIs, segment risk, model metrics, alert queue |

## Dashboard questions

1. How much transaction activity and value did the monitored period contain?
2. Is observed and predicted risk changing over time?
3. Which channels, provinces, and merchant categories concentrate risk?
4. Is the model useful on a time-based holdout set?
5. Which alerts should an analyst review first, and why?

## Repository map

```text
databricks/  Databricks source notebook and dashboard SQL
docs/        Architecture, research evidence, dashboard blueprint, preview
notebooks/   Reader-facing local analysis notebook
scripts/     One-command local build and notebook generator
src/         Deterministic data, model, Gold marts, and visualization code
tests/       Data-contract and model-quality checks
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/run_local.py
pytest -q
```

The build writes generated data and metrics under `data/generated/` and creates a local QA preview at `docs/mapleguard_dashboard_preview.png`.

## Run in Databricks

1. Import `databricks/MapleGuard_Lakehouse.py` as a source notebook.
2. Attach serverless or a cluster and run all cells.
3. The notebook creates the `mapleguard` schema plus Bronze, Silver, and Gold Delta tables.
4. Create a Lakeview dashboard using `databricks/dashboard_queries.sql` and the layout in `docs/dashboard_blueprint.md`.

No secret, external API, paid dataset, or customer data is required.

## Model-governance choices

- The train/validation/test split follows event time to reduce look-ahead leakage.
- The alert threshold is selected on validation data and evaluated once on the holdout period.
- Class weights address the intentionally rare positive class.
- Reason codes explain behavioural conditions; they do not claim causal explanations.
- Precision, recall, F1, ROC AUC, average precision, and false-positive rate are monitored together.

## Limitations

- Synthetic patterns are simpler than real financial behaviour and cannot establish production performance.
- The generated label reflects the assumptions in the simulator.
- No fairness, privacy, security, adversarial, or drift certification is implied.
- A real deployment would require bank-approved controls, representative data, monitoring, and human governance.

## About the author

**Hazim Ali** — data analyst with a mechanical engineering background, completing Sheridan College's Ontario College Graduate Certificate in Artificial Intelligence: Development and Applications (expected April 2027).
