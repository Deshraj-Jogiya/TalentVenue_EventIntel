# Findings

Measured results from this repository. Each number below comes from re-running the repository's own code on the staged data it
ships (`data/staged/*.parquet`), offline.

## How well does the model predict contract cancellations, and where does it fall short?

**How it was tested:** `python -m app.ml.train_risk_model` engineers features from the staged contract tables, splits them 80/20
(stratified, `random_state=42`) and trains a Random Forest (100 trees, depth 12). Of the 2,000 held-out contracts, 352 were
cancelled.

| Measure | Value |
|---|---|
| Accuracy | 86.20% |
| ROC-AUC | 0.8707 |
| Cancellation precision | 0.65 |
| Cancellation recall | 0.48 |
| Completed-contract precision / recall | 0.89 / 0.94 |

**What it shows:** the model ranks risk well (ROC-AUC 0.8707), but at the default threshold it finds about half of the cancellations
(recall 0.48). Accuracy alone overstates it, because most contracts complete.

**Decision:** the model runs as a Snowflake Python UDF (`app/ml/deploy_udf.py`) so scores are computed in SQL, and a TypeScript CLI
(zod, Node's test runner) validates the feature-mappings file before the dashboard uses it (`tools/validate-feature-mappings/`).

**Skills shown:** scikit-learn (RandomForestClassifier, stratified split, ROC-AUC, classification report), pandas on Parquet,
Snowflake Python UDF, TypeScript with zod, pytest.

**Source:** `app/ml/train_risk_model.py` (printed metrics and classification report, re-run on the committed staged Parquet files),
`data/models/feature_mappings.json`, `tests/test_ml.py`.

## Which contracts cancel most often?

**How it was tested:** `python -m app.ml.cancellation_profile` reads all 10,000 staged contracts and groups them by how far ahead
of the event they were booked, then by contract size (gross amount in fifths). Negative lead times (data-entry errors) count as 0,
the same rule the model uses.

| Booked ahead | Contracts | Cancellation rate |
|---|---|---|
| 30 days or less | 7,894 | 19.56% |
| 31-90 days | 1,732 | 9.53% |
| 91-180 days | 288 | 12.50% |
| Over 180 days | 86 | 15.12% |

**What it shows:** contracts booked 30 days or less before the event cancel at 19.56%, about twice the 9.53% of those booked 31-90
days ahead, and they are 78.94% of all contracts. By size, the largest fifth of contracts cancels at 23.79% against 14.21% to
17.40% for the other four fifths (`exports/cancellation_by_gross.csv`).

**Decision:** lead time and gross stay in the model, and a short-notice, high-gross booking is the case to confirm with the
presenter first. The rates are descriptive (they do not control for event type or presenter), so they point where to look, not
why a contract cancels.

**Source:** `exports/cancellation_by_lead_time.csv` and `exports/cancellation_by_gross.csv` (written by
`app/ml/cancellation_profile.py`), `tests/test_cancellation_profile.py`.
