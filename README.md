# churn-baseline

An end-to-end churn prediction service on a **real public dataset**: download,
clean, cross-validate, tune the decision threshold, export the model to a
browser, serve it with FastAPI, and run it in Docker.

- **Data:** IBM Telco Customer Churn, 7,043 customers, 26.5% churn rate,
  downloaded by `fetch_data.py` from IBM's public sample repository.
- **Model:** logistic regression on scaled numerics + one-hot categoricals.
  A gradient-boosted tree is cross-validated alongside it for comparison.
- **Live demo:** https://cleversami9-bit.github.io/churn-baseline/ — scores a
  customer in your browser from the exported coefficients, no server involved.
- **API:** `POST /predict` with a JSON customer, documented below.
- **Docker:** `docker build -t churn . && docker run -p 8000:8000 churn`

## Results (reproduce with one command)

```bash
python fetch_data.py          # 970 KB CSV from the IBM sample repo
python -m churn train         # 5-fold CV, holdout, model card, browser export
```

5-fold stratified cross-validation on the training split (80%):

| Model | ROC AUC | PR AUC |
| --- | --- | --- |
| logistic regression | **0.844 ± 0.012** | 0.653 |
| gradient boosting | 0.846 ± 0.014 | 0.660 |

Held-out test split (1,409 rows) at threshold **0.36**, chosen on out-of-fold
training predictions only:

| ROC AUC | PR AUC | Brier | accuracy | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.840 | 0.634 | 0.139 | 0.768 | 0.549 | 0.709 | 0.618 |

Threshold sweep on the held-out rows, so the precision/recall trade-off is
visible instead of hidden behind one number:

| threshold | precision | recall | F1 | share of customers flagged |
| --- | --- | --- | --- | --- |
| 0.20 | 0.472 | 0.861 | 0.610 | 48.4% |
| 0.30 | 0.522 | 0.770 | 0.622 | 39.2% |
| 0.40 | 0.565 | 0.663 | 0.610 | 31.2% |
| 0.50 | 0.652 | 0.545 | 0.594 | 22.2% |
| 0.60 | 0.714 | 0.380 | 0.496 | 14.1% |

Reading: PR AUC 0.63 against a 26.5% base rate is the honest summary of this
model — decent, not magic. The tree adds nothing here (0.846 vs 0.844 is inside
one standard deviation), so the simpler model ships.

## Protocol (what makes the numbers mean something)

- 80/20 stratified split, seed 42; the test split is touched once, at the end.
- Cross-validation runs on the training split only.
- The threshold comes from out-of-fold predictions on the training split, never
  from the test split.
- `TotalCharges` is text in the raw file with 11 blanks (zero-tenure customers);
  they are filled with 0.0 and nothing else is dropped or imputed.
- One CSV, one script, no manual edits. `fetch_data.py` prints the sha256 of the
  file it downloaded, and the model card records it.

## Run the service

```bash
pip install -r requirements.txt
uvicorn app:app --reload

curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "tenure": 1, "MonthlyCharges": 95.0, "TotalCharges": 95.0,
  "Contract": "Month-to-month", "InternetService": "Fiber optic",
  "PaymentMethod": "Electronic check", "OnlineSecurity": "No",
  "TechSupport": "No", "PaperlessBilling": "Yes", "Partner": "No",
  "Dependents": "No", "SeniorCitizen": 1 }'
# {"churn_probability":0.83..,"threshold":0.36,"flagged":true}
```

Batch scoring:

```bash
python -m churn predict --out /tmp/scored.csv --top 10
```

## The browser demo

`docs/index.html` is a static page (GitHub Pages) that loads `docs/model.json`
— the fitted logistic pipeline flattened to an intercept plus one coefficient
per feature value — and computes the probability in JavaScript. `python -m churn
train` writes that file, so retraining updates the demo. A test
(`test_export_matches_the_pipeline`) checks the exported arithmetic reproduces
the sklearn pipeline to 1e-9, so the demo is not a mock.

## What is real, what is not

- The dataset is the real public IBM Telco sample; every number above comes from
  running `python -m churn train` on it, and CI re-runs the training.
- The model, the API, the Dockerfile and the browser demo all run. Nothing is
  mocked and no metric is invented.
- **Not** production-ready: no drift monitoring, no fairness audit, no
  recalibration beyond the reported Brier score, no retraining schedule. The
  dataset is one company's customers from one period, so the numbers do not
  transfer to another market. `MODEL_CARD.md` says this in full.
- The demo is a front end only; it stores nothing.

## Layout

```
fetch_data.py       download the public CSV (+ sha256)
churn/data.py       cleaning, feature lists, summary
churn/model.py      pipeline, metrics, threshold sweep, browser export
churn/train.py      CV, threshold choice, holdout, model card, export
churn/predict.py    batch scoring CLI
app.py              FastAPI /predict and /health
docs/               static demo page + exported model
tests/              13 tests
```

## Tests

```bash
python -m pytest -q     # 13 tests
```

Covering the loader (row count, churn rate, the 11 blank `TotalCharges`), the
target mapping, the pipeline, metrics and sweep, the export/pipeline
equivalence, the API (valid and invalid payloads), and both CLI commands.

## License

MIT (code). The dataset belongs to IBM's public sample repository.
