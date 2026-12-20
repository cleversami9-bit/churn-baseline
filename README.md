# churn-baseline

A telco-style churn classifier you can run in seconds: a scikit-learn pipeline
(one-hot for categories, scaling for numbers, logistic regression), stratified
cross-validation, a held-out test set, and a CLI to score a customer CSV.

The interesting part is not the model, it is that the data is generated from a
formula I wrote down, so the project can show a model recovering a known
signal instead of asking you to trust a mystery number.

## Run it

```bash
git clone https://github.com/cleversami9-bit/churn-baseline
cd churn-baseline
pip install -r requirements.txt

python -m churn train                    # 4000 rows, 5 folds, writes models/ + reports/
python -m churn predict --input data/customers_sample.csv --out /tmp/scored.csv
```

`data/customers_sample.csv` is 200 rows produced by the same generator, committed
so `predict` has something to score without training first.

## Results from an actual run

`python -m churn train` with 4000 rows, seed 42, 5 stratified folds:

| Model | ROC AUC (5-fold mean ± std) |
| --- | --- |
| logistic regression | **0.809 ± 0.011** |
| random forest (200 trees) | 0.790 ± 0.009 |

Held-out 20% (800 rows), logistic regression at a 0.5 threshold:

| ROC AUC | accuracy | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| 0.809 | 0.818 | 0.625 | 0.274 | 0.381 |

Recall is low on purpose of nothing: churn is ~20% of rows, so a 0.5 cut-off
catches the obvious cases and misses the rest. For a retention campaign you
would lower the threshold (or report PR-AUC), and the report file keeps the
confusion matrix so that choice is visible. The linear model beating the forest
is expected here: the generator is additive and linear in its logit, which is
exactly what logistic regression assumes.

## What is real, what is not

- The code runs end to end: generator, pipeline, cross-validation, held-out
  evaluation, model persistence with joblib, and CSV scoring. The numbers above
  came from running `python -m churn train` on this machine, not from a paper.
- **The dataset is synthetic.** `churn/data.py` documents the generating logit:
  late payments, support calls, tenure, price, contract type, autopay and plan
  drive churn, then the label is drawn from that probability. So 0.81 AUC says
  "the pipeline recovers a known signal", not "this model will score 0.81 on
  real customers". There is no real customer data in this repo and no claim
  about one.
- There is no hyper-parameter search, no feature engineering, no calibration
  step, and no serving layer beyond the CLI. Those are the obvious next steps,
  not things this repo pretends to have done.

## Layout

```
churn/data.py      synthetic generator + documented churn probability
churn/model.py     preprocessing, two models, metrics
churn/train.py     cross-validation, holdout, save model + JSON report
churn/predict.py   score a CSV, add churn_probability and churn_prediction
tests/             12 tests
```

## Tests

```bash
python -m pytest -q     # 12 tests
```

They check the generator is deterministic and balanced, that the target is not
leaking into the features, that the documented signal appears in the data, that
the pipeline predicts valid probabilities, that cross-validation beats chance,
that `score()` handles a perfect prediction, and that both CLI commands work
end to end.

CI runs the tests and a short training run on Python 3.10 and 3.12.

## License

MIT.
