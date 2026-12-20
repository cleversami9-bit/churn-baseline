# Model card — Telco churn

## What this model is

A logistic regression that estimates the probability a telecom customer
churns. Input: 12 features from the IBM Telco Customer Churn
dataset (tenure, monthly and total charges, contract type, internet service,
payment method, support and security add-ons, paperless billing, partner,
dependents, senior citizen). Output: one probability.

## Data

- Source: IBM Telco Customer Churn public sample, 7043 rows,
  downloaded by `fetch_data.py` (sha256 16320c9c1ec72448…).
- Base rate: 26.5% of customers churned.
- Split: 80% train / 20% test,
  stratified on the label, seed 42.
- `TotalCharges` arrives as text with 11 blanks (zero-tenure customers); those are
  filled with 0.0. No other cleaning, no row dropped.

## Measured performance

5-fold stratified cross-validation on the training split:

| ROC AUC | PR AUC |
| --- | --- |
| 0.844 ± 0.012 | 0.653 |

Held-out test split (1409 rows) at the tuned threshold
0.36:

| ROC AUC | PR AUC | Brier | accuracy | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.840 | 0.634 | 0.139 | 0.768 | 0.549 | 0.709 | 0.618 |

## Intended use and limits

- Intended for ranking customers by churn risk so a retention team can look at
  the top of the list first. Not for denying service, pricing individuals, or
  any automated decision about a person.
- Trained on one telecom's sample from one period. It will not transfer to
  another market without re-fitting, and the 7,043 rows are far too few to
  claim generalisation.
- Known bias: the dataset is a single company's customers; the "senior citizen"
  flag and payment method carry real-world correlation with protected
  characteristics. Treat any per-group deployment with care and measure it
  first.
- No drift monitoring, no fairness audit, no probability recalibration beyond
  the Brier score reported above.
