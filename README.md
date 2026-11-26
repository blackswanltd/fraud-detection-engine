# Fraud Detection Engine

AI-assisted educational machine learning portfolio project for transaction risk triage. All 6,000 records are synthetic; no real financial or personal data is used.

## Architecture
Synthetic data generation → stratified 75/25 split → training-only scaling and logistic regression → held-out risk scores → threshold evaluation.

Features: log transaction amount, distance, recent attempts, new device and nighttime indicator. The model estimates a synthetic fraud probability using logistic regression. Scores at or above a threshold are flagged for human review, not automatically declined.

## Run locally (Python 3.10+)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python model.py
python -m unittest -v
```

## Results
With seed 42, 4,500 training records and 1,500 held-out records (52 labeled fraud), ROC-AUC was 0.8536 and average precision was 0.3122. At a demonstration threshold of 0.20, 17 fraud cases were flagged, 35 missed, and 28 legitimate transactions flagged; precision 37.8%, recall 32.7%. Six software tests passed. See results.json and tests.txt. The threshold comparison is illustrative, not a validated business decision rule.

## Limitations
The labels are generated from a known synthetic relationship; these metrics cannot establish performance on real fraud. No temporal validation, external validation, fairness audit, probability calibration or production monitoring was performed. A separate validation set and actual investigation costs would be needed to select a threshold before final testing. Personal execution and independent modifications remain to be completed by the portfolio owner.

## Files
- model.py: generation, training and evaluation
- test_model.py: automated tests
- transactions.csv: synthetic dataset
- results.json: held-out metrics
- tests.txt: test execution evidence
- requirements.txt: dependencies
