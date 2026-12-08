# Credit risk scoring (NPL) with MLflow tracking

An end-to-end credit scoring project: predict which personal loans will reach 90+ days past due
(NPL), validate the model the way it will be used (out of time), calibrate its probabilities, choose
the approval cutoff by profit, explain the score, and track every experiment and model version in MLflow.

> **All data is simulated.** The true default probability of every loan is known, so the model can be
> compared against the best score anyone could build with these variables. The unit economics
> (USD 120 profit per repaid loan, USD 900 loss per NPL) are assumptions, not measurements.

![decision](reports/decision.png)

## Business case

A fintech lends to individuals. A loan is **NPL** if it reaches 90+ days past due within 12 months.
The score decides whom to approve. A wrong decision costs money in both directions: approving a bad
loan loses USD 900, rejecting a good one forgoes USD 120.

## Pipeline

| Step | Command | What it shows |
|---|---|---|
| 1 | `creditrisk simulate` / `explore` | 60,000 loans, NPL by segment, theoretical ceiling of the model |
| 2 | `creditrisk train-baseline` | Logistic regression: AUC, Gini, KS, decile table, ROC and KS charts |
| 3 | `creditrisk compare` | Random vs out-of-time validation; logistic vs gradient boosting |
| 4 | `creditrisk decide` | Recalibration with recent data and cutoff by expected profit |
| 5 | `creditrisk explain` | Permutation importance, odds ratios and reasons for one client |
| 6 | `creditrisk track` | 4 experiments logged in MLflow, best model registered as `champion` |

## Key results

- **Portfolio:** 60,000 loans, 8.68% NPL. Ceiling of the model (AUC using the true probability): about 0.78.
- **Baseline (random split):** AUC 0.771, Gini 0.542, KS 0.414. Top decile: 31% NPL, lift 3.6.
- **Out-of-time (train until Jun 2025, test Jul-Dec 2025):** AUC drops only to 0.758, but the model
  predicts 8.06% default on average while the real rate was 10.70%. **The ranking holds; the probabilities do not.**
- **Recalibration with recent data:** average predicted PD goes from 7.99% to 10.52% (real: 10.71%).
- **Cutoff by profit:** approve if PD < 120 / (120 + 900) = 11.76%. Profit in the test period:

| Policy | Approval | NPL of approved | Profit (USD) |
|---|---|---|---|
| Approve everyone | 100% | 10.71% | 80,760 |
| Cutoff, uncalibrated PD | 79.6% | 6.48% | 323,280 |
| Cutoff, recalibrated PD | 69.4% | 5.22% | 348,540 |
| Best possible cutoff (hindsight) | 70.5% | 5.23% | 353,580 |

- **Explainability:** debt-to-income, income and credit history drive the score; age and employment
  years contribute nothing, as simulated.
- **Experiments:** logistic vs gradient boosting, with and without a loan-to-income ratio. All four land
  within noise (AUC 0.762-0.766), so the simplest and most explainable model is the champion.

![mlflow](docs/mlflow_compare.png)

## MLflow

```bash
creditrisk track
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Each run logs parameters, metrics, charts, the calibration table and the model (pipeline plus
recalibrator, packed together). The best run is registered as `credit-risk-npl-scorecard` with the
alias `champion`, and it can be loaded by alias:

```python
import mlflow

model = mlflow.sklearn.load_model("models:/credit-risk-npl-scorecard@champion")
default_probability = model.predict(features)  # calibrated PD for each loan
```

## Run it

```bash
pip install -e ".[dev]"
creditrisk simulate
creditrisk explore
creditrisk track
pytest -q
```

## Design decisions and limitations

- **Simulated data with known truth** makes it possible to measure how far the model is from the ceiling
  and to catch leakage: an AUC far above it would be a red flag.
- **Out-of-time validation** is the default view; the random split is shown only to contrast.
- **Ranking and calibration are different problems.** Gini does not detect a shifted average PD.
- **The decision is economic.** Results depend on the profit and loss assumptions.
- Not covered: reject inference (outcomes exist only for approved loans), fairness checks on variables
  such as region, the 12-month outcome lag when recalibrating, and monitoring of drift in production.

## Next steps

Population stability monitoring (PSI), fairness audit, tuned gradient boosting with monotonic
constraints, and a scheduled retraining job.