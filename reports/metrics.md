# Evaluation

Test set: 6,000 applicants, 8.0% defaulted. Decline at a predicted default of 15% or more.

| Model | AUC |
|---|---:|
| Scorecard (logistic regression) | 0.761 |
| Gradient boosting | 0.736 |
| The true risk the data was generated from (ceiling) | 0.762 |

Brier score 0.0663; largest gap between predicted and observed default across deciles 2.0%.

## By group (group is never a model input)

| | A | B | A, no income feature | B, no income feature |
|---|---:|---:|---:|---:|
| Approval rate | 89.5% | 85.6% | 88.2% | 90.0% |
| Good payers approved | 91.6% | 88.2% | 90.3% | 92.2% |
| Default rate among approved | 5.5% | 5.9% | 5.5% | 6.3% |
| Mean predicted default | 7.1% | 8.4% | 7.6% | 7.4% |
| Observed default | 7.7% | 8.6% | 7.7% | 8.6% |
| Approval ratio, lower to higher (4/5 rule: 0.8+) | 0.96 | | 0.98 | |

AUC without the income feature: 0.742.

## Downturn population

8,000 applicants after a shock: observed default 15.4%, model predicted 10.5% on average (largest decile gap 10.7%). Approved 79.1%, of whom 10.1% defaulted.

| Feature | PSI on the test set | PSI in the downturn |
|---|---:|---:|
| log_income | 0.002 | 0.034 |
| debt_to_income | 0.002 | 0.412 |
| missed_payments | 0.000 | 0.001 |
| history_years | 0.001 | 0.002 |
| job_years | 0.002 | 0.002 |
| loan_to_income | 0.004 | 0.029 |
| score | | 0.181 |

PSI below 0.1 is stable, 0.1 to 0.25 worth watching, above 0.25 needs action.

## Recalibration after the shock

Intercept and slope refitted on 2,000 post-shock loans with known outcomes; measured on the other 6,000.

| | Before | After |
|---|---:|---:|
| Mean predicted default (observed 15.4%) | 10.5% | 15.3% |
| Largest decile gap | 9.8% | 4.3% |
| Approval rate at the same cut-off | 79.1% | 65.1% |
| Default rate among approved | 10.1% | 8.4% |

## Recalibrating before a year has passed

Defaults seen by month m among the 2,000 recent loans, divided by the share of defaults past loans showed by month m. Observed 12-month default on the other 6,000: 15.4%.

| Month | Share of defaults normally seen | Estimated 12-month default | Mean predicted after | Largest decile gap |
|---:|---:|---:|---:|---:|
| 3 | 36% | 17.3% | 17.2% | 5.2% |
| 6 | 71% | 15.4% | 15.3% | 2.2% |
| 12 | 100% | 15.3% | 15.3% | 2.3% |

## Cut-off trade-off (test set)

| Decline at | Approved | Default among approved | Approval ratio B/A | Good-payer gap |
|---:|---:|---:|---:|---:|
| 8% | 70.3% | 3.8% | 0.91 | 6.7% |
| 10% | 78.3% | 4.6% | 0.93 | 5.1% |
| 12% | 83.1% | 5.0% | 0.95 | 3.9% |
| 15% | 88.1% | 5.6% | 0.96 | 3.5% |
| 20% | 92.6% | 6.2% | 0.99 | 0.7% |
| 25% | 95.4% | 6.6% | 0.99 | 0.8% |
