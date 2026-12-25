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
