# Credit Scorecard

[![CI](https://github.com/piterramon33/credit-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/credit-scorecard/actions/workflows/ci.yml)

A credit default model with the checks a lender has to run: is the probability it gives calibrated,
does it treat groups of applicants differently, can it say why it declined someone, and will it notice
when the economy changes under it.

Stack: Python, scikit-learn, NumPy. Fictional applicants.

## Results

Fitted on 14,000 applicants, audited on 6,000 others, then on 8,000 applicants after an economic shock.
Full report: [reports/metrics.md](reports/metrics.md).

**Accuracy.** The simple model is the right one here.

| Model | AUC |
|---|---:|
| Scorecard (logistic regression) | 0.761 |
| Gradient boosting | 0.736 |
| Ceiling: the true risk the data was generated from | 0.762 |

The scorecard is calibrated: across deciles of predicted risk, predicted and observed default rates
never differ by more than 2 points. Gradient boosting scores lower because the true risk in this data
is close to linear; on real data that may not hold, and the comparison is worth re-running there.

**Fairness.** Group (A or B) is never a model input. Group B earns less on average, and income
genuinely affects risk.

| | Group A | Group B | A, model without income | B, model without income |
|---|---:|---:|---:|---:|
| Approval rate | 89.5% | 85.6% | 88.2% | 90.0% |
| Good payers approved | 91.6% | 88.2% | 90.3% | 92.2% |
| Predicted default (mean) | 7.1% | 8.4% | 7.6% | 7.4% |
| Observed default | 7.7% | 8.6% | 7.7% | 8.6% |

The scorecard passes the four-fifths rule (approval ratio 0.96), but creditworthy people in group B are
approved 3.4 points less often. Removing income closes that gap and even reverses it. The cost: the
model gets worse (AUC 0.742), and it **underestimates group B's risk** (7.4% predicted against 8.6%
observed), so B applicants are approved into loans that default more often. There is no free fix:
which of these outcomes is acceptable is a policy decision, and the audit is what makes the choice
visible.

**Drift.** After the shock, 15.4% defaulted while the model expected 10.5%. The monitoring signals
caught it:

| Signal | Value | Reading |
|---|---:|---|
| PSI of debt-to-income | 0.41 | act (above 0.25) |
| PSI of the score | 0.18 | watch (0.1 to 0.25) |
| Every other feature | 0.03 or less | stable |

PSI measures the change in who applies. It cannot see the part of the shock that the features do not
explain, so default rates must be monitored too, as they mature.

## What it does

```bash
uv sync --extra dev
uv run scorecard eval        # fit, audit, write reports/
uv run scorecard explain     # decisions and reasons for a few fictional applicants
uv run pytest
```

`explain` prints, for each declined applicant, the features that pushed their risk up the most compared
with an average applicant, for example *"debt compared with income (62%) is higher than usual; missed
payments in the last two years (3.0) is higher than usual"*. Lenders must give such reasons when they
decline someone, and a linear model makes them exact rather than approximate.

## How the audit works

- **Calibration:** predicted against observed default by decile of predicted risk, plus the Brier score.
- **Groups:** approval rate, approval of good payers (equal opportunity), default rate among the approved,
  and calibration, each per group. The four-fifths rule compares the lowest approval rate with the highest.
- **Proxy check:** the same model refitted without income, to see how much of a group gap runs through it.
- **Drift:** the population stability index, per feature and for the score, against the training data.

## Limitations

- **Synthetic data**, made by the same person who wrote the model. In it, group affects risk only through
  income. Real data has more proxies (postcode, job type) and messier causes.
- **One cut-off (15%), chosen in advance.** The fairness numbers move with it.
- **Defaults are observed after a year.** The drift section uses them at once; in practice they arrive late.
- **Two groups.** Real audits cover several attributes and their intersections.

## Layout

```
src/scorecard/
  data.py       fictional applicants, a normal year and a downturn
  model.py      the scorecard, the cut-off and the reasons for each decline
  audit.py      calibration, group metrics, population stability index
  evaluate.py   the measurements above
  cli.py        scorecard eval | explain
```
