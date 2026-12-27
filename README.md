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

**Fixing the drift.** Refitting only the model's intercept and slope on 2,000 post-shock loans whose
outcome is known, and measuring on the other 6,000:

| | Before | After |
|---|---:|---:|
| Mean predicted default (observed 15.4%) | 10.5% | 15.3% |
| Largest gap between predicted and observed, by decile | 9.8% | 4.3% |
| Approval rate at the same 15% cut-off | 79.1% | 65.1% |
| Default rate among the approved | 10.1% | 8.4% |

The ranking of applicants is unchanged; only the probabilities move, and with honest probabilities the
same cut-off approves fewer people and loses less. The catch is time: those 2,000 outcomes take months
to mature. ("Before" approval and default rates are over all 8,000 post-shock applicants.)

**Not waiting a year.** Past loans show what share of a year's defaults has already happened by each
month: the maturation curve. Dividing the defaults seen so far by that share estimates the 12-month
rate early, and the model's intercept is shifted to match (on the same 2,000 recent loans, measured on
the other 6,000, where 15.4% defaulted):

| Recalibrate after | Defaults normally seen by then | Estimated 12-month default | Largest decile gap after |
|---:|---:|---:|---:|
| 3 months | 36% | 17.3% | 5.2% |
| 6 months | 71% | 15.4% | 2.2% |
| 12 months | 100% | 15.3% | 2.3% |

Six months gives practically the 12-month answer in half the time. Three months overshoots: few
defaults have arrived, and dividing by 36% magnifies the noise. The method assumes defaults arrive at
the same pace as before the shock. In this data that is true by construction; in a real crisis defaults
often come sooner, which would push the early estimate higher still. Shifting only the intercept also
did better here than refitting intercept and slope (2.3% against 4.3% at 12 months), since the shock
moved the level of risk and not how the features rank it.

**Where to set the cut-off.** Fairness depends on risk appetite:

| Decline at | Approved | Default among approved | Approval ratio B/A | Good payers: gap A-B |
|---:|---:|---:|---:|---:|
| 8% | 70.3% | 3.8% | 0.91 | 6.7 points |
| 10% | 78.3% | 4.6% | 0.93 | 5.1 points |
| 12% | 83.1% | 5.0% | 0.95 | 3.9 points |
| 15% | 88.1% | 5.6% | 0.96 | 3.5 points |
| 20% | 92.6% | 6.2% | 0.99 | 0.7 points |
| 25% | 95.4% | 6.6% | 0.99 | 0.8 points |

A stricter lender widens the gap between groups, because group B sits closer to any cut-off on income.
A looser one closes it at the price of more defaults. The table puts that choice in front of whoever
signs off the policy.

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
- **Recalibration:** Platt scaling on the model's logit, fitted on recent matured outcomes; or, before
  they mature, an intercept shift to the rate the maturation curve predicts.
- **Cut-off table:** approvals, losses and group gaps at six cut-offs.

## Limitations

- **Synthetic data**, made by the same person who wrote the model. In it, group affects risk only through
  income. Real data has more proxies (postcode, job type) and messier causes.
- **One cut-off (15%) by default.** The table above shows how the fairness numbers move with it.
- **Defaults are observed over a year.** The early recalibration above assumes the pace at which they
  arrive does not change with the economy.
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
