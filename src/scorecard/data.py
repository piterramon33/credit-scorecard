"""Fictional loan applicants and whether they defaulted.

Default risk depends only on financial facts: debt-to-income, income, missed
payments, length of credit history, years in the job and the size of the loan.
Group membership (A or B) plays no part in it, and the model never sees it.

But group B earns less on average, as many disadvantaged groups do. So a model
that is fair in the narrow sense (same rule for everyone) can still approve the
two groups at different rates. Measuring that, and seeing where it comes from,
is the point of the audit.

`downturn=True` makes a second population after an economic shock: more debt,
less income, and a higher default rate that the features do not fully explain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ["log_income", "debt_to_income", "missed_payments", "history_years", "job_years", "loan_to_income"]
LABELS = {
    "log_income": "income",
    "debt_to_income": "debt compared with income",
    "missed_payments": "missed payments in the last two years",
    "history_years": "length of credit history",
    "job_years": "time in current job",
    "loan_to_income": "loan amount compared with income",
}


@dataclass
class Applicants:
    X: np.ndarray  # columns as FEATURES
    defaulted: np.ndarray  # 1 = defaulted within a year
    group: np.ndarray  # "A" or "B": for auditing only, never a model input
    true_risk: np.ndarray
    months_to_default: np.ndarray  # 1-12 for those who defaulted, 0 otherwise


def generate(n: int = 20000, *, seed: int = 1, downturn: bool = False) -> Applicants:
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n) < 0.35, "B", "A")
    income = rng.lognormal(np.where(group == "A", np.log(42000), np.log(33000)), 0.45)
    dti = np.clip(rng.beta(2.2, 5.5, n) + rng.normal(0, 0.02, n), 0.01, 0.95)
    missed = rng.poisson(np.where(dti > 0.4, 0.7, 0.3))
    history = np.clip(rng.gamma(3.0, 3.0, n), 0.2, 40)
    job = np.clip(rng.gamma(2.0, 2.5, n), 0, 35)
    loan = income * np.clip(rng.lognormal(np.log(0.25), 0.5, n), 0.02, 1.5)
    if downturn:
        income *= 0.92
        dti = np.clip(dti + 0.08, 0.01, 0.98)
    X = np.column_stack([np.log(income), dti, missed, history, job, loan / income])
    logit = (-2.4 + 4.0 * (dti - 0.3) - 0.9 * (np.log(income) - np.log(40000)) + 0.55 * missed
             - 0.05 * history - 0.06 * job + 1.2 * (loan / income - 0.25) + (0.5 if downturn else 0.0))
    risk = 1 / (1 + np.exp(-logit))
    defaulted = (rng.random(n) < risk).astype(int)
    # Drawn last so the applicants above do not change. Most defaults come in the first months.
    months = np.minimum(12, 1 + np.floor(rng.beta(1.3, 2.2, n) * 12)).astype(int) * defaulted
    return Applicants(X, defaulted, group, risk, months)
