"""The scorecard: a logistic regression on standardised features.

Chosen over a more flexible model on purpose: every decision can be explained
feature by feature, which a lender must do when it declines someone. evaluate.py
measures what that choice costs against gradient boosting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, LABELS

CUTOFF = 0.15  # decline when the estimated probability of default is at or above this


@dataclass
class Scorecard:
    pipeline: object

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "Scorecard":
        return cls(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y))

    def probability(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def approve(self, X: np.ndarray) -> np.ndarray:
        return self.probability(X) < CUTOFF

    def reasons(self, x: np.ndarray, top: int = 3) -> list[str]:
        """Features that pushed this applicant's risk up the most, against an average applicant.

        On standardised inputs the average applicant sits at zero, so each feature's
        push is its coefficient times the applicant's standardised value.
        """
        scaler, logistic = self.pipeline.steps[0][1], self.pipeline.steps[1][1]
        push = logistic.coef_[0] * scaler.transform(x.reshape(1, -1))[0]
        order = [i for i in np.argsort(-push) if push[i] > 0][:top]
        return [_reason(FEATURES[i], x[i], scaler.mean_[i]) for i in order]


def _reason(feature: str, value: float, mean: float) -> str:
    direction = "higher" if value > mean else "lower"
    shown = {"log_income": lambda v: f"{np.exp(v):,.0f}", "debt_to_income": lambda v: f"{v:.0%}",
             "loan_to_income": lambda v: f"{v:.0%}"}.get(feature, lambda v: f"{v:.1f}")
    return f"{LABELS[feature]} ({shown(value)}) is {direction} than usual"
