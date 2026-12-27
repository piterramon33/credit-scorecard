"""The checks a lender should run before and after a scorecard goes live."""

from __future__ import annotations

from typing import Any

import numpy as np


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Predicted against observed default rate, by decile of predicted risk."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    index = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [{"predicted": round(float(p[index == b].mean()), 4), "observed": round(float(y[index == b].mean()), 4),
             "count": int((index == b).sum())} for b in range(bins) if (index == b).any()]


def calibration_gap(p: np.ndarray, y: np.ndarray) -> float:
    """Largest gap between predicted and observed default rate across deciles."""
    return max(abs(row["predicted"] - row["observed"]) for row in calibration(p, y))


def by_group(p: np.ndarray, y: np.ndarray, group: np.ndarray, approved: np.ndarray) -> dict[str, Any]:
    """Approval and error rates per group.

    * approval_rate: share of applicants approved.
    * good_payers_approved: among people who did not default, share approved
      ("equal opportunity": creditworthy people should get credit at the same rate).
    * default_rate_when_approved: among approved, share who defaulted.
    * predicted_vs_observed: is the score equally calibrated for each group?
    """
    out = {}
    for g in sorted(set(group)):
        m = group == g
        good = m & (y == 0)
        out[g] = {
            "applicants": int(m.sum()),
            "approval_rate": round(float(approved[m].mean()), 4),
            "good_payers_approved": round(float(approved[good].mean()), 4),
            "default_rate_when_approved": round(float(y[m & approved].mean()), 4),
            "mean_predicted": round(float(p[m].mean()), 4),
            "observed_default_rate": round(float(y[m].mean()), 4),
        }
    rates = [v["approval_rate"] for v in out.values()]
    good = [v["good_payers_approved"] for v in out.values()]
    out["approval_ratio_low_to_high"] = round(min(rates) / max(rates), 3)  # four-fifths rule: >= 0.8
    out["good_payer_gap"] = round(max(good) - min(good), 4)
    return out


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index. Below 0.1 stable, 0.1-0.25 watch, above 0.25 act."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def cutoff_table(p: np.ndarray, y: np.ndarray, group: np.ndarray, cutoffs: list[float]) -> list[dict[str, float]]:
    """How approvals, losses and the gap between groups move with the cut-off."""
    rows = []
    for cutoff in cutoffs:
        approved = p < cutoff
        groups = by_group(p, y, group, approved)
        rows.append({
            "cutoff": cutoff,
            "approval_rate": round(float(approved.mean()), 4),
            "default_rate_when_approved": round(float(y[approved].mean()), 4) if approved.any() else 0.0,
            "approval_ratio_low_to_high": groups["approval_ratio_low_to_high"],
            "good_payer_gap": groups["good_payer_gap"],
        })
    return rows


def recalibrate(p: np.ndarray, y: np.ndarray):
    """Refit only the model's intercept and slope on recent outcomes (Platt scaling on the logit).

    The ranking of applicants is kept; only the probabilities move. Needs outcomes
    that have matured, so in practice it lags the shock by the time defaults take.
    """
    from sklearn.linear_model import LogisticRegression

    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, None)).reshape(-1, 1)
    fit = LogisticRegression().fit(logit, y)

    def apply(q: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, None)).reshape(-1, 1)
        return fit.predict_proba(z)[:, 1]

    return apply


def maturation_curve(months_to_default: np.ndarray) -> dict[int, float]:
    """Share of all 12-month defaults that have already happened by each month (from past loans)."""
    times = months_to_default[months_to_default > 0]
    return {m: float((times <= m).mean()) for m in range(1, 13)}


def early_recalibrate(p: np.ndarray, defaulted_so_far: np.ndarray, share_by_now: float):
    """Shift the model's intercept so its mean matches the default rate expected at 12 months.

    expected = defaults seen so far / share of defaults usually seen by now.
    Only the level moves; the ranking is kept. It assumes defaults arrive at the
    same pace as in past loans, which a crisis can change.
    """
    target = min(0.99, defaulted_so_far.mean() / share_by_now)
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, None))
    low, high = -10.0, 10.0
    for _ in range(60):
        shift = (low + high) / 2
        if (1 / (1 + np.exp(-(logit + shift)))).mean() < target:
            low = shift
        else:
            high = shift

    def apply(q: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, None))
        return 1 / (1 + np.exp(-(z + shift)))

    return apply, target
