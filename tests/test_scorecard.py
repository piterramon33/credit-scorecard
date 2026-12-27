from __future__ import annotations

import numpy as np
import pytest

from scorecard import audit
from scorecard.cli import main
from scorecard.data import FEATURES, generate
from scorecard.model import CUTOFF, Scorecard


@pytest.fixture(scope="module")
def fitted():
    data = generate(6000, seed=7)
    return data, Scorecard.fit(data.X[:4000], data.defaulted[:4000])


def test_group_is_not_a_feature_and_data_is_reproducible():
    a, b = generate(500, seed=2), generate(500, seed=2)
    assert a.X.shape[1] == len(FEATURES) == 6 and "group" not in FEATURES
    assert np.array_equal(a.X, b.X) and set(a.group) == {"A", "B"}


def test_the_model_ranks_risk_and_is_roughly_calibrated(fitted):
    from sklearn.metrics import roc_auc_score

    data, model = fitted
    p, y = model.probability(data.X[4000:]), data.defaulted[4000:]
    assert roc_auc_score(y, p) > 0.7
    assert abs(p.mean() - y.mean()) < 0.03


def test_reasons_name_what_raised_the_risk(fitted):
    data, model = fitted
    x = data.X[0].copy()
    x[FEATURES.index("debt_to_income")] = 0.9
    x[FEATURES.index("missed_payments")] = 4
    reasons = model.reasons(x)
    assert reasons and any("debt" in r for r in reasons) and any("missed" in r for r in reasons)
    assert model.probability(x.reshape(1, -1))[0] >= CUTOFF


def test_calibration_and_group_metrics():
    p = np.array([0.1] * 50 + [0.5] * 50)
    y = np.array([0] * 45 + [1] * 5 + [0] * 25 + [1] * 25)
    assert audit.calibration_gap(p, y) == pytest.approx(0.0)
    group = np.array(["A", "B"] * 50)
    out = audit.by_group(p, y, group, p < 0.2)
    assert out["A"]["approval_rate"] == out["B"]["approval_rate"] == 0.5
    assert out["approval_ratio_low_to_high"] == 1.0


def test_psi_is_zero_for_the_same_population_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert audit.psi(base, rng.normal(0, 1, 5000)) < 0.02
    assert audit.psi(base, rng.normal(1, 1, 5000)) > 0.25


def test_downturn_raises_defaults_the_model_did_not_expect(fitted):
    _, model = fitted
    shock = generate(4000, seed=9, downturn=True)
    assert shock.defaulted.mean() > model.probability(shock.X).mean() + 0.02


def test_command_line(capsys):
    assert main(["explain", "--count", "8"]) == 0
    out = capsys.readouterr().out
    assert out.count("predicted default") == 8


def test_cutoff_table_moves_the_right_way(fitted):
    data, model = fitted
    p, y, g = model.probability(data.X[4000:]), data.defaulted[4000:], data.group[4000:]
    rows = audit.cutoff_table(p, y, g, [0.08, 0.15, 0.25])
    approvals = [r["approval_rate"] for r in rows]
    losses = [r["default_rate_when_approved"] for r in rows]
    assert approvals == sorted(approvals) and losses == sorted(losses)


def test_recalibration_fixes_the_level_after_a_shock(fitted):
    _, model = fitted
    shock = generate(6000, seed=11, downturn=True)
    p = model.probability(shock.X)
    fix = audit.recalibrate(p[:2000], shock.defaulted[:2000])
    rest, y = p[2000:], shock.defaulted[2000:]
    assert abs(fix(rest).mean() - y.mean()) < abs(rest.mean() - y.mean())
    order_before, order_after = np.argsort(rest), np.argsort(fix(rest))
    assert np.array_equal(order_before, order_after)  # ranking unchanged


def test_maturation_curve_and_early_recalibration(fitted):
    data, model = fitted
    curve = audit.maturation_curve(data.months_to_default)
    values = [curve[m] for m in range(1, 13)]
    assert values == sorted(values) and values[-1] == 1.0 and 0.2 < curve[3] < 0.7
    assert ((data.months_to_default > 0) == (data.defaulted == 1)).all()

    shock = generate(6000, seed=13, downturn=True)
    p = model.probability(shock.X)
    seen = ((shock.months_to_default > 0) & (shock.months_to_default <= 6)).astype(int)
    shift, target = audit.early_recalibrate(p[:3000], seen[:3000], curve[6])
    assert abs(shift(p[3000:]).mean() - shock.defaulted[3000:].mean()) < abs(p[3000:].mean() - shock.defaulted[3000:].mean())
