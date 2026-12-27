"""Fit on 70% of applicants, audit on the other 30%, then on a downturn population."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import audit
from .data import FEATURES, generate
from .model import CUTOFF, Scorecard


def run(seed: int = 1) -> dict[str, Any]:
    data = generate(seed=seed)
    cut = int(len(data.defaulted) * 0.7)
    Xtr, ytr, Xte, yte, gte = data.X[:cut], data.defaulted[:cut], data.X[cut:], data.defaulted[cut:], data.group[cut:]
    model = Scorecard.fit(Xtr, ytr)
    p = model.probability(Xte)
    approved = p < CUTOFF
    boosted = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    # Same scorecard, but income removed: does the group gap come through income?
    no_income = [i for i, f in enumerate(FEATURES) if f != "log_income"]
    blind = Scorecard.fit(Xtr[:, no_income], ytr)
    p_blind = blind.probability(Xte[:, no_income])

    shock = generate(8000, seed=seed + 100, downturn=True)
    p_shock = model.probability(shock.X)
    # 2,000 post-shock loans whose outcome is known; measure the fix on the other 6,000.
    fix = audit.recalibrate(p_shock[:2000], shock.defaulted[:2000])
    rest_y, rest_before = shock.defaulted[2000:], p_shock[2000:]
    rest_after = fix(rest_before)
    # Recalibrating early: defaults seen by month m, scaled by the maturation curve of past loans.
    curve = audit.maturation_curve(data.months_to_default[:cut])
    early = []
    for month in (3, 6, 12):
        seen = (shock.months_to_default[:2000] > 0) & (shock.months_to_default[:2000] <= month)
        shift, target = audit.early_recalibrate(p_shock[:2000], seen.astype(int), curve[month])
        adjusted = shift(rest_before)
        early.append({"month": month, "share_of_defaults_seen_normally": round(curve[month], 3),
                      "estimated_default_rate": round(float(target), 4),
                      "mean_predicted_after": round(float(adjusted.mean()), 4),
                      "calibration_gap_after": round(audit.calibration_gap(adjusted, rest_y), 4)})
    psi_features = {f: round(audit.psi(Xtr[:, i], shock.X[:, i]), 3) for i, f in enumerate(FEATURES)}
    psi_test = {f: round(audit.psi(Xtr[:, i], Xte[:, i]), 3) for i, f in enumerate(FEATURES)}

    return {
        "cutoff": CUTOFF,
        "test": {
            "applicants": int(len(yte)),
            "default_rate": round(float(yte.mean()), 4),
            "auc_scorecard": round(float(roc_auc_score(yte, p)), 4),
            "auc_gradient_boosting": round(float(roc_auc_score(yte, boosted)), 4),
            "auc_true_risk": round(float(roc_auc_score(yte, data.true_risk[cut:])), 4),
            "brier": round(float(brier_score_loss(yte, p)), 4),
            "calibration_gap": round(audit.calibration_gap(p, yte), 4),
            "calibration": audit.calibration(p, yte),
            "approval_rate": round(float(approved.mean()), 4),
            "by_group": audit.by_group(p, yte, gte, approved),
            "by_group_without_income": audit.by_group(p_blind, yte, gte, p_blind < CUTOFF),
            "auc_without_income": round(float(roc_auc_score(yte, p_blind)), 4),
            "psi_vs_training": psi_test,
            "cutoffs": audit.cutoff_table(p, yte, gte, [0.08, 0.10, 0.12, 0.15, 0.20, 0.25]),
        },
        "downturn": {
            "applicants": int(len(shock.defaulted)),
            "observed_default_rate": round(float(shock.defaulted.mean()), 4),
            "mean_predicted": round(float(p_shock.mean()), 4),
            "calibration_gap": round(audit.calibration_gap(p_shock, shock.defaulted), 4),
            "approval_rate": round(float((p_shock < CUTOFF).mean()), 4),
            "default_rate_when_approved": round(float(shock.defaulted[p_shock < CUTOFF].mean()), 4),
            "psi_by_feature": psi_features,
            "psi_score": round(audit.psi(model.probability(Xtr), p_shock), 3),
            "recalibrated_on": 2000,
            "early_recalibration": early,
            "after_fix": {
                "applicants": int(len(rest_y)),
                "observed_default_rate": round(float(rest_y.mean()), 4),
                "mean_predicted_before": round(float(rest_before.mean()), 4),
                "mean_predicted_after": round(float(rest_after.mean()), 4),
                "calibration_gap_before": round(audit.calibration_gap(rest_before, rest_y), 4),
                "calibration_gap_after": round(audit.calibration_gap(rest_after, rest_y), 4),
                "approval_rate_after": round(float((rest_after < CUTOFF).mean()), 4),
                "default_rate_when_approved_after": round(float(rest_y[rest_after < CUTOFF].mean()), 4),
            },
        },
    }


def render(r: dict[str, Any]) -> str:
    t, d = r["test"], r["downturn"]
    g, gb = t["by_group"], t["by_group_without_income"]
    rows = [("Approval rate", "approval_rate", "{:.1%}"), ("Good payers approved", "good_payers_approved", "{:.1%}"),
            ("Default rate among approved", "default_rate_when_approved", "{:.1%}"),
            ("Mean predicted default", "mean_predicted", "{:.1%}"), ("Observed default", "observed_default_rate", "{:.1%}")]
    out = ["# Evaluation", "",
           f"Test set: {t['applicants']:,} applicants, {t['default_rate']:.1%} defaulted. Decline at a predicted "
           f"default of {r['cutoff']:.0%} or more.", "",
           "| Model | AUC |", "|---|---:|",
           f"| Scorecard (logistic regression) | {t['auc_scorecard']:.3f} |",
           f"| Gradient boosting | {t['auc_gradient_boosting']:.3f} |",
           f"| The true risk the data was generated from (ceiling) | {t['auc_true_risk']:.3f} |", "",
           f"Brier score {t['brier']:.4f}; largest gap between predicted and observed default across deciles "
           f"{t['calibration_gap']:.1%}.", "",
           "## By group (group is never a model input)", "",
           "| | A | B | A, no income feature | B, no income feature |", "|---|---:|---:|---:|---:|"]
    for label, key, fmt in rows:
        out.append(f"| {label} | {fmt.format(g['A'][key])} | {fmt.format(g['B'][key])} | "
                   f"{fmt.format(gb['A'][key])} | {fmt.format(gb['B'][key])} |")
    out += [f"| Approval ratio, lower to higher (4/5 rule: 0.8+) | {g['approval_ratio_low_to_high']:.2f} | | "
            f"{gb['approval_ratio_low_to_high']:.2f} | |",
            "", f"AUC without the income feature: {t['auc_without_income']:.3f}.", "",
            "## Downturn population", "",
            f"{d['applicants']:,} applicants after a shock: observed default {d['observed_default_rate']:.1%}, "
            f"model predicted {d['mean_predicted']:.1%} on average (largest decile gap {d['calibration_gap']:.1%}). "
            f"Approved {d['approval_rate']:.1%}, of whom {d['default_rate_when_approved']:.1%} defaulted.", "",
            "| Feature | PSI on the test set | PSI in the downturn |", "|---|---:|---:|"]
    out += [f"| {f} | {t['psi_vs_training'][f]:.3f} | {v:.3f} |" for f, v in d["psi_by_feature"].items()]
    out += [f"| score | | {d['psi_score']:.3f} |", "", "PSI below 0.1 is stable, 0.1 to 0.25 worth watching, above 0.25 needs action.", ""]
    a = d["after_fix"]
    out += ["## Recalibration after the shock", "",
            f"Intercept and slope refitted on {d['recalibrated_on']:,} post-shock loans with known outcomes; "
            f"measured on the other {a['applicants']:,}.", "",
            "| | Before | After |", "|---|---:|---:|",
            f"| Mean predicted default (observed {a['observed_default_rate']:.1%}) | {a['mean_predicted_before']:.1%} | {a['mean_predicted_after']:.1%} |",
            f"| Largest decile gap | {a['calibration_gap_before']:.1%} | {a['calibration_gap_after']:.1%} |",
            f"| Approval rate at the same cut-off | {d['approval_rate']:.1%} | {a['approval_rate_after']:.1%} |",
            f"| Default rate among approved | {d['default_rate_when_approved']:.1%} | {a['default_rate_when_approved_after']:.1%} |", "",
            "## Recalibrating before a year has passed", "",
            "Defaults seen by month m among the 2,000 recent loans, divided by the share of defaults past loans "
            f"showed by month m. Observed 12-month default on the other 6,000: {a['observed_default_rate']:.1%}.", "",
            "| Month | Share of defaults normally seen | Estimated 12-month default | Mean predicted after | Largest decile gap |",
            "|---:|---:|---:|---:|---:|"]
    out += [f"| {x['month']} | {x['share_of_defaults_seen_normally']:.0%} | {x['estimated_default_rate']:.1%} | "
            f"{x['mean_predicted_after']:.1%} | {x['calibration_gap_after']:.1%} |" for x in d["early_recalibration"]]
    out += ["", "## Cut-off trade-off (test set)", "",
            "| Decline at | Approved | Default among approved | Approval ratio B/A | Good-payer gap |", "|---:|---:|---:|---:|---:|"]
    out += [f"| {c['cutoff']:.0%} | {c['approval_rate']:.1%} | {c['default_rate_when_approved']:.1%} | "
            f"{c['approval_ratio_low_to_high']:.2f} | {c['good_payer_gap']:.1%} |" for c in t["cutoffs"]]
    out.append("")
    return "\n".join(out)


def main(out_dir: str = "reports") -> dict[str, Any]:
    report = run()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return report
