"""scorecard eval | explain"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scorecard", description="Credit scorecard with audit")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("eval", help="fit, audit and write reports/")
    e.add_argument("--out", default="reports")
    x = sub.add_parser("explain", help="decisions and reasons for a few fictional applicants")
    x.add_argument("--count", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "eval":
        from .evaluate import main as run_eval

        run_eval(args.out)
        return 0
    from .data import generate
    from .model import CUTOFF, Scorecard

    data = generate(5000, seed=3)
    model = Scorecard.fit(data.X, data.defaulted)
    sample = generate(args.count, seed=4)
    for x, p in zip(sample.X, model.probability(sample.X)):
        if p < CUTOFF:
            print(f"approved   predicted default {p:.1%}")
        else:
            print(f"declined   predicted default {p:.1%}: " + "; ".join(model.reasons(x)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
