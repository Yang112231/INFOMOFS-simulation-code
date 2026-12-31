"""Compare each solar configuration with no solar power for one charging policy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from simulation import SCENARIOS, STRATEGIES, Simulation


METRICS = ("delayed(%)", "non_served(%)")


def _sample(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all():
        raise ValueError("Each sample needs at least two finite observations")
    return a


def _interval(diff, se, df):
    margin = stats.t.ppf(0.975, df) * se
    return (diff - margin, diff + margin), margin


def paired(strategy_A, strategy_B):
    """Pair runs by seed, in input order."""
    a, b = _sample(strategy_A), _sample(strategy_B)
    if a.size != b.size:
        raise ValueError("Paired observations must have equal sample sizes")
    d = a - b
    return _interval(d.mean(), d.std(ddof=1) / np.sqrt(d.size), d.size - 1)


def welch(strategy_A, strategy_B):
    a, b = _sample(strategy_A), _sample(strategy_B)
    diff = a.mean() - b.mean()
    u, v = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if u + v == 0:
        # With two constant samples the Welch degrees of freedom are undefined.
        return (diff, diff), 0.0
    df = (u + v) ** 2 / (u ** 2 / (a.size - 1) + v ** 2 / (b.size - 1))
    return _interval(diff, np.sqrt(u + v), df)


def run_case(strategy, metric, scenario, runs, horizon, seed):
    values = []
    for run in range(runs):
        sim = Simulation(strategy, scenario, horizon, rng_seed=seed + run)
        sim.advance()
        _, vehicles = sim.results()
        values.append(vehicles[metric].iloc[0])
    return _sample(values)


def run_experiment(strategy, comparison_parameters, runs=10, horizon=30, seed=42):
    """Return one row per method and non-baseline scenario, in percentage points."""
    metric = comparison_parameters
    if strategy not in STRATEGIES or metric not in METRICS:
        raise ValueError("Unknown strategy or comparison metric")
    if runs < 2 or horizon < 1:
        raise ValueError("Use at least two runs and a positive horizon")
    if seed < 0 or seed + (len(SCENARIOS) + 1) * runs > 2**32:
        raise ValueError("All replication seeds must fit in the 32-bit unsigned range")

    rows = []
    for method, interval in (("paired", paired), ("welch", welch)):
        # Welch needs a separate seed range for each scenario, including the baseline.
        samples = {}
        for i, scenario in enumerate(SCENARIOS):
            start = seed if method == "paired" else seed + (i + 1) * runs
            samples[scenario] = run_case(strategy, metric, scenario, runs, horizon, start)
        baseline = samples["no_solar"]
        for scenario in SCENARIOS[1:]:
            sample = samples[scenario]
            (low, high), _ = interval(sample, baseline)
            rows.append({
                "strategy": strategy, "metric": metric, "runs": runs,
                "horizon_days": horizon, "seed": seed, "method": method,
                "scenario": scenario, "mean_pct": sample.mean(),
                "std_pct": sample.std(ddof=1), "no_solar_mean_pct": baseline.mean(),
                "no_solar_std_pct": baseline.std(ddof=1),
                "difference_pp": sample.mean() - baseline.mean(),
                "ci95_low_pp": low, "ci95_high_pp": high,
            })
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--metric", choices=METRICS)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=30, help="Days per run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Optional summary CSV path")
    args = parser.parse_args(argv)
    if args.strategy is None and args.metric is None:
        args.strategy = input("strategy: ").strip()
        args.metric = input("comparison parameter: ").strip()
    elif args.strategy is None or args.metric is None:
        parser.error("Supply --strategy and --metric together")
    try:
        summary = run_experiment(args.strategy, args.metric, args.runs, args.horizon, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{args.strategy}, {args.metric}, runs={args.runs}, days={args.horizon}, seed={args.seed}")
    print("Solar minus no solar, individual 95% intervals in percentage points")
    print(summary[["method", "scenario", "difference_pp", "ci95_low_pp", "ci95_high_pp"]]
          .to_string(index=False))
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
