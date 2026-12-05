"""Reproduce the main probability and warning comparisons from frozen predictions."""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (7, 8, 9)


def forecast(panel, selected, cohort):
    names, first = np.unique(panel["family"], return_index=True)
    folds = panel["fold"][first]
    losses = np.stack([(panel[arm].astype(float) - panel["label"]) ** 2
                       for arm in ("current", "history")])
    scores = np.full((len(names), 2), np.nan)
    for index, family in enumerate(names):
        rows = selected & (panel["family"] == family)
        if rows.any():
            scores[index] = losses[:, :, rows].mean(axis=(1, 2))
    used = np.isfinite(scores[:, 0])
    # The original development analysis resampled the full panel, then took the subset.
    # The fresh pilot conditioned its bootstrap on families contributing slow forecasts.
    pool = used if cohort == "fresh" else np.ones(len(names), dtype=bool)
    rng = np.random.default_rng(188 if cohort == "fresh" else 155)
    sums = np.zeros(10000)
    counts = np.zeros(10000)
    delta = scores[:, 0] - scores[:, 1]
    for fold in np.unique(folds[pool]):
        eligible = np.flatnonzero(pool & (folds == fold))
        draws = rng.choice(eligible, (len(sums), len(eligible)), replace=True)
        sums += np.nansum(delta[draws], axis=1)
        counts += used[draws].sum(axis=1)
    valid = counts > 0
    lo, hi = np.quantile(sums[valid] / counts[valid], [.025, .975])
    current, history = scores[used].mean(axis=0)
    print(f"{cohort:12} {selected.sum():4} windows / {used.sum():3} families"
          f"   Current {current:.5f}   History {history:.5f}"
          f"   gain {current-history:+.5f}  [{lo:+.5f}, {hi:+.5f}]")


def warning_rates(panel, episodes, cutoffs, arm):
    alerts = []
    for seed_index, seed in enumerate(SEEDS):
        limits = np.array([cutoffs[arm][str(seed)][str(f)] for f in panel["fold"]], dtype=float)
        crosses = ((1 - panel[arm][seed_index].astype(float) > limits) & (panel["time"] <= 12))
        first = np.full(len(episodes), np.inf)
        np.minimum.at(first, panel["attempt"][crosses], panel["time"][crosses])
        alerts.append(first)
    first = np.array(alerts)
    rates = []
    for scope in ("failure", "slow_success"):
        selected = episodes["success"] == 0 if scope == "failure" else episodes["slow_success"] == 1
        outcomes = episodes["end_time_s"] - first >= 2 if scope == "failure" else np.isfinite(first)
        means = []
        for family in np.unique(episodes["family"][selected]):
            mask = selected & (episodes["family"] == family)
            values = outcomes[:, mask]
            means.append(values.mean() if scope == "failure" else values.any(axis=1).mean())
        rates.append(np.mean(means))
    return rates


def main():
    base = DATA / "screw_leg"
    cutoffs = json.loads((base / "cutoffs.json").read_text())
    for cohort in ("development", "fresh"):
        episodes = np.genfromtxt(base / f"{cohort}_attempts.csv", names=True, delimiter=",")
        assert np.array_equal(episodes["attempt"], np.arange(len(episodes)))
        with np.load(base / f"{cohort}.npz", allow_pickle=False) as panel:
            forecast(panel, panel["slow"], cohort)
            if cohort == "development":
                forecast(panel, np.ones(len(panel["time"]), dtype=bool), cohort)
            for arm in ("current", "history"):
                recall, false_warning = warning_rates(panel, episodes, cutoffs, arm)
                print(f"  {arm:7} timely recall {100*recall:.2f}%"
                      f"   slow-success family false warnings {100*false_warning:.2f}%")
    with (DATA / "pusht" / "episode_errors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    print(f"PushT · {len(rows)} episodes")
    for key in ("time_prior", "current_geometry", "history_geometry", "current_action", "history_action"):
        print(f"  {key:17} {np.mean([float(row[key]) for row in rows]):.5f}")


if __name__ == "__main__":
    main()
