"""Generate manuscript score analyses from the outputs of the ablation workflow."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablations.tables import read, thresholds, write

SEEDS = (2027, 2028, 2029)
MODELS = ("FINE", "JointBag")
COLORS = {"FINE": "#157c82", "JointBag": "#c47b44", "Normal": "#157c82", "Anomalous": "#c47b44"}
LABELS = {"FINE": "FINE", "JointBag": "Complete combinations"}
BRANCHES = {"Call": "call_event", "Full": "joint_extent_event"}
SUPPORT_BINS = ("0", "1–29", "≥30")


def save(figure, output, number):
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"figure_{number}.{suffix}", dpi=250, bbox_inches="tight")
    plt.close(figure)


def index_scores(rows):
    indexed = {row["trace_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate trace identities in score input")
    return indexed


def score_files(args, model, dataset, seed):
    if model == "FINE":
        relative = Path(f"seed_{seed}") / f"{dataset}.csv"
        return tuple(args.full_score_root / model / split / relative for split in ("TEST", "VAL"))
    root = args.joint_root / "EndToEnd" / str(seed) / dataset
    return root / "test_scores.csv", root / "cal_B_scores.csv"


def historical_support(args):
    figure, axes = plt.subplots(1, 3, figsize=(8.5, 2.7), sharey=True, layout="constrained")
    results = []
    for axis, dataset in zip(axes, ("TrainTicket", "GAIA", "AIOps2022"), strict=True):
        rows = read(args.frequency_root / f"combination_{dataset}.csv")
        complete = np.sort([int(row["fit_combination_count"]) for row in rows])
        factors = np.sort([int(row["min_factor_support"]) for row in rows])
        cutoffs = np.unique(np.concatenate((complete, factors, [1, 30, 100000])))
        cutoffs = cutoffs[(cutoffs >= 1) & (cutoffs <= 100000)]
        total = len(rows)
        complete_n = total - np.searchsorted(complete, cutoffs)
        factor_n = total - np.searchsorted(factors, cutoffs)
        percentile = 100 / total
        axis.step(cutoffs, factor_n * percentile, where="post", color=COLORS["FINE"], label="All count factors")
        axis.step(cutoffs, complete_n * percentile, where="post", color=COLORS["JointBag"],
                  linestyle="--", label="Complete combinations")
        axis.fill_between(cutoffs, complete_n * percentile, factor_n * percentile,
                          step="post", alpha=.12, color=COLORS["FINE"])
        i = int(np.searchsorted(cutoffs, 30))
        axis.axvline(30, color="#888888", alpha=.55, linewidth=.8)
        axis.set(xscale="log", xlabel="Required TRAIN observations", title=f"{dataset} (n={total})")
        axis.text(.03, .08, f"+{factor_n[i] - complete_n[i]} at 30", transform=axis.transAxes)
        results.extend(dict(dataset=dataset, n_configurations=total, required_train_count=int(cutoff),
                            complete_n=int(bags), all_factors_n=int(counts))
                       for cutoff, bags, counts in zip(cutoffs, complete_n, factor_n, strict=True))
    axes[0].set_ylabel("Configurations covered (%)")
    axes[-1].legend(fontsize="small", frameon=False)
    write(args.output_dir / "figure_3_support.csv", results)
    save(figure, args.output_dir, 3)


def train_ticket_margins(args):
    dataset = "TrainTicket"
    rows = read(args.frequency_root / f"frequency_{dataset}.csv")
    unseen = [row for row in rows if int(row["y_type"]) == 0 and int(row["min_bag_fit_count"]) == 0]
    if not unseen:
        raise ValueError("No normal TrainTicket traces with an unseen combination")
    results = []
    for seed in SEEDS:
        for model in MODELS:
            test_file, val_file = score_files(args, model, dataset, seed)
            test, val = index_scores(read(test_file)), read(val_file)
            cutoffs = {branch: thresholds(val, key) for branch, key in BRANCHES.items()}
            for row in unseen:
                score = test[row["trace_id"]]
                if score["entry"] != row["entry"] or int(score["y_type"]) != 0:
                    raise ValueError("TEST identity or label differs from the frequency audit")
                support = int(row["min_factor_support"])
                band = SUPPORT_BINS[0 if support == 0 else 1 if support < 30 else 2]
                for branch, key in BRANCHES.items():
                    threshold = cutoffs[branch][row["entry"]]
                    value = float(score[key])
                    if not np.isfinite(value) or not np.isfinite(threshold):
                        raise ValueError("Invalid score or validation threshold")
                    results.append(dict(seed=seed, model=model, branch=branch, trace_id=row["trace_id"],
                                        entry=row["entry"], n_spans=int(row["n_nodes"]), support_band=band,
                                        min_factor_support=support, score=value, threshold=threshold,
                                        margin=value - threshold, alert=int(value > threshold)))
    return results


def false_alarm_rates(args, margins):
    counts, alerts = Counter(), Counter()
    for row in margins:
        key = row["seed"], row["model"], row["branch"], row["support_band"]
        counts[key] += 1
        alerts[key] += row["alert"]
    rows = [dict(seed=seed, model=model, branch=branch, support_band=band,
                 n=counts[seed, model, branch, band], alerts=alerts[seed, model, branch, band])
            for seed in SEEDS for model in MODELS for branch in BRANCHES for band in SUPPORT_BINS]
    write(args.output_dir / "figure_4_false_alarms.csv", rows)
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True, layout="constrained")
    x = np.arange(len(SUPPORT_BINS))
    for axis, branch in zip(axes, BRANCHES, strict=True):
        for model, offset in zip(MODELS, (-.17, .17), strict=True):
            values = []
            for band in SUPPORT_BINS:
                n = sum(counts[seed, model, branch, band] for seed in SEEDS)
                alarm = sum(alerts[seed, model, branch, band] for seed in SEEDS)
                values.append(100 * alarm / n if n else np.nan)
            axis.bar(x + offset, values, width=.31, color=COLORS[model], label=LABELS[model])
        axis.set(xticks=x, xticklabels=SUPPORT_BINS, ylim=(0, 108), xlabel="Minimum factor support", title=branch)
    axes[0].set_ylabel("False-alarm rate (%)")
    axes[-1].legend(fontsize="small", frameon=False)
    save(figure, args.output_dir, 4)


def decision_margins(args, margins):
    supported = [row for row in margins if row["min_factor_support"] >= 30]
    write(args.output_dir / "figure_5_margins.csv", supported)
    spans = sorted({row["n_spans"] for row in supported})
    group_count = Counter(row["n_spans"] for row in supported
                          if row["model"] == "FINE" and row["seed"] == SEEDS[0] and row["branch"] == "Call")
    figure, axes = plt.subplots(1, 2, figsize=(8.1, 3.4), sharey=True, layout="constrained")
    random = np.random.default_rng(20261114)
    for axis, branch in zip(axes, BRANCHES, strict=True):
        for model, offset in zip(MODELS, (-.17, .17), strict=True):
            points = [[row["margin"] for row in supported if row["branch"] == branch and
                       row["model"] == model and row["n_spans"] == length] for length in spans]
            positions = np.arange(len(spans)) + offset
            boxes = axis.boxplot(points, positions=positions, widths=.23, showfliers=False, whis=(5, 95),
                                 patch_artist=True, manage_ticks=False)
            for box in boxes["boxes"]:
                box.set_facecolor(COLORS[model])
                box.set_alpha(.25)
            for pos, values in zip(positions, points, strict=True):
                scatter = axis.scatter(pos + random.uniform(-.05, .05, len(values)), values,
                                       s=10, alpha=.5, linewidths=0, color=COLORS[model])
                axis.annotate(f"{sum(v > 0 for v in values)}/{len(values)}", (pos, 1),
                              xycoords=("data", "axes fraction"), ha="center",
                              color=COLORS[model], fontsize="x-small", xytext=(0, -9), textcoords="offset points")
            scatter.set_label(LABELS[model])
        axis.axhline(0, color="#555555", linestyle="--", linewidth=.8)
        axis.margins(x=.13, y=.18)
        axis.set(xticks=range(len(spans)), xticklabels=[f"{n}\n(n={group_count[n]})" for n in spans],
                 xlabel="Trace length (spans)", title=f"{branch} decision margin")
    axes[0].set_ylabel("Score minus normal VAL threshold")
    axes[-1].legend(frameon=False, fontsize="small", loc="lower right")
    save(figure, args.output_dir, 5)


def positive_histograms(args):
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 5.1), layout="constrained")
    results = []
    for index, dataset in enumerate(("TrainTicket", "AIOps2022")):
        scores = read(score_files(args, "FINE", dataset, 2027)[0])
        normal = np.array([int(row["y_type"]) == 0 for row in scores])
        for column, (branch, key) in enumerate((("Duration", "duration_event"), ("Full", "joint_extent_event"))):
            axis = axes[index, column]
            values = np.array([float(row[key]) for row in scores])
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{dataset}/{branch}: expected nonnegative finite scores")
            maximum = max(20, np.ceil(float(values.max())))
            edges = np.linspace(0, np.log1p(maximum), 18)
            width = np.diff(edges)
            center = (edges[:-1] + edges[1:]) / 2
            zero_rates = []
            for label, mask, offset in (("Normal", normal, -.23), ("Anomalous", ~normal, .23)):
                group = values[mask]
                positive = group[group > 0]
                if not len(positive):
                    raise ValueError(f"{dataset}/{branch}/{label}: no positive scores")
                zero_fraction = float(np.mean(group == 0))
                zero_rates.append(zero_fraction)
                histogram, _ = np.histogram(np.log1p(positive), edges)
                share = histogram / len(positive)
                axis.bar(center + offset * width, 100 * share, width=.43 * width, label=label, color=COLORS[label])
                results.extend(dict(dataset=dataset, seed=2027, branch=branch, label=label, bin_index=i,
                                    log_start=float(edges[i]), log_end=float(edges[i + 1]),
                                    share_positive=float(value), zero_rate=zero_fraction,
                                    n_total=len(group), n_positive=len(positive)) for i, value in enumerate(share))
            ticks = [0, 1, 3, 7, 15, 20]
            axis.set(title=f"{dataset} / {branch}\nZero scores: normal {zero_rates[0]:.1%}, anomalous {zero_rates[1]:.1%}",
                     xlim=(0, float(edges[-1])), xticks=np.log1p(ticks), xticklabels=ticks)
            if column == 0:
                axis.set_ylabel("Share of positive scores (%)")
            if index == 1:
                axis.set_xlabel("Trace anomaly score (log1p scale)")
    axes[0, 0].legend(frameon=False)
    write(args.output_dir / "figure_6_histograms.csv", results)
    save(figure, args.output_dir, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-root", type=Path)
    parser.add_argument("--full-score-root", type=Path)
    parser.add_argument("--joint-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figures", type=int, choices=(3, 4, 5, 6), nargs="+", default=(3, 4, 5, 6))
    args = parser.parse_args()
    requested = set(args.figures)
    if requested & {3, 4, 5} and args.frequency_root is None:
        parser.error("--frequency-root is required for figures 3, 4, or 5")
    if requested & {4, 5, 6} and args.full_score_root is None:
        parser.error("--full-score-root is required for figures 4, 5, or 6")
    if requested & {4, 5} and args.joint_root is None:
        parser.error("--joint-root is required for figures 4 or 5")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if 3 in requested:
        historical_support(args)
    if requested & {4, 5}:
        margins = train_ticket_margins(args)
        if 4 in requested:
            false_alarm_rates(args, margins)
        if 5 in requested:
            decision_margins(args, margins)
    if 6 in requested:
        positive_histograms(args)


if __name__ == "__main__":
    main()
