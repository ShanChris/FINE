"""Regenerate the paper's validation-span and selected TEST-trace analyses."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
import torch

import necm_execution as core
import run_necm_converged as runner
from ablations.jointbag import as_trace, jl, vocabulary_for_checkpoint
from ablations.without_child import NoChildNet
from reproduce_main import MAIN, SEEDS, jobs, read_dataset, restore_export
from tadexp.io import iter_dataset_traces
from tadexp.joint_protocol import metainfo
from tadexp.schema import normalize_parent


PAPER_TRACE_IDS = {
    "GAIA": ("1000cea438620b94",),
    "TrainTicket": (
        "01fd603d1ec44ce38656f5aaceabb325.38.16458784557770031",
        "3da181de393843ec9bfdd7dd14c2c0e5.36.16450836177410021",
    ),
    "AIOps2022": ("01b0c982a853769273bcf504187c8efc",),
}
LATENCY_DATASET = "TrainTicket"
LATENCY_SEED = 2027
LATENCY_ENTRY = "ts-travel-plan-service/POST:/api/v1/travelplanservice/travelPlan/quickest"
LATENCY_OPERATION = "ts-travel2-service/POST:/api/v1/travel2service/trips/left"
ROUTE = "ts-route-service/GET:/api/v1/routeservice/routes/{routeId}"
TICKET = "ts-ticketinfo-service/GET:/api/v1/ticketinfoservice/ticketinfo/{name}"
LATENCY_GROUPS = {
    "A": {ROUTE: 5, TICKET: 2},
    "B": {
        ROUTE: 5,
        TICKET: 7,
        "ts-order-other-service/GET:/api/v1/orderOtherService/orderOther/{travelDate}/{trainNumber}": 1,
        "ts-seat-service/POST:/api/v1/seatservice/seats/left_tickets": 2,
        "ts-ticketinfo-service/POST:/api/v1/ticketinfoservice/ticketinfo": 1,
        "ts-train-service/GET:/api/v1/trainservice/trains/{id}": 1,
    },
}
PAPER_SCORES = ("call_event", "subtree_event", "call_extent_event", "duration_event", "joint_extent_event")


def parameters(dataset, seed):
    return next(j["params"] for j in jobs() if j["dataset"] == dataset and j["seed"] == seed)


def model_path(root, dataset, seed):
    return root / f"seed_{seed}" / dataset / "necm_model.pt"


def trace_edges(trace, registry):
    nodes = [registry.tokens[int(label)] for label in trace.labels]
    return " | ".join(f"{'<ROOT>' if parent < 0 else nodes[parent]} -> {node}"
                      for node, parent in zip(nodes, trace.parents, strict=True))


def trace_cases(data_root, fine_root, device, output):
    records = []
    for dataset, ids in PAPER_TRACE_IDS.items():
        train, val, test, registry, _ = read_dataset(data_root, dataset, parameters(dataset, SEEDS[0]))
        vocabulary = core.FitVocabulary(train, registry)
        del train
        selected = {trace.trace_id: trace for trace in test if trace.trace_id in ids}
        del test
        if set(selected) != set(ids):
            raise ValueError(f"{dataset}: a paper case is missing from the official TEST split")
        subset = [selected[key] for key in ids]
        for seed in SEEDS:
            model, prior, checkpoint = restore_export(model_path(fine_root, dataset, seed), device)
            if checkpoint["vocab"] != vocabulary.id_to_token or checkpoint["entries"] != vocabulary.entries:
                raise ValueError(f"{dataset} seed {seed}: checkpoint does not match the TRAIN vocabulary")
            batch_size = checkpoint["args"]["batch_size"]
            # Thresholds come from all original normal VAL traces of the test cases' entries.
            entries = {trace.entry for trace in subset}
            validation = [trace for trace in val if trace.entry in entries]
            normal_scores = runner.predict(validation, model, vocabulary, prior, device, batch_size)
            by_entry = defaultdict(list)
            for trace, score in zip(validation, normal_scores, strict=True):
                by_entry[trace.entry].append(score["joint_extent_event"])
            scores = runner.predict(subset, model, vocabulary, prior, device, batch_size)
            for trace, score in zip(subset, scores, strict=True):
                threshold = float(np.quantile(by_entry[trace.entry], 0.95, method="higher"))
                records.append(dict(
                    dataset=dataset, seed=seed, trace_id=trace.trace_id, entry=trace.entry,
                    y_type=trace.y, span_count=len(trace.labels), threshold=threshold,
                    alert=score["joint_extent_event"] > threshold, tree_edges=trace_edges(trace, registry),
                    **{key: score[key] for key in PAPER_SCORES},
                ))
            del model, prior, checkpoint
        del val, registry, vocabulary, selected, subset
    runner.write_csv(output / "TRACE_CASES.csv", records)


def validation_traces(data_root, cohort_root):
    if cohort_root is not None:
        path = cohort_root / LATENCY_DATASET / "cal_A.jsonl"
        for row in jl(path):
            if row["entry"] == LATENCY_ENTRY:
                yield as_trace(row)
        return
    train, val, test, registry, _ = read_dataset(
        data_root, LATENCY_DATASET, parameters(LATENCY_DATASET, LATENCY_SEED),
    )
    ids = {trace.trace_id for trace in val if trace.entry == LATENCY_ENTRY}
    del train, val, test, registry
    for trace in iter_dataset_traces(data_root, LATENCY_DATASET, progress=runner.log):
        if trace.trace_id in ids:
            ids.remove(trace.trace_id)
            yield trace
    if ids:
        raise ValueError("Could not recover every selected VAL trace from the source archive")


def ordered_spans(trace):
    """Use the same breadth-first order as compact_raw_trace."""
    known = {span.span_id for span in trace.spans}
    children = defaultdict(list)
    roots = []
    for span in trace.spans:
        parent = normalize_parent(span.parent_span_id)
        if parent in known:
            children[parent].append(span)
        else:
            roots.append(span)
    pending = deque(roots)
    spans = []
    while pending:
        span = pending.popleft()
        spans.append(span)
        pending.extend(children[span.span_id])
    return spans


def select_latency_examples(raw_traces, checkpoint):
    candidate_groups = {tuple(sorted(counts.items())): name for name, counts in LATENCY_GROUPS.items()}
    known_labels = set(checkpoint["vocab"])
    registry = core.IdentityRegistry()
    selected = []
    for raw in raw_traces:
        if not any(span.op_label == LATENCY_OPERATION for span in raw.spans):
            continue
        meta = metainfo(raw, LATENCY_DATASET)
        if meta is None or meta.y_type != 0 or meta.entry != LATENCY_ENTRY:
            raise ValueError(f"{raw.trace_id}: not a normal VAL trace in the paper's request entry")
        trace = core.compact_raw_trace(raw, LATENCY_DATASET, registry)
        if trace is None:
            raise ValueError(f"{raw.trace_id}: malformed source trace")
        spans = ordered_spans(raw)
        model_labels = [span.op_label if span.op_label in known_labels else core.UNK_LABEL for span in spans]
        counts = defaultdict(Counter)
        for index, parent in enumerate(trace.parents):
            if parent >= 0:
                counts[int(parent)][model_labels[index]] += 1
        examples = []
        for index, span in enumerate(spans):
            group = candidate_groups.get(tuple(sorted(counts[index].items())))
            if span.op_label == LATENCY_OPERATION and group and np.isfinite(trace.durations[index]):
                examples.append((index, span.span_id, group, float(span.duration)))
        if examples:
            selected.append((trace, examples))
    if {name for _, examples in selected for _, _, name, _ in examples} != set(LATENCY_GROUPS):
        raise ValueError("Could not reconstruct both validation span groups")
    return selected, registry


@torch.no_grad()
def score_latency_examples(selected, registry, model, prior, checkpoint, device, model_name):
    vocabulary = vocabulary_for_checkpoint(checkpoint, registry)
    parts = []
    for group in runner.batches(selected, checkpoint["args"]["batch_size"]):
        packed = core.make_batch([trace for trace, _ in group], vocabulary, prior, device)
        _, _, _, mean, scale = model(packed)
        nll = core.duration_nll(packed.durations, mean, scale, nu=model.df)
        log_latencies, locations, scales, nlls = (column.cpu().numpy() for column in
                                                 (packed.durations, mean, scale, nll))
        for (trace, examples), (start, _) in zip(group, packed.trace_slices, strict=True):
            for index, span_id, condition, duration in examples:
                slot = start + index
                parts.append(dict(
                    trace_id=trace.trace_id, span_id=span_id, group=condition, model=model_name,
                    raw_duration=duration, log_duration=float(log_latencies[slot]),
                    mu=float(locations[slot]), scale=float(scales[slot]), df=float(model.df),
                    nll=float(nlls[slot]),
                ))
    return parts


def summarize_latency(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["group"], row["model"]].append(row)
    summaries = []
    for (group, model), rows in sorted(groups.items()):
        location = float(np.mean([row["mu"] for row in rows]))
        summaries.append(dict(
            group=group, model=model, span_count=len(rows),
            observed_median=float(np.median([row["raw_duration"] for row in rows])),
            mean_log_location=location, predicted_location=float(np.expm1(location)),
            mean_nll=float(np.mean([row["nll"] for row in rows])),
        ))
    return groups, summaries


def draw_latency(groups, summaries, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"FINE": "#15838b", "No child-call input": "#c27b45"}
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.35), sharex=True, sharey=True)
    grid = np.linspace(np.log1p(3), np.log1p(650), 800)
    for group, ax in zip(LATENCY_GROUPS, axes, strict=True):
        observed = [row["log_duration"] for row in groups[group, "FINE"]]
        edges = np.linspace(0, np.log1p(650), 49)
        ax.hist(observed, bins=edges, density=True, alpha=.5, color="#81888d", label="Observed")
        ax.plot(observed, np.zeros(len(observed)), "|", color="#333", alpha=.35)
        for model, color in colors.items():
            rows = groups[group, model]
            loc = np.array([row["mu"] for row in rows])
            scale = np.array([row["scale"] for row in rows])
            df = np.array([row["df"] for row in rows])
            density = student_t.pdf(grid[:, None], df=df, loc=loc, scale=scale).mean(axis=1)
            ax.plot(grid, density, color=color, label=model)
        ticks = [5, 10, 20, 50, 100, 200, 500]
        ax.set_xticks(np.log1p(ticks), [str(value) for value in ticks])
        ax.set(xlim=(grid[0], grid[-1]), title=f"Group {group} (n={len(observed)})",
               xlabel="Recorded latency (log1p scale)")
    axes[0].set_ylabel("Density in log1p latency space")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "figure7.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    index = {(row["group"], row["model"]): row for row in summaries}
    positions = np.arange(len(LATENCY_GROUPS))
    for ax, metric, title in zip(axes, ("predicted_location", "mean_nll"),
                                 ("Predicted location", "Mean negative log likelihood"), strict=True):
        for offset, (model, color) in enumerate(colors.items()):
            heights = [index[group, model][metric] for group in LATENCY_GROUPS]
            bars = ax.bar(positions + (offset - .5) * .38, heights, width=.35, color=color, label=model)
            ax.bar_label(bars, fmt="%.2f" if metric == "mean_nll" else "%.1f", padding=2)
        ax.set_xticks(positions, LATENCY_GROUPS)
        ax.set_title(title)
        ax.margins(y=.18)
    axes[0].set_ylabel("Latency (source units)")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "figure8.pdf")
    plt.close(fig)


def latency_examples(args):
    fine, fine_prior, fine_checkpoint = restore_export(
        model_path(args.fine_root, LATENCY_DATASET, LATENCY_SEED), args.device,
    )
    no_child, no_child_prior, no_child_checkpoint = restore_export(
        model_path(args.no_child_root, LATENCY_DATASET, LATENCY_SEED), args.device, model_class=NoChildNet,
    )
    if any(fine_checkpoint[field] != no_child_checkpoint[field] for field in ("vocab", "entries")):
        raise ValueError("The two checkpoints use different TRAIN vocabularies")
    selected, registry = select_latency_examples(validation_traces(args.data_root, args.cohort_root), fine_checkpoint)
    records = score_latency_examples(selected, registry, fine, fine_prior, fine_checkpoint, args.device, "FINE")
    records.extend(score_latency_examples(
        selected, registry, no_child, no_child_prior, no_child_checkpoint, args.device, "No child-call input",
    ))
    groups, summaries = summarize_latency(records)
    runner.write_csv(args.output_dir / "SPAN_PREDICTIONS.csv", records)
    runner.write_csv(args.output_dir / "LATENCY_GROUPS.csv", summaries)
    if args.figures:
        draw_latency(groups, summaries, args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cases", "latency"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cohort-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fine-root", type=Path, default=MAIN / "checkpoints")
    parser.add_argument("--no-child-root", type=Path,
                        default=MAIN.parent / "ablations" / "checkpoints" / "NoChild")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    if args.mode == "cases" and args.data_root is None:
        parser.error("--data-root is required for cases")
    if args.mode == "latency" and (args.data_root is None) == (args.cohort_root is None):
        parser.error("Specify exactly one of --data-root and --cohort-root for latency")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; select --device cpu")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.mode == "cases":
        trace_cases(args.data_root, args.fine_root, args.device, args.output_dir)
    else:
        latency_examples(args)


if __name__ == "__main__":
    main()
