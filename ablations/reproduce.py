"""Reproduce the invocation and conditional-latency ablations."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import subprocess
import sys

import torch

from ablations import frequency_audit, jointbag, tables
from ablations.cohorts import prepare_cohort
from ablations.without_child import export_no_child, restore_no_child
from reproduce_main import ROOT, MAIN, RUN_PARAMS, jobs, read_dataset, restore_export
import run_necm_converged as runner


HERE = ROOT / "ablations"
NO_CHILD = HERE / "checkpoints" / "NoChild"


def grouped(selected):
    for dataset in dict.fromkeys(job["dataset"] for job in selected):
        yield dataset, [job for job in selected if job["dataset"] == dataset]


def score_full_valtest(data_root, selected, full_root, output, device):
    for dataset, group in grouped(selected):
        train, val, test, registry, _ = read_dataset(data_root, dataset, group[0]["params"])
        vocab = runner.FitVocabulary(train, registry)
        del train
        for job in group:
            seed = job["seed"]
            model, prior, checkpoint = restore_export(
                full_root / f"seed_{seed}" / dataset / "necm_model.pt", device
            )
            if checkpoint["vocab"] != vocab.id_to_token or checkpoint["entries"] != vocab.entries:
                raise ValueError("TRAIN vocabulary differs from FINE checkpoint")
            for name, rows in (("TEST", test), ("VAL", val)):
                scores = runner.predict(rows, model, vocab, prior, device, checkpoint["args"]["batch_size"])
                jointbag.write_csv(output / "FINE" / name / f"seed_{seed}" / f"{dataset}.csv", [
                    {"trace_id": row.trace_id, "entry": row.entry, "y_type": row.y, **score}
                    for row, score in zip(rows, scores, strict=True)
                ])


def duration_row(dataset, seed, method, val_nll, metrics):
    row = dict(dataset=dataset, seed=seed, method=method, normal_val_duration_nll=val_nll)
    for name, key in (("full", "joint_extent_event"), ("duration", "duration_event")):
        item = metrics[key]
        row.update({f"{name}_{metric}": item[metric] for metric in ("auroc", "auprc")})
        row[f"{name}_best_f1"] = item["oracle_f1"]
        row["test_n"] = item["n"]
    return row


def evaluate_no_child(args, selected, output, export_trained=False):
    results = []
    for dataset, group in grouped(selected):
        train, val, test, registry, _ = read_dataset(args.data_root, dataset, group[0]["params"])
        vocab = runner.FitVocabulary(train, registry)
        prior_by_df = {}
        if not export_trained:
            del train, registry
        for job in group:
            seed = job["seed"]
            folder = Path(f"seed_{seed}") / dataset
            target = output / folder
            target.mkdir(parents=True, exist_ok=True)
            if export_trained and not (target / "necm_model.pt").exists():
                df = job["params"]["df"]
                if df not in prior_by_df:
                    prior_by_df[df] = runner.fit_duration_prior(train, vocab, registry, df=df)
                export_no_child(target, dataset, vocab, prior_by_df[df])
            for method, path, restore in (
                ("Full", args.full_root / folder, restore_export),
                ("No child-conditioned duration", args.no_child_root / folder, restore_no_child),
            ):
                model, prior, cp = restore(path / "necm_model.pt", args.device)
                if cp["vocab"] != vocab.id_to_token or cp["entries"] != vocab.entries:
                    raise ValueError(f"{method} {dataset} seed {seed}: checkpoint vocabulary mismatch")
                params = cp["args"]
                val_parts = runner.normal_validate(
                    model, val, vocab, prior, args.device, params["batch_size"],
                    params["time_weight"], params["extent_weight"],
                )
                scores = runner.predict(test, model, vocab, prior, args.device, params["batch_size"])
                disabled = {entry: dict.fromkeys(runner.SCORES, 1e300) for entry in vocab.entries}
                metrics = {r["score"]: {**r, "oracle_f1": r["oracle_best_f1"]}
                           for r in runner.performance(dataset, test, scores, disabled)}
                row = duration_row(dataset, seed, method, val_parts["time"], metrics)
                results.append(row)
                jointbag.write_csv(target / ("FINE_TEST.csv" if method == "Full" else "NoChild_TEST.csv"), [
                    {"trace_id": trace.trace_id, "entry": trace.entry, "y_type": trace.y, **score}
                    for trace, score in zip(test, scores, strict=True)
                ])
    jointbag.write_csv(output / "DURATION_ABLATION_RESULTS.csv", results)
    summary_rows, deltas = [], []
    indicators = ("normal_val_duration_nll", "full_auroc", "full_auprc", "full_best_f1",
                  "duration_auroc", "duration_auprc", "duration_best_f1")
    for dataset, group in grouped(selected):
        for job in group:
            a, b = (row for row in results if row["dataset"] == dataset and row["seed"] == job["seed"])
            deltas.append(dict(dataset=dataset, seed=job["seed"], comparison="Full-minus-no-child",
                               **{key + "_delta": a[key] - b[key] for key in indicators}))
        for method in ("Full", "No child-conditioned duration"):
            matched = [row for row in results if row["dataset"] == dataset and row["method"] == method]
            aggregate = dict(dataset=dataset, method=method, n_seed=len(matched))
            for key in indicators:
                values = [row[key] for row in matched]
                aggregate[key + "_mean"] = statistics.mean(values)
                aggregate[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else ""
            summary_rows.append(aggregate)
    jointbag.write_csv(output / "DURATION_PAIRED_DIFFERENCES.csv", deltas)
    jointbag.write_csv(output / "DURATION_SEED_SUMMARY.csv", summary_rows)


def train_no_child(args, selected):
    def invoke(job, extra=()):
        folder = args.output_dir / f"seed_{job['seed']}"
        cmd = [sys.executable, "-m", "ablations.train_no_child", "--train-only",
               "--data-root", str(args.data_root), "--cohort-root", str(args.cohort_root),
               "--output-dir", str(folder), "--datasets", job["dataset"],
               "--verify-frozen-test", "--device", args.device, *extra]
        for key in RUN_PARAMS:
            cmd.extend(("--" + key.replace("_", "-"), str(job["params"][key])))
        subprocess.run(cmd, cwd=ROOT, check=True)

    for job in selected:
        folder = args.output_dir / f"seed_{job['seed']}" / job["dataset"]
        if not (folder / "TRAINING_SUMMARY.json").exists():
            invoke(job, ("--resume",) if (folder / "necm_trainer_latest.pt").exists() else ())
    args.no_child_root = args.output_dir
    evaluate_no_child(args, selected, args.output_dir, export_trained=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tables", "structural", "prepare", "frequency", "length", "score-fine", "duration-conditions",
                                         "train-joint", "evaluate-joint", "train-no-child", "evaluate-no-child"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cohort-root", type=Path)
    parser.add_argument("--full-root", type=Path, default=MAIN / "checkpoints")
    parser.add_argument("--no-child-root", type=Path, default=NO_CHILD)
    parser.add_argument("--joint-root", type=Path)
    parser.add_argument("--full-score-root", type=Path)
    parser.add_argument("--frequency-root", type=Path)
    parser.add_argument("--dataset", choices=tables.DS)
    parser.add_argument("--seed", type=int, choices=tables.SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.mode in ("tables", "structural") and args.full_score_root is None:
        parser.error("--full-score-root is required (created by score-fine)")
    if args.mode == "tables" and (args.frequency_root is None or args.joint_root is None):
        parser.error("--frequency-root and --joint-root are required (from frequency and evaluate-joint)")
    if args.mode in ("prepare", "score-fine", "train-no-child", "evaluate-no-child") and not args.data_root:
        parser.error("--data-root required")
    if args.mode in ("frequency", "length", "duration-conditions", "train-joint", "evaluate-joint", "train-no-child") and not args.cohort_root:
        parser.error("--cohort-root required (created by prepare)")
    if args.mode in ("score-fine", "duration-conditions", "train-joint", "evaluate-joint", "train-no-child", "evaluate-no-child"):
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable; select --device cpu")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if (args.output_dir.is_relative_to(HERE) or args.output_dir.is_relative_to(MAIN)
            or (args.data_root and args.output_dir.is_relative_to(args.data_root))):
        parser.error("Specify a separate output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = [job for job in jobs() if (args.dataset is None or job["dataset"] == args.dataset)
                and (args.seed is None or job["seed"] == args.seed)]
    if args.mode in ("tables", "structural"):
        def paths(method, dataset, seed):
            if method == "JointBag":
                root = args.joint_root / "EndToEnd" / str(seed) / dataset
                return root / "test_scores.csv", root / "cal_B_scores.csv"
            file = Path(f"seed_{seed}") / f"{dataset}.csv"
            return tuple(args.full_score_root / method / part / file for part in ("TEST", "VAL"))

        datasets = tuple(dict.fromkeys(job["dataset"] for job in selected))
        seeds = tuple(dict.fromkeys(job["seed"] for job in selected))
        if args.mode == "tables":
            tables.summary(args.output_dir, args.frequency_root, paths, datasets, seeds)
        tables.structural(args.output_dir, paths, datasets, seeds)
    elif args.mode == "prepare":
        for dataset, group in grouped(selected):
            prepare_cohort(args.data_root, dataset, group[0]["params"], args.output_dir)
    elif args.mode == "score-fine":
        score_full_valtest(args.data_root, selected, args.full_root, args.output_dir, args.device)
    elif args.mode == "frequency":
        for dataset, _ in grouped(selected):
            frequency_audit.build(dataset, args.cohort_root, args.output_dir)
    elif args.mode == "length":
        tables.gaia_length(args.cohort_root / "GAIA", args.output_dir)
    elif args.mode == "duration-conditions":
        from ablations.duration_conditions import run
        run(args.cohort_root, args.full_root, args.no_child_root, args.output_dir,
            args.dataset or "TrainTicket", args.seed or 2027, args.device)
    elif args.mode == "train-no-child":
        train_no_child(args, selected)
    elif args.mode == "evaluate-no-child":
        evaluate_no_child(args, selected, args.output_dir)
    else:
        splits = ("train", "cal_A") if args.mode == "train-joint" else ("train", "cal_A", "cal_B", "test")
        for dataset, group in grouped(selected):
            registry, cohorts = jointbag.load_compact(args.cohort_root, dataset, splits)
            for job in group:
                inputs = (dataset, job["seed"], registry, cohorts, args.device, args.full_root, args.output_dir)
                if args.mode == "train-joint":
                    jointbag.train_one(*inputs, budget=int(job["matched_epoch_budget"]))
                else:
                    jointbag.evaluate_one(*inputs)
            del cohorts, registry


if __name__ == "__main__":
    main()
