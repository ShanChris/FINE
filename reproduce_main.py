"""Reproduce the FINE-only main table from raw TADBench files."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import torch

import run_necm_converged as runner
from fine_protocol import DurationEB
from frozen_protocol import verify_frozen_splits
from train_repartition import partition
from tadexp.io import dataset_selection_manifest, iter_dataset_traces


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main"
SEEDS = (2027, 2028, 2029)
METRICS = ("auroc", "auprc", "oracle_f1")
SPLIT_PARAMS = ("history_fraction", "cal_fraction", "min_entry_normal", "max_history_per_entry")
RUN_PARAMS = (
    *SPLIT_PARAMS, "epochs", "patience", "min_epochs", "min_delta", "select_by", "scheduler",
    "checkpoint_every", "batch_size", "hidden", "embedding", "lr", "weight_decay", "time_weight",
    "extent_weight", "df", "fpr", "seed", "log_every",
)


def jobs():
    return json.loads((MAIN / "REPRODUCTION_CONFIGS.json").read_text(encoding="utf8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read_dataset(data_root, dataset, params):
    """Return the actual ordered TRAIN, VAL and TEST inputs and raw identity registry."""
    registry = runner.IdentityRegistry()
    rows = []
    for trace in iter_dataset_traces(data_root, dataset, progress=runner.log):
        row = runner.compact_raw_trace(trace, dataset, registry)
        if row is None:
            raise ValueError(f"{dataset}: malformed trace {trace.trace_id}")
        rows.append(row)
    train, val, test, split_meta = partition(rows, *(params[k] for k in SPLIT_PARAMS[:3]))
    train = runner.cap_fit_history(train, params["max_history_per_entry"])
    verify_frozen_splits(dataset, train, val, test)
    return train, val, test, registry, split_meta


def export_rows(path, rows, registry):
    with gzip.open(path, "wt", encoding="utf8", newline="\n", compresslevel=6) as file:
        for row in rows:
            record = {
                "trace_id": row.trace_id, "entry": row.entry, "time": row.time, "y_type": row.y,
                "operations": [registry.tokens[index] for index in row.labels],
                "parents": row.parents.tolist(), "depths": row.depths.tolist(),
                "durations_log1p": [float(d) if np.isfinite(d) else None for d in row.durations],
            }
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def prepare(args, selected):
    for dataset in dict.fromkeys(job["dataset"] for job in selected):
        config = next(job["params"] for job in selected if job["dataset"] == dataset)
        train, val, test, registry, split_meta = read_dataset(args.data_root, dataset, config)
        folder = args.output_dir / dataset
        folder.mkdir()
        splits = dict(TRAIN=train, VAL=val, TEST=test)
        for name, rows in splits.items():
            export_rows(folder / (name + ".jsonl.gz"), rows, registry)
        write_json(folder / "split_manifest.json", {
            "dataset": dataset,
            "loader": dataset_selection_manifest(args.data_root, dataset),
            "params": {name: config[name] for name in SPLIT_PARAMS},
            "split_counts": {name: len(rows) for name, rows in splits.items()},
            "entries": split_meta,
            "test_cohort_verified": True,
        })
        del train, val, test, registry, splits, rows


def restore_export(checkpoint_path, device, model_class=runner.ExecutionContinuationNet):
    """Load finalized evaluation weights and TRAIN-only priors, with no optimizer."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["args"]
    state = checkpoint["state_dict"]
    model = model_class(
        len(checkpoint["vocab"]), len(checkpoint["entries"]),
        state["count_prior"], state["continue_prior"],
        hidden=config["hidden"], emb_dim=config["embedding"], df=config["df"],
        extent_prior=state["extent_prior"], extent_cap=checkpoint["extent_cap"],
    )
    model.load_state_dict(state)
    model = model.to(device).eval()
    source = checkpoint["duration_eb"]
    prior = DurationEB(shrink=source["shrink"], floor_log=source["floor"], df=source["df"])
    for key, count, total, squares in source["moments"]:
        moment = prior.stats[tuple(key)]
        moment.n, moment.s, moment.q = count, total, squares
    prior.nspans = prior.stats[("G",)].n
    return model, prior, checkpoint


def evaluate(args, selected):
    for dataset in dict.fromkeys(job["dataset"] for job in selected):
        dataset_jobs = [job for job in selected if job["dataset"] == dataset]
        split_config = dataset_jobs[0]["params"]
        if any(job["params"][key] != split_config[key] for job in dataset_jobs for key in SPLIT_PARAMS):
            raise ValueError(f"{dataset}: selected checkpoints disagree on split parameters")
        train, val, test, registry, _ = read_dataset(args.data_root, dataset, split_config)
        vocab = runner.FitVocabulary(train, registry)
        del train, val
        for job in dataset_jobs:
            folder = Path(f"seed_{job['seed']}") / dataset
            source = MAIN / "checkpoints" / folder / "necm_model.pt"
            destination = args.output_dir / folder
            model, prior, checkpoint = restore_export(source, args.device)
            if checkpoint["args"]["datasets"] != [dataset]:
                raise ValueError(f"{folder}: unexpected checkpoint dataset")
            if checkpoint["vocab"] != vocab.id_to_token or checkpoint["entries"] != vocab.entries:
                raise ValueError(f"{folder}: checkpoint vocabulary differs from TRAIN data")
            for name in RUN_PARAMS:
                if checkpoint["args"][name] != job["params"][name]:
                    raise ValueError(f"{folder}: checkpoint config differs for {name}")
            runner.log(f"{dataset} seed {job['seed']}: scoring {len(test):,} TEST traces on {args.device}")
            scores = runner.predict(test, model, vocab, prior, args.device, job["params"]["batch_size"])
            # The official TEST metrics use no fitted decision threshold.
            dummy = {entry: dict.fromkeys(runner.SCORES, 1e300) for entry in vocab.entries}
            metrics = runner.performance(dataset, test, scores, dummy)
            runner.write_csv(destination / "VALID_METRICS.csv", [
                {**{k: line[k] for k in ("dataset", "score", "n", "normal_n", "anomaly_n", "auroc", "auprc")},
                 "oracle_f1": line["oracle_best_f1"],
                 **{k: line[k] for k in ("n_latency", "n_structure", "n_both")}}
                for line in metrics
            ])
            runner.write_csv(destination / "necm_trace_scores.csv", [
                {"trace_id": row.trace_id, "entry": row.entry, "time": row.time,
                 "y_type": row.y, "n_nodes": len(row.labels), **score}
                for row, score in zip(test, scores, strict=True)
            ])
            write_json(destination / "evaluation_manifest.json", {
                "dataset": dataset, "seed": job["seed"], "device": args.device,
                "checkpoint": str(source.relative_to(ROOT)), "test_count": len(test),
                "test_cohort_verified": True, "optimizer_or_prior_fit": False,
            })
        del test, registry, vocab


def run_training(args, selected):
    def invoke(job, script, mode, extra=()):
        cmd = [
            sys.executable, "-u", str(ROOT / script), "--datasets", job["dataset"],
            "--data-root", str(args.data_root), "--output-dir", str(args.output_dir / f"seed_{job['seed']}"),
            "--verify-frozen-test", "--device", args.device, mode, *extra,
        ]
        for name in RUN_PARAMS:
            cmd.extend(("--" + name.replace("_", "-"), str(job["params"][name])))
        subprocess.run(cmd, check=True, cwd=ROOT)

    # Select each checkpoint solely by normal validation loss before scoring TEST.
    for job in selected:
        folder = args.output_dir / f"seed_{job['seed']}" / job["dataset"]
        if (folder / "TRAINING_SUMMARY.json").is_file():
            if not (folder / "necm_trainer_latest.pt").is_file():
                raise FileNotFoundError(f"Missing finalized trainer checkpoint: {folder}")
            continue
        checkpoint_path = folder / "necm_trainer_latest.pt"
        if checkpoint_path.is_file():
            extra = ("--resume",)
        else:
            extra = ()
        invoke(job, "train_repartition.py", "--train-only", extra)
    for job in selected:
        folder = args.output_dir / f"seed_{job['seed']}" / job["dataset"]
        if (folder / "VALID_METRICS.csv").is_file():
            continue
        invoke(job, "score_repartition.py", "--evaluate-only", ("--save-checkpoint",))


def summarize(args, selected):
    rows = []
    for job in selected:
        dataset, seed = job["dataset"], job["seed"]
        path = args.output_dir / f"seed_{seed}" / dataset / "VALID_METRICS.csv"
        metrics = next(row for row in read_csv(path) if row["score"] == "joint_extent_event")
        rows.append({"dataset": dataset, "seed": seed, "test_n": int(metrics["n"]),
                     **{key: float(metrics[key]) for key in METRICS}})
    runner.write_csv(args.output_dir / "RESULTS_BY_SEED.csv", rows)
    summary = []
    for dataset in dict.fromkeys(row["dataset"] for row in rows):
        subset = [row for row in rows if row["dataset"] == dataset]
        result = {"dataset": dataset, "n_seed": len(subset), "test_n": subset[0]["test_n"]}
        for key in METRICS:
            values = [row[key] for row in subset]
            result[key + "_mean"] = statistics.mean(values)
            result[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(result)
    runner.write_csv(args.output_dir / "SEED_SUMMARY.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=runner.DATASETS, default=runner.DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    args = parser.parse_args()
    args.data_root = args.data_root.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(MAIN) or MAIN.is_relative_to(args.output_dir):
        parser.error("Use a separate output directory, outside the bundled configurations and weights")
    if args.device == "auto" or (args.device is None and args.mode == "evaluate"):
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode == "train" and args.device is None:
        args.device = "cuda"
    if args.mode != "prepare" and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA environment or explicitly run on CPU.")
    selected = [job for job in jobs() if job["dataset"] in args.datasets and job["seed"] in args.seeds]
    args.output_dir.mkdir(parents=True, exist_ok=args.mode == "train")
    if args.mode == "prepare":
        prepare(args, selected)
        return
    if args.mode == "train":
        invocation = {"data_root": str(args.data_root), "device": args.device,
                      "jobs": [(job["dataset"], job["seed"]) for job in selected]}
        invocation = json.loads(json.dumps(invocation))
        manifest = args.output_dir / "TRAIN_INVOCATION.json"
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf8")) != invocation:
                parser.error("Existing training output uses a different data root, device, or job set")
        else:
            if any(args.output_dir.iterdir()):
                parser.error("Use a new training output directory")
            write_json(manifest, invocation)
        run_training(args, selected)
    else:
        evaluate(args, selected)
    summarize(args, selected)


if __name__ == "__main__":
    main()
