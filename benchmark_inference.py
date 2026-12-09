"""Measure frozen FINE inference on the complete TEST cohorts."""
from __future__ import annotations

import argparse
import platform
import statistics
from pathlib import Path
from time import perf_counter

import torch

import run_necm_converged as runner
from reproduce_main import MAIN, ROOT, RUN_PARAMS, SEEDS, jobs, read_dataset, restore_export, write_json


SCOPES = {
    "score": {
        "includes": "Batch construction, device transfer, neural prediction, event tails, and trace score fusion.",
        "wall_time": "One synchronized wall-clock interval for the official predict call over all TEST traces.",
    },
    "forward": {
        "includes": "Neural prediction (including extent) on already prepared device batches.",
        "wall_time": "Sum of synchronized wall-clock intervals, one per batch.",
    },
}


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def elapsed_inference(traces, model, vocab, prior, device, batch_size, scope, warmup_batches):
    """Use each TEST trace exactly once in the measured pass."""
    model.eval()
    for start in range(0, min(len(traces), warmup_batches * batch_size), batch_size):
        batch = runner.make_batch(traces[start:start + batch_size], vocab, prior, device)
        if scope == "score":
            runner.score_batch(model, batch)
        else:
            model(batch, return_extent=True)
    synchronize(device)

    if scope == "score":
        started = perf_counter()
        scores = runner.predict(traces, model, vocab, prior, device, batch_size)
        synchronize(device)
        elapsed = perf_counter() - started
        if len(scores) != len(traces):
            raise RuntimeError("Scoring did not cover the full TEST cohort")
        return elapsed

    elapsed = 0.0
    for rows in runner.batches(traces, batch_size):
        batch = runner.make_batch(rows, vocab, prior, device)
        synchronize(device)
        started = perf_counter()
        model(batch, return_extent=True)
        synchronize(device)
        elapsed += perf_counter() - started
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=runner.DATASETS, default=runner.DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--scope", choices=SCOPES, default="score")
    parser.add_argument("--warmup-batches", type=int, default=10)
    args = parser.parse_args()
    if args.warmup_batches < 0:
        parser.error("--warmup-batches must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select --device cpu to time CPU inference.")
    data_root = args.data_root.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    selected = [job for job in jobs() if job["dataset"] in args.datasets and job["seed"] in args.seeds]
    rows, summaries = [], []
    for dataset in dict.fromkeys(job["dataset"] for job in selected):
        group = [job for job in selected if job["dataset"] == dataset]
        train, val, test, registry, _ = read_dataset(data_root, dataset, group[0]["params"])
        vocab = runner.FitVocabulary(train, registry)
        del train, val, registry
        subset = []
        for job in group:
            seed = job["seed"]
            source = MAIN / "checkpoints" / f"seed_{seed}" / dataset / "necm_model.pt"
            model, prior, saved = restore_export(source, args.device)
            config = saved["args"]
            if config["datasets"] != [dataset] or any(config[k] != job["params"][k] for k in RUN_PARAMS):
                raise ValueError(f"{source}: checkpoint configuration mismatch")
            if saved["vocab"] != vocab.id_to_token or saved["entries"] != vocab.entries:
                raise ValueError(f"{source}: checkpoint vocabulary does not match TRAIN")
            batch_size = config["batch_size"]
            runner.log(f"{dataset} seed {seed}: timing {len(test):,} TEST traces, scope={args.scope}")
            elapsed = elapsed_inference(
                test, model, vocab, prior, args.device, batch_size, args.scope, args.warmup_batches
            )
            subset.append(dict(
                dataset=dataset, seed=seed, scope=args.scope, device=args.device,
                test_n=len(test), batch_size=batch_size, wall_seconds=elapsed,
                ms_per_trace=1000 * elapsed / len(test),
                checkpoint=str(source.relative_to(ROOT)),
            ))
            del model, prior, saved
        rows.extend(subset)
        durations = [row["wall_seconds"] for row in subset]
        summaries.append(dict(
            dataset=dataset, scope=args.scope, device=args.device, test_n=len(test), n_seed=len(subset),
            mean_seconds=statistics.mean(durations),
            sd_seconds=statistics.stdev(durations) if len(durations) > 1 else None,
            mean_ms_per_trace=statistics.mean(row["ms_per_trace"] for row in subset),
        ))
        del test, vocab

    runner.write_csv(output / "INFERENCE_TIMING_BY_SEED.csv", rows)
    runner.write_csv(output / "INFERENCE_TIMING_SUMMARY.csv", summaries)
    write_json(output / "TIMING_PROTOCOL.json", {
        "scope": args.scope,
        **SCOPES[args.scope],
        "always_excluded": "Data loading, split and TEST identity checks, checkpoint restore, warm-up, metrics and file output.",
        "warmup_batches_requested": args.warmup_batches,
        "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
    })


if __name__ == "__main__":
    main()
