"""Train the latency ablation with the original cohort ordering."""
import argparse
from pathlib import Path

import train_repartition
import run_necm_converged as runner
from ablations.jointbag import as_trace, jl
from ablations.without_child import NoChildNet


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cohort-root", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    runner.ExecutionContinuationNet = NoChildNet
    if "--train-only" not in remaining:
        parser.error("Specify --train-only for training")

    def ordered_traces(_root, dataset, **_kwargs):
        for split in ("train", "cal_A", "test"):
            for trace in jl(args.cohort_root / dataset / f"{split}.jsonl"):
                yield as_trace(trace)

    runner.iter_dataset_traces = ordered_traces
    runner.main(remaining)


if __name__ == "__main__":
    main()
