# FINE

This repository provides the implementation and trained checkpoints of FINE for microservice trace anomaly detection.

## 1. Environment Setup

Use Python 3.11. Run all commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform and device, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

A CUDA-enabled PyTorch installation is recommended for training and inference benchmarking. CPU execution is supported for checkpoint evaluation.

## 2. Dataset Preparation

Download GAIA, TrainTicket, AIOps2020, and AIOps2022 from the [TADBench dataset release used in this study](https://github.com/nkalgo/TADBench/tree/8841b5b42cc3162b15d7e9e3d7f0bb6507eead7e/Datasets). Place the complete archives in `data/`:

```text
data/
├── GAIA.tar.gz
├── TrainTicket.tar.gz
├── AIOps2020.tar.gz
└── AIOps2022.tar.gz
```

Alternatively, place the original extracted files in their respective dataset directories under `data/`. If a dataset is distributed as multiple archive parts, assemble them in the published order before use. Use the original, unmodified dataset files.

Run the preprocessing command:

```bash
python reproduce_main.py prepare --data-root ./data --output-dir ./runs/prepared
```

This normalizes traces, applies the chronological splitting protocol used in the paper, and exports `TRAIN.jsonl.gz`, `VAL.jsonl.gz`, `TEST.jsonl.gz`, and `split_manifest.json` for each dataset. The expected split sizes are:

| Dataset | Train | Val | Test |
|---|---:|---:|---:|
| GAIA | 125,810 | 13,980 | 87,320 |
| TrainTicket | 97,057 | 10,792 | 71,429 |
| AIOps2020 | 71,787 | 7,977 | 39,103 |
| AIOps2022 | 97,832 | 10,875 | 54,432 |

The scripts verify all split sizes and the SHA-256 signature of the test trace IDs, entries, and anomaly labels against `frozen_protocol.py`. A mismatch stops execution. Do not alter the split configuration or bypass these checks.

The following evaluation and training commands read the original TADBench files from `./data` and automatically apply the same preprocessing and splitting rules. The exported files in `./runs/prepared` are optional and are provided for inspection.

## 3. Evaluation Using Pretrained Checkpoints

```bash
python reproduce_main.py evaluate --data-root ./data --output-dir ./runs/main_frozen --device auto
```

This evaluates all 12 supplied FINE checkpoints (four datasets and seeds 2027, 2028, and 2029) without retraining. The main results are written to `RESULTS_BY_SEED.csv` and `SEED_SUMMARY.csv` in the output directory, reporting AUROC, AUPRC (average precision), and Best F1 for the Full anomaly score (`joint_extent_event`).

To evaluate a single checkpoint, for example:

```bash
python reproduce_main.py evaluate --data-root ./data --output-dir ./runs/gaia_2027 --datasets GAIA --seeds 2027 --device cpu
```

## 4. Training from Scratch

```bash
python reproduce_main.py train --data-root ./data --output-dir ./runs/main_retrained --device cuda
```

This trains all 12 models using the configurations in `main/REPRODUCTION_CONFIGS.json`. Checkpoints are selected using normal validation loss before evaluation on the test set. The selected checkpoints (`necm_model.pt`) and per-seed results are saved under `runs/main_retrained/seed_<seed>/<dataset>/`; aggregate metrics are saved in `SEED_SUMMARY.csv`.

Use `--datasets` and `--seeds` to select individual experiments. Repeat the same training command to resume an interrupted run. Use a new output directory for an independent run or a different job selection. Preprocessing and pretrained evaluation also require new output directories.

## Additional Experiments

- [Ablation studies](ablations/README.md)
- [Case studies and figures](samples/README.md)
- Inference timing: `python benchmark_inference.py --data-root ./data --output-dir ./runs/timing_score --device cuda`

