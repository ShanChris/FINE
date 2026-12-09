# Reproducing the ablations

Run the commands below from the package root after following the [environment and data setup](../README.md). They use the same TRAIN, VAL, and TEST splits as the main FINE workflow. The following examples use CUDA. For inference or a small local run, add `--device cpu` and restrict neural jobs with `--dataset GAIA --seed 2027`.

## Scoring branches and the latency ablation from checkpoints

```sh
python -m ablations.reproduce score-fine --data-root ./data --output-dir ./runs/fine_scores
python -m ablations.reproduce structural --full-score-root ./runs/fine_scores --output-dir ./runs/structural
python -m ablations.reproduce evaluate-no-child --data-root ./data --output-dir ./runs/latency_replay
```

`score-fine` computes fresh FINE scores on normal VAL and TEST for all 12 supplied main-model checkpoints. `structural` uses them to produce `STRUCTURAL_SCORE_RESULTS.csv`. The conditional-latency comparison evaluates the same FINE checkpoints and the 12 supplied NoChild checkpoints. NoChild removes observed direct child calls from the latency predictor by setting its child representation to zero before the projection. Both models retain the same duration observations, split protocol, and scoring functions.

The latency run exports test scores along with `DURATION_ABLATION_RESULTS.csv`, `DURATION_SEED_SUMMARY.csv`, and `DURATION_PAIRED_DIFFERENCES.csv`. The validation loss is recomputed on the normal VAL traces. Thresholded branch analyses use the entry-specific 95th percentile of normal VAL scores with the higher quantile rule. An alert requires a score strictly above that threshold. Best F1 is calculated retrospectively using TEST labels.

## TRAIN frequency audit and full JointBag experiment

```sh
python -m ablations.reproduce prepare --data-root ./data --output-dir ./runs/cohorts
python -m ablations.reproduce frequency --cohort-root ./runs/cohorts --output-dir ./runs/frequency
python -m ablations.reproduce length --cohort-root ./runs/cohorts --output-dir ./runs/gaia_length
python -m ablations.reproduce train-joint --cohort-root ./runs/cohorts --output-dir ./runs/joint
python -m ablations.reproduce evaluate-joint --cohort-root ./runs/cohorts --output-dir ./runs/joint
python -m ablations.reproduce tables --full-score-root ./runs/fine_scores --joint-root ./runs/joint --frequency-root ./runs/frequency --output-dir ./runs/ablation_tables
```

The cohort command writes intermediate JSONL in original source order to reproduce the ablations' data loading order. Plan for extra disk space. Internally, the ablation scripts use the historical names `cal_A` and `cal_B` for the same final normal VAL split. The frequency code counts TRAIN occurrences of the direct-child combinations and individual invocation counts for each request entry and operation. The optional `length` command computes the GAIA empirical trace-length control.

JointBag derives its joint vocabulary and pooled OTHER category from TRAIN. It optimizes the entire comparator and selects its checkpoint using validation loss. It uses the same training duration budget as the corresponding original FINE run. The fixed budgets are part of the runtime configuration. Train JointBag before evaluating it. The package includes the FINE and NoChild checkpoints.

`evaluate-joint` reads the generated checkpoint and scores normal VAL and TEST. `tables` combines the newly generated FINE and JointBag scores with the regenerated TRAIN frequencies. Outputs include `JOINT_MODEL_COMPARISON.csv`, `FREQUENCY_GROUP_RESULTS.csv`, `HISTORICAL_SUPPORT.csv`, and `STRUCTURAL_SCORE_RESULTS.csv`.

## Retraining NoChild

```sh
python -m ablations.reproduce train-no-child --data-root ./data --cohort-root ./runs/cohorts --output-dir ./runs/no_child_train
```

The command fits NoChild from scratch and selects each checkpoint on normal VAL before evaluating TEST. It writes a standalone selected `necm_model.pt` for each job. To use retrained main-model exports in any ablation workflow, supply `--full-root ./runs/main_train`. To evaluate a new NoChild run separately, pass `--no-child-root ./runs/no_child_train` to `evaluate-no-child`.

## Conditional latency analysis on normal VAL

```sh
python -m ablations.reproduce duration-conditions --cohort-root ./runs/cohorts --output-dir ./runs/latency_conditions --dataset TrainTicket --seed 2027
```

This command locates two well-represented contexts with the same request entry and operation and different observed child-call patterns. It generates a normal VAL density comparison and `DURATION_DISTRIBUTION_RESULTS.csv`. The example-specific reproduction entry in [samples](../samples/) covers the manuscript's selected cases and plots.
