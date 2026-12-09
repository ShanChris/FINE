# Reproduce the figures and trace cases

Run the following commands from the package root. Follow the environment and TADBench setup in [the main README](../README.md).

## Invocation support and score analysis

Generate the frequency tables and model scores using [the ablation workflow](../ablations/README.md). Then run:

```bash
python samples/plot_score_analysis.py --frequency-root ./runs/frequency --full-score-root ./runs/fine_scores --joint-root ./runs/joint --output-dir ./runs/score_figures
```

The program generates the inputs and plots for Figures 3–6 from the new run. Figure 3 uses the TRAIN frequency statistics. Figure 6 uses FINE TEST scores. Figures 4 and 5 also use the JointBag comparison and each model's entry-specific normal VAL thresholds. Train and evaluate JointBag before reproducing those figures. Select a subset with `--figures 3` or `--figures 6` when only the corresponding inputs are available.

## Conditional latency and diagnostic cases

```bash
python -m samples.replay_samples latency --data-root ./data --output-dir ./runs/span_examples --device cpu --figures
python -m samples.replay_samples cases --data-root ./data --output-dir ./runs/trace_cases --device cpu
```

The latency command extracts normal VAL spans from raw TADBench using the fixed request entry, operation, and two child-call patterns. It restores the two seed-2027 checkpoints, produces per-span predictions, and optionally plots Figures 7 and 8. The predicted locations for Figure 8 use `expm1(mean(mu_log))`. If the ablation cohorts have already been prepared, the latency command accepts `--cohort-root` in place of `--data-root`.

The case command restores FINE and recomputes the branch scores and normal VAL threshold for the manuscript's specified TEST trace IDs.
