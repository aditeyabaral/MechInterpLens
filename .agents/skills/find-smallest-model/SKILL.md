---
name: find-smallest-model
description: Train models with src/train/train_model.py and compare sizes to find the smallest one that solves the task. Use when training a model or choosing its size.
---

# Training, and finding the smallest model

A smaller model is easier to understand, so projects usually look for the smallest one that still
solves the task. The researcher decides what counts as solved, which sizes to try and how much compute
to spend. You run the training, report the results, and suggest what to try next.

## Before the first run

Agree on:

- **The pass mark:** which accuracy, on validation, and for every category or only overall. An overall
  score can hide one category that fails.
- **The sizes to try**, what counts as smaller (heads don't add parameters), and the number of steps.
- **Where to run:** this machine or a remote GPU, and whether to push to the Hub (`--hub-name`) or log
  to Weights & Biases (`--report-to wandb`).

Check that the dataset is the full one, not the small one the `implement-task` skill builds for its
checks: training on that one gives no warning.

Then give an estimate of the time and disk space ([estimate-run](../estimate-run/SKILL.md)), and wait for a
yes.

## Running

```bash
uv run python src/train/train_model.py --num-hidden-layers 2 --num-attention-heads 2 --hidden-size 32 \
  --max-steps 5000 --eval-steps 500 --save-steps 500 --output-dir saved_models/2L-2H-32D
```

- Change only the size between runs: same dataset, steps, learning rate and seed. Use a separate
  `--output-dir` for each size.
- `--hidden-size` must be divisible by `--num-attention-heads`.
- Layers and width set the number of parameters; heads don't. The script prints the total.
- Keep `--save-steps` equal to `--eval-steps`, so the best checkpoint is always one that was saved.
- On a machine that can disappear, pass `--hub-name`. The run then continues anywhere with the
  same command plus `--resume-from-checkpoint hub`.

## Choosing the next size

Suggest, don't decide. After each result, say which of the remaining runs are unlikely to change the
answer, and let the researcher drop them:

- models no smaller than the smallest one that passes;
- models with no more layers, heads or width than one that failed with the same steps.

A failed run may only need more steps. If its validation accuracy was still rising at the end, say so
before calling that size too small.

## Reading the results

Training reports `eval_accuracy` (validation), `train_accuracy` (a sample of training rows) and one
accuracy per category. The curves are in `trainer_state.json` in the output directory.

If a run is stuck, memorising, unstable or worse than expected, use
[diagnose-training](../diagnose-training/SKILL.md) before trying another size.

## Reporting

- While a run is going, report its latest evaluation only: the step, and train and validation accuracy
  per category. Compare with other runs when asked.
- After each run, give one row: size, parameters, steps, accuracy per category, passed or not.
- When the researcher picks a model, record it in "This project" in `AGENTS.md`, with its path and its
  training command.
