---
name: find-smallest-model
description: Train models with src/train/train_model.py, compare sizes to find the smallest one that solves the task, and work out why training isn't getting there. Use when training, choosing a model size, or reading training results.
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

Then time a short run (`--max-steps 200 --output-dir saved_models/timing`) and give an estimate before
starting a long one. Estimate the training steps and the evaluations separately: each evaluation answers
every validation question and as many training ones, which can take longer than the steps between them.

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
- On a machine that can disappear, pass `--hub-name`. The run then continues anywhere with
  `--resume-from-checkpoint hub`.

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

| What you see | What to check first |
| --- | --- |
| Train high, validation low | Memorising. It may still generalise later ([grokking](../../../docs/02_building-a-model.md#3-train-the-toy-model)), so more steps can help; so can more distinct questions |
| Both low and flat | Too small, too few steps, or a problem in the data. Look at a few wrong answers |
| Both low but rising | Not finished: more steps |
| One category stays low | Look at its wrong answers, and at how many training rows it has |
| The loss falls but accuracy stays at 0 | The scoring: an answer longer than `--eval-max-new-tokens` allows, or a model that never writes `<eos>` |
| Accuracy drops after a good evaluation | Normal in small amounts. The best saved checkpoint is the one kept |

These are places to look, not verdicts. Check before you tell the researcher what the cause is.

## Reporting

- While a run is going, report its latest evaluation only: the step, and train and validation accuracy
  per category. Compare with other runs when asked.
- After each run, give one row: size, parameters, steps, accuracy per category, passed or not.
- When the researcher picks a model, record it in "This project" in `AGENTS.md`, with its path and its
  training command.
