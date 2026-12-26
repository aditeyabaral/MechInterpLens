---
name: diagnose-training
description: Work out why a training run is stuck, memorising, unstable or worse than expected, from its curves and its wrong answers. Use when a model isn't learning, or a training result looks wrong.
---

# Diagnosing a training run

Look before changing anything, then change one thing at a time. To compare model sizes, use
[find-smallest-model](../find-smallest-model/SKILL.md).

## 1. Get the curves

Every evaluation is in `trainer_state.json`: in the output directory once the run has finished, and in
each `checkpoint-*` folder while it is going.

```bash
uv run python - <<'EOF'
import json

state = json.load(open("saved_models/trainer_state.json"))
for row in state["log_history"]:
    if "eval_accuracy" in row:
        print(row["step"], {k: round(v, 3) for k, v in row.items() if k.endswith("accuracy")})
print("best:", state["best_metric"], "at", state["best_model_checkpoint"])
EOF
```

`eval_accuracy` is on validation questions, and `train_accuracy` on a sample of training rows. The rows in
between hold the training loss.

## 2. Match the pattern

| What you see | What to check first |
| --- | --- |
| Accuracy stays 0 while the loss falls | The scoring: an answer longer than `--eval-max-new-tokens` allows, or a model that never writes `<eos>` |
| The loss doesn't fall at all | The data: labels, tokenizer, `<unk>` tokens. Can the model learn 100 rows by heart? |
| Train high, validation low | Memorising. It may still generalise later ([grokking](../../../docs/02_building-a-model.md#3-train-the-toy-model)), so more steps can help; so can more distinct questions |
| Both low and flat | Too small, too few steps, or a problem in the data |
| Both low, but still rising at the end | Not finished: more steps |
| Flat for a long time, then a jump | Normal for these tasks. Don't call a plateau final too early |
| One kind of question stays low | Its wrong answers ([analyze-errors](../analyze-errors/SKILL.md)), and how many training rows it has |
| Accuracy drops after a good evaluation | Normal in small amounts. The best saved checkpoint is the one kept |
| No progress in the last part of the run | The default cosine schedule shrinks the learning rate to 0 by the last step |
| Worse than an earlier run | What differs: `training_args` in both models' `config.json`, the dataset, the seed |
| Good in training, bad in `src/main.py` | The probe prompts differ from the training format ([implement-task](../implement-task/SKILL.md)) |

These are places to look, not verdicts. Read ten wrong answers before deciding: they often settle it.

## 3. Test the cause

Pick the cheapest run that could prove your guess wrong:

- **Data or scoring:** decode one training row and one generated answer, token by token. This needs no
  training.
- **Too few steps:** the same run with a higher `--max-steps`. The learning rate schedule stretches with
  it, so start again instead of resuming.
- **Too small:** one size up, with everything else the same.
- **Learning rate:** half and double. If the schedule is the suspect,
  `--lr-scheduler-type constant_with_warmup`.
- **Weight decay:** the default of 1.0 is strong on purpose, to encourage generalising. Change it only as a
  test of its own.

Two runs that differ only in `--seed` can differ by more than the change you are testing. If the result is
close, tell the researcher that one run each can't settle it.

Training needs the researcher's yes. Give the cost first ([estimate-run](../estimate-run/SKILL.md)).

## Report

The pattern, with numbers from the curves; the likely cause and how sure you are; what you ruled out; and
one suggested run, with what each outcome would mean.
