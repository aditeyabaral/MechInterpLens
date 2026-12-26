---
name: estimate-run
description: Estimate the time, disk space and memory of a training run, a sweep or a set of experiments from a short measured run. Use before starting anything that may take more than a few minutes.
---

# Estimating a run

Measure, then multiply. Guessing from the model's size goes wrong, because evaluations, loading or saving
can take most of the time.

Measure on the machine that will do the run, with the real dataset and nothing else running.

## Training

Each evaluation answers *every* validation question and as many training rows, which can take longer than
the steps between two evaluations. So time the two separately, with two short runs that use the size and
options of the real one. They train a model too, so ask before you start them:

```bash
uv run python src/train/train_model.py --num-hidden-layers 2 --num-attention-heads 2 --hidden-size 32 \
  --max-steps 200 --eval-steps 100000 --save-steps 100000 --output-dir saved_models/timing
uv run python src/train/train_model.py --num-hidden-layers 2 --num-attention-heads 2 --hidden-size 32 \
  --max-steps 1200 --eval-steps 100000 --save-steps 100000 --output-dir saved_models/timing
```

Each prints a `train_runtime` in seconds. Then:

```text
one step        = (second runtime - first runtime) / 1000
one evaluation  = first runtime - 200 x one step
whole run       = steps x one step + (steps / eval-steps + 2) x one evaluation
```

The `+ 2` is for the evaluations before the first step and after the last. The result tends to be a little
high: the evaluation measured here is of an untrained model, which writes answers of the maximum length.

If evaluations take most of the time, suggest a larger `--eval-steps` or a smaller validation split, and let
the researcher decide. Delete `saved_models/timing` afterwards.

## Sweeps and captures

- **A sweep** runs every prompt once for each component. Time `--intervention all -p 100` and scale by the
  number of prompts. There are `layers x (4 x hidden size + heads)` components, so doubling the width about
  doubles the sweep.
- **A capture** grows with the number of prompts. Capture 50, and divide the file size by 50.
- **Your own tests:** time one pass over the prompts and multiply by the number of interventions. A search
  that scores every component in each round costs one sweep per round.

## Disk and memory

- **Checkpoints:** the size of one `checkpoint-*` folder times `--save-total-limit` (5), plus the final
  model. Compare with the free space (`df -h .`).
- **Memory:** watch it during the short run (`nvidia-smi` on an NVIDIA GPU). If it runs out, a smaller
  `--batch-size` helps, but it changes the training, so ask first.

## Report

One line per run, then the total: the time, the disk space, and what the estimate is based on. For example:
"about 2 hours 10 minutes, of which 45 minutes are evaluations; 3 GB of checkpoints; measured on this
machine". For several runs, say which could be skipped and which can run at the same time.

Then ask before starting. Compare the real speed with the estimate after the first few minutes, and say so
if it is far off.
