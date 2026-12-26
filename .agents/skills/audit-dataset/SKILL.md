---
name: audit-dataset
description: Check that a dataset holds out what it should, is balanced, has right answers and contains nothing unexpected. Use after building or changing a dataset, and before a long training run.
---

# Auditing a dataset

`create_dataset.py` already checks that no question appears in both splits, judged by `item_key`. It
can't know whether `item_key` is right, whether the answers are, or whether the mix is what the researcher
wanted.

## 1. Run the checks

Fill in `true_answer` and `kind` for the task, and run this from the repository root. It is a one-off:
don't add it to the project. This version is for two-digit addition:

```bash
uv run python - <<'EOF'
import sys
from collections import Counter

sys.path.insert(0, "src")
from datasets import load_dataset

from train.create_dataset import item_key


def true_answer(row):  # worked out from the prompt's text, without the dataset's own code
    a, b = row["prompt"].rstrip("=").split("+")
    return str(int(a) + int(b))[::-1]


def kind(row):  # what the researcher compares, or the cases expected to be hard
    return "carry" if int(row["prompt"][1]) + int(row["prompt"][4]) >= 10 else "no carry"


data = load_dataset("./artifacts/dataset")
questions = {}
for split, rows in data.items():
    keys, kinds, lengths, wrong = Counter(), Counter(), Counter(), 0
    for row in rows:
        keys[item_key(row)] += 1
        kinds[kind(row)] += 1
        lengths[len(row["answer"])] += 1
        wrong += row["answer"] != true_answer(row)
    questions[split] = set(keys)
    print(f"{split}: {len(rows)} rows, {len(keys)} questions, each asked {min(keys.values())} to {max(keys.values())} times")
    print("  wrong answers:", wrong, "| kinds:", dict(kinds), "| answer lengths:", dict(sorted(lengths.items())))
train, validation = questions["train"], questions["validation"]
print("questions in both splits:", len(train & validation))
mirrored = sum(key[::-1] in train for key in validation)  # only if the key is a pair such as (a, b)
print("validation questions whose mirror image is in training:", mirrored, "of", len(validation))
EOF
```

Then read twenty random rows of each split yourself, next to the design in "This project".

## 2. Read the numbers

| Look at | Ask |
| --- | --- |
| Rows in each split | Is it what was asked for? A small dataset built for a quick check may still be there |
| Distinct questions | Is the held-out share right? With few questions, each one repeats many times and can be memorised |
| Mirror images | If `38+45` is in training, is `45+38` really a new question? The model may have learned that order doesn't matter |
| Kinds and answer lengths | Is any group rare? A model often fails on what it seldom saw, and the overall score hides it |
| Wrong answers | Must be 0. The check only helps if `true_answer` doesn't reuse the dataset's code |

## 3. Know what is held out

Say it in one sentence: "half of all `(a, b)` pairs never appear in training, but every single number
does." Then ask what a high validation score would show. Here it shows that the model can combine numbers
it knows, not that it can handle new or longer ones.

Parts of a prompt can leak even if the question doesn't. A held-out question used as a *few-shot example*
in a training prompt has been seen, answer included. Templates and wordings can be held out as well.

## 4. Rules nobody asked for

Read `build_dataset` and list every choice that limits or skews the data: ranges, skipped cases, ordering
such as `a > b`, balancing, retries. Show the researcher the ones they didn't ask for, including your own,
and let them decide.

## Fixing it

Changing the data makes every model trained on it out of date. Say so, and ask before rebuilding: a rebuild
replaces the old dataset.
