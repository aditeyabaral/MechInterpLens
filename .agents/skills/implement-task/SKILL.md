---
name: implement-task
description: Fill in the template's TODOs for the researcher's task (dataset, tokenizer, training names, probe prompts, token positions) and check that the files agree. Use when setting up a new task or changing its prompts, answers, dataset or tokenizer.
---

# Implementing a task

The researcher designs the task; you write the code for it. Work in their own project, not in a clone
of the template they want to keep clean.

## 1. Agree the design

Ask for whatever is missing below. Don't fill gaps with your own choices: suggest a default, say it is
a suggestion, and let them decide. If there is no research question yet, start with
[design-study](../design-study/SKILL.md).

| To agree | Example (two-digit addition) |
| --- | --- |
| The rule the model has to learn | `a + b`, both from 0 to 99 |
| One exact prompt, ending where the answer begins | `47+85=` |
| The exact answer, as the model should write it | `231` (132, ones digit first) |
| What makes two rows the same question | the pair `(a, b)` |
| How many distinct questions exist, and the share held out | 10,000, half held out |
| Kinds of question to compare, if any | the ones digits carry, or not |
| Prompt tokens they want to study, if any | the `+` and the `=` |
| What they want to find out | how the model handles the carry |

Raise these if they apply:

- **Few distinct questions.** The model can memorise them, and then there is no general procedure to
  find.
- **Long or variable answers.** One to a few tokens keeps the analysis clean.
- **Repeats under another name.** If `(a, b)` and `(b, a)` count as the same question, `item_key` has
  to treat them as one.

Write the design into "This project" in `AGENTS.md`, show it to them, and wait for a yes.

## 2. Fill in the files

Go in this order, because each file depends on the ones before it. Most `TODO`s have a worked example
next to them.

1. **`src/train/create_dataset.py`:** a function that formats a prompt and its answer, then
   `build_dataset` and `item_key`. Split the questions into train and validation before sampling rows.
   If they compare kinds of question, give the rows a column for it.
2. **`src/train/train_tokenizer.py`:** `VOCAB_CHARS` (every character in any prompt or answer) and
   `SAMPLE_TEXTS`.
3. **`src/train/train_model.py`:** `TOKENIZER_NAME` and `DATASET_NAME` (`./artifacts/tokenizer` and
   `./artifacts/dataset` for local files), and `eval_categories` if they compare kinds of question.
4. **`src/utils/dataset.py`:** `generate_prompts`, using the formatting function from step 1 and
   distinct questions from the validation split (the worked example draws from all questions, including
   training ones). Put the answer, and anything they want to compare by, in `metadata`.
   `generate_pairs` only if they plan to patch.
5. **`src/inference.py`:** `find_positions_of_interest` if they named prompt tokens, and
   `find_answer_span` if an answer can contain a space or a newline.
6. **Only if needed:** arguments in `src/utils/parser.py`, passed on in `src/main.py` and added to the
   filename in `src/utils/dir.py`. The `TODO`s in `src/analysis/lasso.py` and `src/main.py` can wait
   until an analysis needs them.

When a file is done, remove its `TODO` blocks and commented examples, and any sentence that points to
them. Leave the template's other comments as they are, unless your change makes one wrong.

In a project made from the template, also delete "Changing the template itself" from `AGENTS.md`.

## 3. Check what fails silently

Leakage between splits, a sequence that is too long and a missing answer all stop with an error. These
don't:

| Mistake | What happens |
| --- | --- |
| A character is missing from `VOCAB_CHARS` | it becomes `<unk>`, which can even be scored as correct |
| An answer is longer than 15 tokens | training always scores it wrong, unless you raise `--eval-max-new-tokens` (16, including `<eos>`) |
| Probe prompts are formatted differently from the training data | low baseline accuracy, with no obvious cause |
| Probe prompts come from training questions | the model may be recalling them |
| An answer contains a space or a newline | activations are captured only up to it |
| `--save-steps` differs from `--eval-steps` | an older, worse checkpoint can be kept |
| A named position is off by one | the wrong token gets ablated |
| The small dataset below is still there for the full training | it trains on far fewer rows, for far fewer steps |

Build the tokenizer and a small dataset, then run a check like this from the repository root. It is a
one-off: don't add it to the project. Building replaces any dataset already in `./artifacts/dataset`, so
if there is one, ask the researcher first.

```bash
uv run python src/train/train_tokenizer.py
uv run python src/train/create_dataset.py --train-size 20000 --val-size 500
uv run python - <<'EOF'
import random
import sys

sys.path.insert(0, "src")
from datasets import load_dataset
from transformers import AutoTokenizer

from utils.dataset import PromptDataset

tokenizer = AutoTokenizer.from_pretrained("./artifacts/tokenizer")
data = load_dataset("./artifacts/dataset")
rows = [row for split in data.values() for row in split]
unknown = {c for row in rows for c in row["prompt"] + row["answer"] if tokenizer.unk_token_id in tokenizer(c)["input_ids"]}
print("characters the tokenizer doesn't know:", unknown or "none")
print("longest answer in tokens:", max(len(ids) for ids in tokenizer([r["answer"] for r in rows], add_special_tokens=False)["input_ids"]))
print("answers with a space or newline:", sum(len(row["answer"].split()) > 1 for row in rows))

random.seed(0)
probes = PromptDataset.generate_prompts(200).prompts
trained = {row["prompt"] for row in data["train"]}
answers = {row["prompt"]: row["answer"] for row in rows}
print("probe prompts seen in training:", sum(p["prompt"] in trained for p in probes), "of", len(probes))
found = [p for p in probes if p["prompt"] in answers]
print("probe prompts found in the dataset:", len(found), "of", len(probes))
print("found, with the same answer:", sum(answers[p["prompt"]] == p["metadata"]["answer"] for p in found), "of", len(found))
print("training row:", repr(data["train"][0]["prompt"]), "->", repr(data["train"][0]["answer"]))
print("probe prompt:", repr(probes[0]["prompt"]), "->", repr(probes[0]["metadata"]["answer"]))
EOF
```

With prompts taken from the validation split, all of them should be found in the dataset with the same
answer, and none seen in training. If the task has few-shot examples or other parts that vary,
compare the question itself (`item_key`) instead of the whole prompt.

## 4. Run the whole pipeline once, small

This tests the code, not the model. Ask the researcher before you start, because it trains a model:
usually under a minute on a GPU, longer on a CPU.

```bash
uv run python src/train/train_model.py --num-hidden-layers 2 --num-attention-heads 2 --hidden-size 64 \
  --max-steps 1500 --eval-steps 500 --save-steps 500 --output-dir saved_models/check
uv run python src/main.py -m saved_models/check -p 200 --capture-activations -out captures/check.pt
uv run python src/main.py -m saved_models/check -p 200 --intervention all -out sweeps/check.pt
```

- The sweep should print `Teacher-forced vs generated baseline: 0 of 200 prompts differ`.
- Baseline accuracy should be close to the validation accuracy training reported. If it is much lower,
  the probe prompts don't match the training data.
- For each named position, print `model.to_str_tokens(prompt)` next to the index for a few prompts.

A low accuracy after 1,500 steps is not a bug in itself; the
[find-smallest-model](../find-smallest-model/SKILL.md) skill covers training.

## 5. Report

- What you filled in, and where each design choice came from: theirs, or a default you suggested.
- What the checks and the small run showed.
- The commands to build the full dataset over the small one (`create_dataset.py` without the small
  sizes), check it ([audit-dataset](../audit-dataset/SKILL.md)) and train on it, with an estimate of the time
  ([estimate-run](../estimate-run/SKILL.md)). Don't start them.
