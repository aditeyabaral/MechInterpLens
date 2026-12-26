# Instructions for coding agents

MechInterpLens is a research template: train a tiny GPT-2 on a task the researcher designs, then find
out which neurons and attention heads it relies on. The generic parts already work. The task-specific
parts are marked `TODO`.

**The researcher drives the research; you implement it.** They choose the task, the questions, the
experiments and the conclusions. You write and run the code, check it, and report what came out.

[README.md](README.md) has the workflow and the project structure, and [docs/](docs/README.md) the
detail. Read the page for the step you are working on before changing its code.

## This project

Filled in when the task is implemented (see the implement-task skill). Every agent and every session
starts from this section, so update it whenever a decision or the status changes.

- **Task:** not chosen yet
- **Prompt and answer:** one exact example of each, as the model sees them
- **Same question:** what makes two rows the same question, for the holdout (`item_key`)
- **Research question:**
- **Tokenizer, dataset, model:** paths or Hub names, and the training command of the chosen model
- **Decisions:** what the researcher decided, and why
- **Status and next step:**

## Commands

Run everything from the repository root. Every script in `src/` has `-h`.

```bash
uv sync                                                             # install
uv run python src/train/train_tokenizer.py                          # 1. tokenizer
uv run python src/train/create_dataset.py                           # 2. dataset
uv run python src/train/train_model.py                              # 3. model, into saved_models/
uv run python src/main.py -m saved_models --capture-activations     # record activations
uv run python src/main.py -m saved_models --intervention all        # switch off every neuron and head
uv run ruff check . && uv run ruff format --check .                 # lint, as CI does
grep -rn TODO src/                                                  # what is left to fill in
```

## Rules the code relies on

- **One prompt format.** The training data, the probe prompts and the patching pairs must format
  prompts and answers identically. Write the formatting once, as a function in
  `src/train/create_dataset.py`, and import it in `src/utils/dataset.py`
  (`from train.create_dataset import ...`).
- **`metadata["answer"]` is the answer exactly as the model writes it**, e.g. reversed if the model
  writes it reversed.
- **One scoring rule:** `is_correct` in `src/train/scoring.py`, the answer's exact tokens and then
  `<eos>`. Don't add a second one.
- **Count token positions with `model.to_str_tokens(prompt)`.** A `<bos>` is there only if the
  tokenizer adds one.
- **`transformers` stays below 5.24** until TransformerLens supports it (`pyproject.toml` says why).

## Working with the researcher

- Implement what was asked. If you notice a design rule nobody asked for, including one you added,
  say so and let them decide.
- Ideas are welcome when they ask, or when a result raises one. Keep them short, offer them as
  options, and don't start on one until they pick it.
- Report what a run shows and what it doesn't. What it means for the mechanism is theirs to conclude.
- Ask before you commit, push, or start a long run. For a long run, first give the command and an
  estimate of its time and disk space, measured on a small run.
- Match the code around your change. Don't add options, fallbacks or checks that weren't asked for,
  and keep comments short.

## Skills

Read the skill's `SKILL.md` before starting that kind of work.

| Skill | Use it when |
| --- | --- |
| [implement-task](.agents/skills/implement-task/SKILL.md) | setting up a new task, or changing its prompts, answers, dataset or tokenizer |
| [find-smallest-model](.agents/skills/find-smallest-model/SKILL.md) | training models, comparing sizes, or working out why training isn't getting there |
| [run-analysis](.agents/skills/run-analysis/SKILL.md) | capturing activations, ablating, patching, plotting, or writing a new analysis; it also has a list of ideas |

## Changing the template itself

This section is for work on MechInterpLens itself. Delete it in a project made from the template.

- The template never runs a task by default. Examples stay commented out, behind a
  `raise NotImplementedError` or an empty value.
- `scripts/fill_example.py` finds each example by the text of its comments, and CI and the quickstart
  notebook run it. Change the two together.
- One sensible behaviour per feature. No extra flags or variants, and no `tests/` directory. Existing
  behaviour stays the same by default.
- Readers are undergraduates who know transformers but not interpretability, so explain its terms.
- Update the docs, the README and `examples/quickstart.ipynb` along with the code.
- Don't change CI, pre-commit or `pyproject.toml` to make something else pass. Report the conflict.
