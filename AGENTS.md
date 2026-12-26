# Instructions for coding agents

MechInterpLens is a research template: train a tiny GPT-2 on a task the researcher designs, then find
out which neurons and attention heads it relies on. The generic parts already work. The task-specific
parts are marked `TODO`.

**The researcher owns the research.** They choose the task, the question, the model and what counts as done,
and they draw the final conclusion. You write and run the code, check it, and report what came out. Asked
for one experiment, run that one and stop. Asked to find the mechanism, lead: choose the next test yourself
and keep going until the question is answered
([what to do next](.agents/skills/run-analysis/SKILL.md#what-to-do-next)).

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
- When you aren't leading, offer ideas as short options, and don't start on one until they pick it.
- When you are leading, write each result into "This project" before you start the next test, so they can
  step in at any point.
- Report what a run shows and what it doesn't. An explanation is a proposal until they agree with it.
- Ask before you commit, push, upload, delete, train a model, or start a long run, also when you are
  leading. For a long run, first give the command and a measured estimate of its time and disk space.
- Match the code around your change. Don't add options, fallbacks or checks that weren't asked for,
  and keep comments short.

## Skills

Read the skill's `SKILL.md` before starting that kind of work. If none fits, go ahead without one.

| Stage | Skill | Use it when |
| --- | --- | --- |
| Plan | [design-study](.agents/skills/design-study/SKILL.md) | turning an idea into a question with rival hypotheses, before choosing a task |
| | [literature-review](.agents/skills/literature-review/SKILL.md) | finding papers on a similar problem, and techniques from them to try on this model |
| | [project-status](.agents/skills/project-status/SKILL.md) | asked for status or next steps, or handing the project over |
| Data and models | [implement-task](.agents/skills/implement-task/SKILL.md) | setting up a new task, or changing its prompts, answers, dataset or tokenizer |
| | [audit-dataset](.agents/skills/audit-dataset/SKILL.md) | a dataset was built or changed, or before a long training run |
| | [estimate-run](.agents/skills/estimate-run/SKILL.md) | anything may take more than a few minutes |
| | [find-smallest-model](.agents/skills/find-smallest-model/SKILL.md) | training models, or choosing a model size |
| | [diagnose-training](.agents/skills/diagnose-training/SKILL.md) | a model isn't learning, or a training result looks wrong |
| Find the mechanism | [run-analysis](.agents/skills/run-analysis/SKILL.md) | any work inside the model: captures, sweeps, patching, plots. Also picks the next step |
| | [analyze-errors](.agents/skills/analyze-errors/SKILL.md) | asking where the model fails and what its wrong answers have in common |
| | [build-fast-model](.agents/skills/build-fast-model/SKILL.md) | a study needs many custom interventions |
| | [trace-routing](.agents/skills/trace-routing/SKILL.md) | asking which head reads which token, or how information flows |
| | [find-circuit](.agents/skills/find-circuit/SKILL.md) | asking which components are enough for the task |
| Explain it | [decode-representations](.agents/skills/decode-representations/SKILL.md) | asking what the model represents, where, and in what form |
| | [explain-neurons](.agents/skills/explain-neurons/SKILL.md) | asking what neurons or an MLP compute |
| | [build-calculator](.agents/skills/build-calculator/SKILL.md) | testing whether the explanation reproduces the model's answers |
| | [build-attribution-graph](.agents/skills/build-attribution-graph/SKILL.md) | tracing or visualising one input from its tokens to the answer |
| Check and share | [compare-conditions](.agents/skills/compare-conditions/SKILL.md) | asking whether two kinds of prompt use the same mechanism |
| | [stress-test-claims](.agents/skills/stress-test-claims/SKILL.md) | asking how sure a finding is, or before writing up |
| | [write-report](.agents/skills/write-report/SKILL.md) | documenting a test or writing up the findings |
| | [publish-artifacts](.agents/skills/publish-artifacts/SKILL.md) | uploading models, data or results, or deleting them online |
| | [update-from-template](.agents/skills/update-from-template/SKILL.md) | bringing newer template changes into a project |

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
