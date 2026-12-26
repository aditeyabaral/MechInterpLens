---
name: run-analysis
description: Run an analysis on a trained model (capture, ablate, patch, plot, or a new script) and report what it shows, or choose the next step towards the mechanism. Start here for any work on what happens inside the model.
---

# Running an analysis

Your job is to turn a question into a run the researcher can trust, and to report exactly what it showed.
How far you go depends on what they asked for:

- **One experiment.** Run that one, report, and stop.
- **The mechanism** ("find out how it adds"). Lead: choose the next test, run it, record it, and go on until
  the question is answered. See [what to do next](#what-to-do-next).

## Start from the question

Before writing code, be able to say what the researcher wants to know and which result would answer it
one way or the other. If you can't, ask. Then say in a sentence or two what you will run, and on which
model, prompts and components.

If they ask what to look at next, offer two or three options from [ideas.md](ideas.md), from the table
below or from their own results, say what each could tell them, and let them choose.

## What to do next

When you lead, find the first row that isn't answered yet. This is a sensible order, not a rule: skip what
the question doesn't need, and go back when a result calls for it.

| Not known yet | Do | Skill |
| --- | --- | --- |
| Is the model good enough to study? | baseline accuracy, for each kind of question | [analyze-errors](../analyze-errors/SKILL.md) |
| Which components matter? | zero and mean sweeps, at each answer step | this one, below |
| Can we test many ideas quickly? | a fast copy of the model, checked against the original | [build-fast-model](../build-fast-model/SKILL.md) |
| Where does the information flow? | which head reads which token | [trace-routing](../trace-routing/SKILL.md) |
| How few components are enough? | a circuit | [find-circuit](../find-circuit/SKILL.md) |
| What does each layer know? | probes, with controls | [decode-representations](../decode-representations/SKILL.md) |
| What do the neurons compute? | a formula that can replace them | [explain-neurons](../explain-neurons/SKILL.md) |
| Do two kinds of prompt share all this? | twins, swaps, overlap | [compare-conditions](../compare-conditions/SKILL.md) |
| Does the explanation predict the answers? | a program that doesn't run the model | [build-calculator](../build-calculator/SKILL.md) |
| What happens for one given input? | a graph of that input | [build-attribution-graph](../build-attribution-graph/SKILL.md) |
| Would it survive a sceptic? | controls, intervals, rival explanations | [stress-test-claims](../stress-test-claims/SKILL.md) |

[Going further](../../../docs/06_after-the-sweep.md#going-further-fast-models-calculators-and-attribution-graphs)
explains a fast model, a circuit, an attribution graph and a calculator in plain words. Point the researcher
to it the first time one comes up.

While leading:

- **Before each test,** write down what you expect and what result would prove it wrong.
- **After each test,** write a short page ([write-report](../write-report/SKILL.md)) and update "This
  project" in `AGENTS.md`. Only then start the next one, so the researcher can step in at any point.
- **Stop and ask** before training, uploading, deleting, committing or a long run; when the results could
  change the research question; and when two tests in a row haven't moved it forward.
- **You are done** when the question is answered to the level agreed with the researcher. If none was agreed,
  ask for one before you start.

## Use what is already there

Read [analysing a model](../../../docs/03_analysing-a-model.md) for the details of each.

| They want to see | Use |
| --- | --- |
| What the model computes at each answer token | `src/main.py --capture-activations` (add `--capture-logits` for the logits) |
| Which components the model needs | `src/main.py --intervention all`, with `--ablation-type zero` and `mean`, then `src/analysis/plot_ablations.py` and `plot_circuits.py`, with `--dir` the folder that holds the sweeps |
| Which answer token a component affects | `plot_ablations.py --show-steps`, or `--metric step:step0` |
| Whether it matters more for one kind of prompt | `plot_ablations.py --group-by FIELD`, a key of the prompts' metadata |
| Whether it matters at one place in the prompt | `src/main.py --intervention all --ablation-position NAME` |
| What several components do together | `--intervention groups.json` ([format](../../../docs/03_analysing-a-model.md#ablating-a-position-or-a-group)) |
| Where some information can be read | `src/analysis/lasso.py`, with `build_target` set to that information |
| Whether a component carries information between prompts | `src/patch.py`, which needs `generate_pairs` |
| What a head attends to | `src/analysis/attention.py` |
| What a head or MLP writes straight to the answer | `src/analysis/logit_attribution.py` |
| When a neuron is active | `src/analysis/neuron.py` |

The saved files often hold the answer already. A sweep keeps which prompts were right under every
ablation, so [splitting a drop](../../../docs/04_outputs.md#splitting-a-drop-by-any-property-of-the-prompts)
by a property of the prompts needs no new run.

## Writing something new

Only when nothing above fits:

- One script per question, in the style of the scripts in `src/analysis/`. A tool that works for any task
  goes there. The tests of a mechanism study go in `src/analysis/mechanism/`, their numbers and tables in
  `results/mechanism/<test>/`, and their pages in `docs/mechanism/`.
- Reuse `load_model`, the `inference.py` functions, `print_table` and `save_figure`.
- Read activations through TransformerLens hooks, or through a checked copy of the model
  ([build-fast-model](../build-fast-model/SKILL.md)).
- Try it on a few prompts and check one by hand before running it on all of them.
- Start with a batch size of a few hundred. On Apple Metal, very large batches can be far slower, with
  no error.

## Check that the run is sound

- Baseline accuracy is high. A drop can only come from answers that were right to begin with.
- The sweep printed `0 of N prompts differ`.
- `src/analysis/split_half.py` gives a high value for the meaningful components. If not, use more
  prompts. A `—` means there are too few of them to rank.
- A patching run has a self-patch control: the same prompt and position on both sides changes nothing.
- A comparison has a control, such as the same number of random components, and says how many prompts it
  is based on.

If a check fails, report that first. Don't present the result as if it had passed.

## Report

Give the question, what was run (the command, model and number of prompts), the numbers, and what they
do and don't support. Keep the claim to what the method can show:

| Method | It can show | It can't show |
| --- | --- | --- |
| Probe | the information can be read there | that the model uses it |
| Ablation | the model needs the component | what the component computes |
| Patching | the component carries what differs between the two prompts | how that was computed |
| Attention pattern | where a head reads from | what it does with what it reads |
| Direct logit attribution | what is written straight to the answer | effects that go through later components |

If a result suggests an explanation, say so, along with what would count against it. When you lead, test
it next. Either way it stays a proposal until the researcher agrees that it is the mechanism.

Update "This project" in `AGENTS.md` with what was run and where the output is. A single experiment needs no
page in `docs/mechanism/` unless the researcher wants one.
