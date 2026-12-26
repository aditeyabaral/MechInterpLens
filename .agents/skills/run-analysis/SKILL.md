---
name: run-analysis
description: Implement and run the analysis the researcher asks for on a trained model - capture activations, ablate, patch, plot, or write a new analysis script - and report what it shows. Also has a list of ideas to offer. Use for any work on what happens inside the model.
---

# Running an analysis

There is no recipe for finding a mechanism, and this skill doesn't offer one. The researcher decides
what to look at and what it means. Your job is to turn their question into a run they can trust, and to
report exactly what it showed.

## Start from the question

Before writing code, be able to say what the researcher wants to know and which result would answer it
one way or the other. If you can't, ask. Then say in a sentence or two what you will run, and on which
model, prompts and components.

If they ask what to look at next, offer two or three options from [ideas.md](ideas.md) or from their own
results, say what each could tell them, and let them choose.

## Use what is already there

Read [analysing a model](../../../docs/03_analysing-a-model.md) for the details of each.

| They want to see | Use |
| --- | --- |
| What the model computes at each answer token | `src/main.py --capture-activations` (add `--capture-logits` for the logits) |
| Which components the model needs | `src/main.py --intervention all`, with `--ablation-type zero` and `mean`, then `src/analysis/plot_ablations.py` and `plot_circuits.py` |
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

- Put it in `src/analysis/`, one script per question, in the style of the scripts there. Reuse
  `load_model`, the `inference.py` functions, `print_table` and `save_figure`.
- Read activations through TransformerLens hooks. If you have to re-implement the forward pass, for
  speed for example, first show that its logits match the saved model's.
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

If a result suggests an explanation, offer it as a possibility, along with what would count against it.
Don't write it up as the mechanism; that is the researcher's conclusion to draw.

Update "This project" in `AGENTS.md` with what was run and where the output is.
