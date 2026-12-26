---
name: build-fast-model
description: Write a fast copy of the trained model whose every internal value can be read or replaced, and prove it matches the original. Use before a mechanism study that needs many custom interventions.
---

# Building a fast, hookable copy of the model

A **fast model** is the trained model written out again in plain PyTorch: the same weights, the same
calculation, the same answers. It isn't a smaller model, and nothing is trained again. Every step is a line of
our own code, so any value inside it can be read or replaced ([explained for readers](../../../docs/06_after-the-sweep.md#fast-model)).

The scripts in `src/` are enough for sweeps, single patches and plots. A mechanism study needs thousands
of small interventions, such as one head reading one token at one answer step. The copy runs those in
milliseconds.

Skip this if the question needs only a few interventions: use TransformerLens hooks (`src/model.py`).

## Write it

Put it in `src/analysis/mechanism/core.py`. Every later test imports it, so keep it small:

- **The model.** Load the weights from the saved checkpoint and write out the forward pass, with a named
  hook on each value: embeddings, residual stream before and after each part, attention pattern, value
  vectors, head outputs, neuron inputs, neuron outputs. A hook gets the value and the indices of the
  prompts in the batch, and returns the value to use. Allow custom position ids as well.
- **The prompts.** Distinct questions from the validation split, each followed by its right answer and
  `<eos>`, padded on the right. Record where each meaningful token is, by name (`a0`, `=`, `step1`).
- **The score.** The top token at every answer step, `<eos>` included. The answer is right if every step
  is. This is the project's one scoring rule, and one pass gives the same verdict as generating.
- **Shared helpers.** Mean activations, ablation of a set of components, a 95% interval for a
  percentage, and a function that saves a test's numbers.

GPT-2 details that are easy to get wrong:

- `c_attn`, `c_proj` and `c_fc` store their weights as `[input, output]`. `c_attn` holds the query, key
  and value weights side by side.
- The activation function is GELU in its tanh form (`F.gelu(x, approximate="tanh")`).
- `n_inner` can be `None` in the config, which means `4 * n_embd`.
- Take the layer norm's epsilon from the config.

Another architecture needs its own details. Read its code in `transformers` first.

## Prove it matches before using it

Write `src/analysis/mechanism/check_core.py` with these checks, and run it again after any change to
`core.py`:

| Compare with | Should be |
| --- | --- |
| The saved model's logits (loaded with `transformers`), on 300 prompts | equal to about 1e-4 |
| The answers the saved model generates, on every prompt | the same verdict on all of them |
| A sweep file from `src/main.py --intervention all`, same prompts and ablation type | the same `accuracy_drop` for every component |

For the sweep, use the prompts saved in the file (`data["baseline"]`). The sweep's means are taken over
every token of the prompt, the answer and `<eos>`.

If a check fails, stop and fix it. Every later result depends on this file.

## Speed

Time one pass over all prompts at a few batch sizes and keep the best. Around 512 is a good start. On
Apple Metal, a batch that is too large can be about 100 times slower, with no error.

## Next

Record the file and the results of its checks in "This project" in `AGENTS.md`. Then go back to the
[what to do next](../run-analysis/SKILL.md#what-to-do-next) table.
