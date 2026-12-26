# After the sweep: from *which* to *how*

The ablation sweep tells you **which** components your model needs. This page helps you read those
results critically, then suggests where to look to find out **how** those components do their job,
which is the research the template leaves to you ([concepts](01_concepts.md#what-this-template-does-and-doesnt-do)).

The snippets below are runnable from the repository root after the
[quickstart notebook](../examples/quickstart.ipynb) (they use its `saved_models/` and
`captures/run.pt`). Change the paths, layers and components for your own runs. The numbers quoted
are what they print on the model saved in the quickstart notebook; a fresh run, especially on other
hardware, trains a slightly different model, so its numbers (and which components come out on top)
can differ.

- [Reading the results](#reading-the-results)
- [Sanity checks before you trust a result](#sanity-checks-before-you-trust-a-result)
- [Finding out how a component works](#finding-out-how-a-component-works)

## Reading the results

- **The heatmaps** ([plotting the drops](03_analysing-a-model.md#plotting-the-drops)). Each cell is one
  component's accuracy drop. Expect most cells to be near 0 and a handful to stand out: the model
  relies on a few components, and those are your circuit candidates. Red means removing the
  component hurt; blue would mean removing it *helped*, which is rare and worth a closer look.
- **The circuit diagram.** It keeps, per layer, the components in the top percentile of drop and
  links survivors in adjacent layers. The links mean "both matter", **not** "one feeds the other":
  whether information actually flows between them is what
  [activation patching](#3-activation-patching-does-this-component-carry-the-information) tests.
- **The scatter** (with two or more runs). Points on the diagonal matter equally in both settings;
  points off it matter in one setting only. Comparing zero and mean ablation this way is a quick
  robustness check.
- **Per-step drops** (`--metric step:<name>`, or `plot_ablations.py --show-steps` for every step in
  its table). `step0` drops mean the component is needed for the answer's first token; a drop only at
  `step:eos` means the model still writes the answer but no longer stops.
- **The split-half value** (`src/analysis/split_half.py`). Near 1 for the meaningful components means
  the ranking doesn't depend on which prompts you sampled. A low value means the ranking is noise:
  run more prompts before reading anything into it.

## Sanity checks before you trust a result

- **Baseline accuracy is high.** An ablation can only show a drop if the model was right to begin
  with. If the baseline is low, improve the model or the prompts first.
- **Teacher forcing agrees with generation.** `main.py` prints
  `Teacher-forced vs generated baseline: 0 of N prompts differ`, and the sweep file stores it as
  `metadata["tf_generation_mismatches"]`. Anything above 0 means the sweep's scores don't match what
  the model actually generates (often `--max-new-tokens` is too small).
- **The result holds under both ablation types.** Run the sweep with `--ablation-type zero` and with
  `mean`. A component that matters only under zero ablation may just be reacting to an unusual value,
  and one that matters only under mean ablation may be reacting to an average taken over other
  positions ([zero vs mean ablation](01_concepts.md#zero-vs-mean-ablation)). A position-specific sweep
  (`--ablation-position`) tells the two apart.
- **The result holds on other prompts.** Re-run with a different `--seed`, or with prompts from your
  validation split, and check the same components come out on top.

## Finding out how a component works

Four standard techniques, from the cheapest to the most direct. Each is a starting point; the
[reading list](07_reading.md) has the papers that develop them. The snippets below show how each one
works; for everyday use, each also has a script that works for any task: `src/analysis/attention.py`,
`src/analysis/logit_attribution.py`, `src/patch.py` and `src/analysis/neuron.py`. Step 12 of the
quickstart notebook runs the three analysis scripts on its model, and step 11 runs patching over 100
prompt pairs with `src/patch.py`.

### 1. Attention patterns: what does a head look at?

An attention head decides which earlier positions to read from. Its attention pattern shows, for each
position, how much weight it puts on every earlier one:

```python
import sys

sys.path.insert(0, "src")
from model import load_model

model = load_model("saved_models")
prompt = "47+85="
_, cache = model.run_with_cache(model.to_tokens(prompt))
tokens = model.to_str_tokens(prompt)

layer, head = 0, 1
pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head]  # [query position, key position]
weights = pattern[-1]  # where the last position ("=", which writes the answer) looks
for position in weights.argsort(descending=True)[:3].tolist():
    print(f"  {tokens[position]!r} at position {position}: {weights[position]:.2f}")
```

On the quickstart's model, head `L0A1` (the head that matters most at the `=`) looks at the two ones
digits, the `7` of 47 (0.44) and the `5` of 85 (0.43): it moves them to the `=`, where the model writes
the ones digit of the sum first. Run it on `"47+85=2"` instead and the last position, which writes the
tens digit, looks at the tens digits, the `8` (0.33) and the `4` (0.25).

The script does the same for any head and prompt, printing the most-attended positions for the
positions you name and saving the heatmap:

```bash
uv run python src/analysis/attention.py -m saved_models --prompt "47+85=2" --layer 0 --head 1 --queries -2 -1
```

### 2. Direct logit attribution: what does a component push the output towards?

The model's output logits are (up to the final layer norm) a sum of what every component writes into
the residual stream. So you can ask how much each component *directly* raises or lowers the logit of
the correct answer:

```python
import sys

sys.path.insert(0, "src")
from model import load_model

model = load_model("saved_models")
prompt = "47+85="
_, cache = model.run_with_cache(model.to_tokens(prompt))
answer = model.tokenizer("2", add_special_tokens=False)["input_ids"][0]  # first token of "231" (132, ones digit first)

# The final layer norm centres the residual stream, divides by its scale and multiplies by a weight;
# with the scale frozen at its value in this run, that is linear, so each head's share adds up.
scale = cache["ln_final.hook_scale"][0, -1]
direction = model.ln_final.w * model.W_U[:, answer]  # [d_model]
for layer in range(model.cfg.n_layers):
    for head in range(model.cfg.n_heads):
        output = cache[f"blocks.{layer}.attn.hook_z"][0, -1, head] @ model.W_O[layer, head]  # [d_model]
        effect = ((output - output.mean()) / scale) @ direction
        print(f"  L{layer}A{head}: {effect.item():+.2f}")
```

Here no head writes much: `L0A1` +0.33 and `L1A1` −0.70, although removing either destroys the answer
(layer 1's MLP writes most of the logit). That's the lesson of this technique: a component can matter
**indirectly**, by writing information that later components read, and direct attribution only sees
the last step. (The same sum over every head and MLP, plus the embeddings and the biases, gives back
the model's exact logit.)

The script averages every head's and every MLP layer's share over the prompts of any file `main.py`
saved, for any answer token (`--step 1` for the second, the answer's length for the `<eos>`), and
draws them as bars:

```bash
uv run python src/analysis/logit_attribution.py -m saved_models captures/run.pt --step 0
```

### 3. Activation patching: does this component carry the information?

Run the model on two prompts that differ in one detail, a *clean* one and a *corrupted* one, then
copy one component's output from the clean run into the corrupted run. If the prediction flips to the
clean answer, that component carries the information that differs:

```python
import sys

sys.path.insert(0, "src")
from model import load_model

model = load_model("saved_models")
clean, corrupted = model.to_tokens("47+85="), model.to_tokens("47+21=")  # answers "231" and "86"
_, clean_cache = model.run_with_cache(clean)

layer, heads = 0, [0, 1]
name = f"blocks.{layer}.attn.hook_z"


def patch(z, hook):
    z[:, -1, heads] = clean_cache[name][:, -1, heads]  # these heads' outputs, taken from the clean run
    return z


with model.hooks(fwd_hooks=[(name, patch)]):
    logits = model(corrupted)
print("corrupted run predicts:", repr(model.to_string(model(corrupted)[0, -1].argmax())))
print("with the heads patched:", repr(model.to_string(logits[0, -1].argmax())))
```

The corrupted prompt `47+21=` predicts `'8'`; with the outputs of both layer-0 heads at the last
position patched in from `47+85=`, it predicts `'2'`, the ones digit of `132`. Patch only `L0A1`
(`heads = [1]`) and it predicts `'1'`, neither answer; patch only `L0A0` and nothing changes. Over a
few hundred random pairs, the two heads together move the clean prompt's ones digit every time, `L0A1`
alone 61% of the time and `L0A0` alone almost never: the two carry the ones digits between them,
`L0A1` the larger share, and the rest of the model computes the sum from them. Patching is the standard way to go from "this matters" to
"this is where the information flows"; the activation-patching papers in the
[reading list](07_reading.md#methods-for-causal-analysis) cover how to choose prompts and metrics.
To run the same patch over many prompt pairs and save every prediction, use `src/patch.py`
(see [patching between prompts](03_analysing-a-model.md#patching-between-prompts)).

### 4. Inspecting a neuron: when does it fire?

A neuron's activation across many prompts often reveals what it responds to. The capture file already
has every neuron's activation at every answer token:

```python
from collections import defaultdict

import torch

data = torch.load("captures/run.pt", weights_only=False)  # a capture from main.py --capture-activations
layer, neuron = 1, 13
by_tens = defaultdict(list)
for row in data["baseline"]:
    activations = row["result"]["activations"].get("answer_0")  # the answer's first token
    if activations is not None:
        tens = (row["metadata"]["a"] + row["metadata"]["b"]) // 10 % 10  # the sum's tens digit
        by_tens[tens].append(activations[layer]["mlp"][neuron].item())
for tens in sorted(by_tens):
    values = by_tens[tens]
    print(f"  tens digit {tens}: mean activation {sum(values) / len(values):+.2f} ({len(values)} prompts)")
```

On the quickstart's model, neuron 13 in layer 1 (the zero sweep's top neuron) is active at the
answer's first token, where the tens digit is written next, when that digit is 9 (+1.06 on average)
or 0 (+0.68, all of it from sums of 100 to 109), and near 0 for 1 to 7: it marks sums around 100,
where the tens digit turns from 9 to 0.
Group by whatever your task's ground truth offers (operands, categories, answer length) to find such
patterns. Keep in mind that a neuron can
mix several features ([superposition](01_concepts.md#concepts-youll-need)), so a clean pattern like this
one is a lucky find, not a guarantee.

The script shows a neuron two ways: its average activation at every position of the prompt and answer
(counted from the end of the prompt), and its activation at a captured position against any metadata
key (`--by`; a number is drawn as a scatter, with its many values grouped into ranges in the printed
table, `--bin-width` sets their width, and `--color-by` colours the points by a second key):

```bash
uv run python src/analysis/neuron.py -m saved_models captures/run.pt --layer 1 --neuron 13 --by sum --color-by carry
```

The first view is also a check on mean ablation: a neuron that is silent where the answer is worked
out, but active elsewhere, gets its average added there when mean-ablated.

## Going further: fast models, calculators and attribution graphs

The techniques above look at one component at a time. A full explanation says how all the parts work
together. Three things help with that. The template has no script for them, because they depend on your task,
but each has a skill that you or a coding agent can follow.

| | What it is | Question it answers |
| --- | --- | --- |
| Fast model | a copy of your trained model that is easy to open up and change | none by itself: it makes the other experiments quick |
| Circuit | a small set of heads and neurons that is enough for the task | which parts are needed, over many prompts? |
| Attribution graph | a map of the parts that produce one answer token for one prompt | how does *this* prompt become *this* answer? |
| Calculator | a program that follows your explanation, without running the model | is the explanation right and complete? |

### Fast model

A fast model is your trained model written out again in plain PyTorch: the same weights, the same
calculation, the same answers. It isn't a smaller model, and nothing is trained again. What changes is
that every step is a line of your own code, so you can read or replace any value inside it.

For example, you may want to know whether one head needs the ones digit of the first number. You let that
head read the digit from another prompt, keep everything else the same, and see whether the answer changes.
A full study runs thousands of tests like this one, and a small, plain copy gets through them quickly.

The copy is only useful if it behaves exactly like the original, so check that first: the same logits, up to
rounding, and the same answers. The [`build-fast-model`](../.agents/skills/build-fast-model/SKILL.md) skill
covers how to write and check it. For a few experiments you don't need one: the TransformerLens hooks used
on this page are enough.

### Attribution graph

An attribution graph shows how one prompt becomes one answer token. Each **node** is a head or an MLP at one
token position, and each **edge** (arrow) means that one node uses what another wrote. Nodes that make little
difference for this prompt are left out.

This made-up graph shows what one could look like for the first answer token of `47+85=`:

```mermaid
flowchart BT
    a["token 7 (ones digit of 47)"] --> h["a head at the = token"]
    b["token 5 (ones digit of 85)"] --> h
    h --> m["an MLP at the = token"]
    m --> o["answer token 2"]
```

You read it from the bottom up: a head brings both ones digits to the `=`, and an MLP turns them into the
answer's ones digit. Another prompt or another answer token can have a different graph. That is the
difference from a circuit, which is one set of parts for the whole task.

A graph has to be tested like any other claim: keep only its nodes, replace all the others by their average,
and check that the model still writes the same token. The
[`build-attribution-graph`](../.agents/skills/build-attribution-graph/SKILL.md) skill covers this, and how to
turn the graphs into an interactive page. In papers on large models, the nodes are often *features* found by
an extra trained model instead of heads and MLPs
([circuit tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)).

### Calculator

A calculator is your explanation written as a program. It takes the same prompt as the model and writes an
answer by following the steps you believe the model takes, but it never runs the model. If your explanation
of the first answer token were "read the two ones digits, add them, keep the last digit", its first step
would be:

```python
def first_answer_token(prompt):  # "47+85=" -> "2"
    return str((int(prompt[1]) + int(prompt[4])) % 10)
```

A real one follows the model more closely, with numbers taken from the model's weights, such as how much a head
reads from each token.

Then compare its answers with **what the model writes**, not with the right answers. The function above gives
the right digit for every sum, but that doesn't show that the model works the same way. The telling cases are
the prompts the model gets wrong: a good calculator makes the same mistakes. Wherever the two disagree,
something is missing from the explanation. The
[`build-calculator`](../.agents/skills/build-calculator/SKILL.md) skill builds one in stages.

## Putting it together

A convincing explanation usually combines these: the sweep says *which* components matter, attention
patterns and neuron inspection suggest *what* each one does, patching confirms *where* the
information flows, and a final check is to predict the model's behaviour on new prompts from your
explanation. When your story survives that, you've found a circuit.

If you work with a coding agent, the [`run-analysis`](../.agents/skills/run-analysis/SKILL.md) skill has a
route through all of this, with one skill per step: tracing what each head reads, explaining neurons with a
formula, and testing an explanation by predicting the model's answers. The skills are plain text, so you can
follow them without an agent too.
