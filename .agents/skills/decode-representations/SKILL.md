---
name: decode-representations
description: Find out what information each layer and token position holds, and in what form, with probes and Fourier analysis plus the controls they need. Use for questions about what the model represents.
---

# Decoding what the model represents

A **probe** is a simple linear model trained to read a value, such as a carry, from the model's
activations. Probes are easy to run and easy to over-read, so most of this page is about controls. Read
[what probes can and can't tell you](../../../docs/01_concepts.md#probes-where-information-can-be-read-vs-what-the-model-uses)
first.

`src/analysis/lasso.py` probes neurons and heads from a capture file. For other values, positions or the
residual stream, write a small ridge-regression probe on the fast model
([build-fast-model](../build-fast-model/SKILL.md)).

## 1. Choose what to look for

List the values a procedure for this task would need: each input, each intermediate value, each answer
token. Add one or two values the task has no use for, such as `a − b` when adding. If the probe "finds"
those too, it is too strong to trust.

## 2. Probe layer by layer, with controls

For every value, after every layer, at every position that matters, report the accuracy next to:

| Control | What it rules out |
| --- | --- |
| Test on combinations the probe never saw (hold out digit pairs, not rows) | the probe memorised a table |
| The same probe on the inputs only (one-hot digits, no model) | the value was easy to work out from the inputs anyway |
| The same probe on an untrained model with the same shape | tokens and architecture give it for free |
| Shuffled labels, and always guessing the most common value | chance |

A value is computed by the model only where the probe beats the inputs-only control.

Choose the position with care. After the first answer digit is written, the digit is simply there in the
input, so reading it at that position shows nothing. Read each value at a position where it has not
appeared yet.

A probe with nothing to read can score *below* chance on held-out combinations, because their labels are
rarer in its training half. Compare with the shuffled control, not only with 1 divided by the number of
values.

## 3. Look at the form

For numbers that wrap around, such as digits, average the activations for each value and check whether
they lie on a circle. Project the ten averages onto sines and cosines of each frequency, and report the
share of the variance each frequency explains. As a control, do the same with the digits in shuffled
order.

Look-alikes fool this step. A smooth line and a slow circle look similar for ten points, and two values
that usually rise together can't be told apart. Look for prompts where the candidates differ.

## 4. Show that the model uses it

A probe shows that a value *can* be read, not that the model reads it. Test it by changing it: replace the
activation with one from a prompt where only this value differs (`src/patch.py`, or a hook), or move it
along the direction the probe found. The answer should change to what the new value implies. A random
direction of the same length should do nothing.

Until that test is done, write "can be read from", never "the model represents" or "the model uses".

## Next

If the value appears between two layers, the MLP or heads there compute it: see
[explain-neurons](../explain-neurons/SKILL.md).
