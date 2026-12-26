---
name: explain-neurons
description: Describe what a layer's neurons compute with a small formula, then replace the real neurons with the formula and check that the model still answers. Use for questions about what neurons or an MLP do.
---

# Explaining neurons with a formula

A plot of when a neuron fires (`src/analysis/neuron.py`) is a good start and a weak end. A stronger
explanation is a formula: put it in place of the neurons, and the model still gives its answers.

## 1. Look first

Plot the neurons with the largest drops in the sweep against the inputs, the intermediate values and the
answer, at the position where they matter. Note the shapes: on for one value, rising with a sum, on above
a threshold.

## 2. Write a formula for the inputs

Fit the neuron's **input**, before the activation function. It is usually much simpler than its output.
Start with a sum of small tables, one per named value:

```text
input of neuron n  =  constant  +  A[first digit]  +  B[second digit]  +  C · carry
```

Fit every neuron of the layer at one position, by least squares, on half the prompts. Add a term only when
it is needed. If a sum of tables can't fit, the attention before this layer may depend on the values
([trace-routing](../trace-routing/SKILL.md)).

## 3. Replace and score

On the other half of the prompts, put the formula's values in place of the real inputs and let the model
continue. Do it two ways:

- **In place:** everything else stays as it was in that prompt.
- **On its own:** the rest of the residual stream at that position is replaced by its average, so only the
  formula can carry the answer.

If only the in-place version works, other paths may be helping it. Report accuracy at that answer step and
on whole answers. A high R² is not enough: a formula that explains 85% of the variance can still break
half of the answers.

## 4. Controls

- **Does the formula already contain the answer?** A table over the *answer digit* will often write the
  right digit perfectly, and explains nothing: it assumes what the layer is supposed to work out. Always
  run this formula as a comparison. If it does as well as yours, accuracy can't tell them apart, so
  compare R², or go one layer earlier.
- **Is it just a lookup of everything?** A table with one entry for every combination of inputs always
  fits. Report the number of parameters next to the number of combinations.
- **Shuffled labels:** the same formula fitted on shuffled digits should fail.
- **Leave one term out at a time.** A term that changes nothing when removed doesn't belong.

## 5. What does the layer write?

The input formula says when neurons fire. Multiply each neuron's output weights by the unembedding to see
which answer tokens it raises and lowers. Group neurons that do the same job: a layer often works as many
overlapping, rough votes, not as one neuron per fact.

## Report

The formula, its number of parameters, R², both accuracies with intervals, the controls, and a worked
example with real numbers for one prompt. Then chain the formulas together:
[build-calculator](../build-calculator/SKILL.md).
