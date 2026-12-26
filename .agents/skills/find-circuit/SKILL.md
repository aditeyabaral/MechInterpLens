---
name: find-circuit
description: Find a small set of heads and neurons that is enough for the task by removing everything else, and test it on new prompts. Use when asked for the circuit, or how few components are enough.
---

# Finding a circuit

The sweep switches off one component at a time. A **circuit** answers the opposite question: which
components are enough, with all the others switched off together?

For *which head reads which token*, use [trace-routing](../trace-routing/SKILL.md) instead.

## Agree first

- **How good is good enough.** 95% of the model's own accuracy is a common target. State it with every
  result.
- **What "switched off" means.** Mean ablation is the usual choice: each component is set to its average
  over the prompts. Zero can push the model into a state it never sees.
- **One circuit, or one per kind of question** ([compare-conditions](../compare-conditions/SKILL.md)).

## Search

Use the fast model from [build-fast-model](../build-fast-model/SKILL.md). Split the prompts in two: one
part to search on, the other only for the final test.

1. Start with every neuron and head.
2. Score each one by the accuracy left when it is removed as well.
3. Go from the least needed to the most needed. Remove a small group at a time while accuracy stays above
   the target. If a group goes too far, try its members one by one.
4. Repeat from step 2 until a full round removes nothing.

The sweep's ranking alone isn't enough: components that back each other up look unimportant one at a time.

## Test on the held-out prompts

| Test | A good circuit gives |
| --- | --- |
| Only the circuit kept | about the target. A little below is normal, because the search fitted its own prompts |
| Only the circuit removed | accuracy near 0 |
| Three random sets of the same size kept | accuracy near 0 |
| A second search in a random order | a similar size and accuracy, and more overlap than chance |

Overlap expected by chance is `size A × size B / number of components`.

## How to report it

- Say *a* circuit, not *the* circuit. Another order gives another set that works as well. The components
  that appear in both are the safest ones to talk about.
- Give its size per layer, out of the total. In a very small model the circuit can be most of the model.
  That is a result too: the model has little to spare.
- A circuit says which parts are enough, not what they do.

## Next

Find the wiring between the parts ([trace-routing](../trace-routing/SKILL.md)), then what the neurons
compute ([explain-neurons](../explain-neurons/SKILL.md)). For the few parts that matter for one single
input, see [build-attribution-graph](../build-attribution-graph/SKILL.md).
