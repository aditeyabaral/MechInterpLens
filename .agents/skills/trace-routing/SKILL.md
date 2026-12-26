---
name: trace-routing
description: Find which head reads which token at each answer step, test that the read matters, and find out whether the head goes by position or by content. Use for questions about where information flows.
---

# Tracing which head reads what

A **read** is one head, at one position, taking information from one earlier position: "layer 0, head 1,
at `=`, reads the ones digit of `a`". A map of the reads that matter is the wiring of the mechanism.

For a full map, use the fast model from [build-fast-model](../build-fast-model/SKILL.md). For one or two
heads, TransformerLens hooks are enough. Work with prompts the model answers correctly.

## 1. List the reads

Average each head's attention over a few thousand prompts, from every prompt token and every answer step
to every named token. Keep reads with an average weight of at least 0.01. Look at the answer steps
separately: a head often reads different tokens at each one.

This table only gives candidates. A head can look at a token and take nothing useful from it.

## 2. Test each read

Give every prompt a **twin**: another question with the same layout and the same answer length, so every
token sits in the same place. Then **scrub** the read: the head keeps its own attention weights, but the
value it takes from that one token comes from the twin.

- If the answer survives, that read carries nothing the answer needs.
- If it breaks, the read matters. The drop in accuracy is its cost. On prompts you altered so that no answer
  is right, compare with what the model writes without scrubbing instead.

Scrub each read alone, then test the important ones together:

| Test | A good map gives |
| --- | --- |
| Scrub every read except those on the map | accuracy close to the full model's |
| Scrub only the reads on the map | accuracy near 0 |
| Keep the same number of random reads instead | accuracy near 0 |

Start the map with the reads that cost 2 points or more alone. If too much accuracy is lost, add back the
read that restores the most, and repeat. Reads that back each other up look free when tested alone.

## 3. Position or content?

- **Swap the position ids of two tokens**, such as the two digits of a number, and leave the tokens where
  they are. If the model now answers the question with those digits swapped, the head finds them by
  position. If the answer stays the same, it finds them by content.
- **Don't rely on shifting every position.** A model trained on one layout has never seen the new
  positions, so everything breaks and the test says nothing.
- **Replace the attention pattern by its average over prompts.** If the answers survive, the routing is
  fixed. If they break, the values themselves steer the attention, and that is part of the mechanism.

## What this can't show

- **A twin can't test what it keeps the same.** Reads of `+`, `=` or shared words always look free, and so
  do reads that only decide the answer's length. They can still matter: when a head puts more weight on
  `=`, it puts less on the digits. Test them by replacing what the read adds, attention weight times value,
  with its average over prompts. That tests whether its changes matter, not whether its constant part does.
- **Attention weights are not proof.** Report the cost of a read, not only its weight.
- The map says where information goes, not what is computed from it.

## Next

Draw the map as a table: answer step, head, token read, cost. Then find out what the information becomes
([decode-representations](../decode-representations/SKILL.md),
[explain-neurons](../explain-neurons/SKILL.md)).
