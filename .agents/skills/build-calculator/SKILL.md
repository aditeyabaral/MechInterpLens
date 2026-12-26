---
name: build-calculator
description: Write a program that produces the model's answers from the inputs and the mechanism found so far, without running the model, and measure how often they agree. Use as the final test of an explanation.
---

# Building a calculator from the mechanism

A **calculator** is the explanation written as a program. It takes the same prompt as the model and writes an
answer by following the steps we believe the model takes, but it never runs the model. For example, "read the
two ones digits, add them, keep the last digit" becomes a few lines that turn `47+85=` into `2`
([explained for readers](../../../docs/06_after-the-sweep.md#calculator)).

This is the strictest test of an explanation. Where the calculator and the model disagree, the explanation
is missing something.

Do this once you know which reads matter ([trace-routing](../trace-routing/SKILL.md)) and what the neurons
compute ([explain-neurons](../explain-neurons/SKILL.md)). Agree with the researcher how close is close
enough.

## Build it in stages

Each stage replaces more of the model with something you can explain. Keep every version: the drop between
two stages shows what the newer one left out.

1. **Named reads only.** Take the weights, but let each head read only the tokens on your map. Everything
   else it would read becomes a constant, averaged over prompts.
2. **Tables.** Replace the parts that depend on the input by tables over named values ("the ones digit of
   `a`"), fitted to the activations.
3. **Tables from the weights.** Work the same tables out from the weights, with no prompts at all.
4. **Rules.** Replace the tables by rules in words ("add the digits and the carry, keep the ones digit").

The calculator writes its own answer, one token at a time, and feeds each token back in until it writes
`<eos>`. Testing one step at a time with the right tokens given is easier, and hides errors that build up.

## Score it against the model

- Compare with **what the model writes, including its mistakes**, not with the true answer. A plain adding
  machine agrees with a good model almost always and explains nothing.
- Report agreement on all new prompts, on the model's wrong answers separately, and on each kind of
  question.
- Use prompts that weren't used to fit any constant or table.
- If the model is always right, test on questions where rules can differ: change an answer digit it has
  already written, or go outside the training range.

## When agreement is low

- **The weight on the other tokens varies.** A constant for "everything else" ignores that a head which
  looks harder at `=` looks less at the digits. Scale the constant by the weight the head really puts on
  the tokens left out.
- **Reads that seemed free are missing**, because another read backs them up. Open one head at one position
  to every token, keep the choice that raises agreement the most, and repeat until it stops rising. Check
  the final set on fresh prompts, since the search fits the ones it used.
- **Attention that depends on the values** can't be frozen to its average.
- **One kind of question fails.** Look at those prompts first; they often need a rule of their own.

## Traps

- The program must not call the model, even for one layer. Say which numbers were fitted and which come
  from the weights.
- Don't let the true answer in: a carry computed by your code from the operands is an assumption about the
  model, not a finding, until the calculator works it out from what the model has.

## Report

A table with one row per stage: what was replaced, the number of fitted constants, agreement with the
model, and agreement on its mistakes. List what is still not explained.
