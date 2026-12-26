---
name: design-study
description: Turn a research idea into a question with rival hypotheses, what each one predicts, and the task and prompts that can tell them apart. Use before choosing a task, or when a project has no clear question.
---

# Designing a study

Do this before [implement-task](../implement-task/SKILL.md). An hour here saves training a model that
can't answer the question. The idea and the choices are the researcher's: ask, suggest, and write down
what they decide.

## 1. The question

Get it into one sentence that a result could answer. "How do transformers do arithmetic?" can't be
answered. "Does a small model that adds in two number bases use one circuit or two?" can.

Ask what would surprise them. If no result would, the question needs work.

## 2. Rival hypotheses

Write down two to four possible answers, including the boring one ("it memorised the answers"). Fill in a
row for each before any experiment:

| Hypothesis | If it is true, we would see | What would count against it |
| --- | --- | --- |
| One shared circuit | the circuit for base 8 also runs base 10 | each circuit fails on the other base |
| Two separate circuits | little overlap beyond chance | a shared set of neurons that both need |

If two hypotheses predict the same thing everywhere, no experiment can separate them. Change the task
until one can.

## 3. The task that separates them

- **The contrast.** The two kinds of prompt to compare should differ in *one* thing. If they also differ
  in length, digits or answer size, that could explain any difference found.
- **Small enough to understand,** large enough that the model can't memorise it: thousands of distinct
  questions, answers of a few tokens.
- **Known steps.** Pick a task where you can write down the values a procedure needs along the way, such
  as a carry. Those are what you will look for.
- **Is it known already?** Run a quick [literature review](../literature-review/SKILL.md).

## 4. What counts as an answer

Agree now, so that the result can't change the target:

- the accuracy the model must reach before it is worth studying, overall and for each kind of prompt;
- which test decides between the hypotheses, on which prompts, and roughly what size of effect matters;
- how far to go: which components matter, how they work, or a full
  [calculator](../build-calculator/SKILL.md);
- what the study will *not* cover.

## 5. The cheapest first test

Name the one experiment most likely to prove the main hypothesis wrong, and plan to run it early. If the
plan needs weeks of compute before the first answer, look for a smaller version.

## Write it down

Put the question, the hypotheses table and the choices, with their reasons, into "This project" in
`AGENTS.md`. Show it to the researcher and wait for a yes. If the question changes later, record the
change and the reason.
