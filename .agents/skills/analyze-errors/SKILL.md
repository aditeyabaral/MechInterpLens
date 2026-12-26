---
name: analyze-errors
description: Measure accuracy by kind of question and sort the model's wrong answers into types. Use when asked where or why the model fails, or at the start of a mechanism study.
---

# Analysing the model's errors

How a model fails hints at how it works. A model that slips by one probably computes something close to
the right procedure. One that answers a different question probably read the wrong token.

## 1. Accuracy by kind of question

Split the validation questions by everything the task might find hard: size, answer length, whether a
carry is needed, the operation, special values such as 0. Give the number of questions and a 95%
interval with every percentage.

Be careful with rare kinds. 3 right out of 13 is 23%, but the interval runs from 8% to 50%. Check how
often that kind appears in the training data too: the model may just have seen too few.

## 2. What it wrote instead

Generate the full answer for every question it got wrong, and list the question, what the model wrote and
the right answer. Then sort them:

- wrong at the first answer token, a middle one, or the last;
- off by one, or off by something else that is regular;
- the right tokens in the wrong place;
- the right answer to a different question (another operation, the operands swapped, a neighbour);
- stopped too early or too late;
- none of these.

Compare each type with chance. Even random wrong digits would be off by one about 20% of the time, so 20%
"off by one" means nothing.

Teacher forcing shows only which step fails *first*: after that it feeds the right token back in. Use
generated answers to see what the model writes.

## 3. Close calls or confident mistakes

For each answer step, take the top logit minus the runner-up (the margin). Compare the margins of wrong
answers with those of right ones.

- **Small margins:** the model nearly got it. The procedure may be right but imprecise there.
- **Large margins:** the model is sure of a wrong answer. Look for a different rule.

If the prompts have parts that vary, such as few-shot examples, ask the same question with other examples.
A mistake that stays belongs to the question. One that goes away belongs to the prompt.

## If the model makes no mistakes

Then there is nothing to sort, so say so. Options to offer:

- the questions with the smallest margins;
- an earlier checkpoint, in the model's `checkpoint-*` folders (only the last few are kept);
- the next smaller model that was trained;
- questions outside the training range. Report these separately: they show what the procedure does where
  it was never trained, not how it works normally.

Training a new model for this needs the researcher's yes.

## Report

A table of accuracy by kind, a table of error types with counts and one example each, and what the errors
suggest, worded as a guess to test. Keep the list of wrong answers: a finished explanation should predict
them ([build-calculator](../build-calculator/SKILL.md)).
