---
name: write-report
description: Write up the experiments as one page per test and one report that explains the mechanism with a worked example, formulas and limits. Use when asked to document results or write up the findings.
---

# Writing up the results

Write for a student who knows what a transformer is and has never read an interpretability paper. Explain
each term in one plain sentence the first time it appears.

## One page per test

`docs/mechanism/NN-name.md`, written as soon as the test is done:

- **Question.** One or two sentences.
- **Method.** Which prompts, how many, what was changed, what was measured, the control. Enough to repeat
  it.
- **Results.** Tables first, with the number of prompts and intervals.
- **Conclusion.** What it shows, and what it doesn't.

Name the script and the results folder at the top. `docs/mechanism/README.md` lists every page with a
one-line result, so the list alone tells the story.

## The report

`docs/mechanism/report.md`, once there is an explanation to give:

1. **In brief.** The answer to the research question in five sentences or fewer.
2. **The steps.** A diagram of the pipeline (mermaid works on GitHub), with one line per step: which
   component, what it reads, what it writes.
3. **A worked example.** One real prompt followed from input to `<eos>` with the model's actual numbers.
4. **The formulas,** in a table: what each computes and how well it matches the model.
5. **What the model does *not* do.** The plausible explanations that were tested and ruled out.
6. **The evidence.** One section per step, in the order of the pipeline rather than the order the tests were
   run, each linking to its page.
7. **Limits.** What was fitted, which prompts it fails on, what was never tested.
8. **How to reproduce it.** A table: result, script, command, output file.

The researcher decides what the conclusion is. Draft it from the results, and ask them to confirm "In brief"
before calling the report finished.

## Rules

- **Every number comes from a saved file.** Copy it from there while writing, not from memory or an earlier
  draft. Afterwards, check each number against its file once more.
- **Describe what is true now.** No "we first thought" or "corrected": rewrite the sentence instead. A test
  that failed is still a result; put it under "What the model does not do" or in the limits.
- **Match the claim to the method,** using the table in
  [run-analysis](../run-analysis/SKILL.md#report). "Can be read from" is not "uses", and "a circuit" is
  not "the circuit".
- **No private shorthand.** Test numbers, script names and working labels belong in the reproduction table.
- Charts have a title that says what they show, named axes and a caption that says how to read them.
- Keep the weaker results and the exceptions. A reader who finds one that you left out stops trusting the
  rest.

## Before you show it

Read it once as the student it is for: is there a term nobody explained, or a step that doesn't follow? Run
the commands in the reproduction table, or say which ones you didn't run.
