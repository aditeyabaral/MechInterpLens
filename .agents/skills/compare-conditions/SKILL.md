---
name: compare-conditions
description: Test whether the model handles two kinds of prompt, such as two formats, operations or difficulty levels, with the same mechanism or with different ones. Use for any "is it the same circuit" question.
---

# Comparing two kinds of prompt

"Do both use the same mechanism?" has no single test. The same components can do different jobs, and
different components can do the same job. Collect several kinds of evidence, and expect the answer to be
"the same here, different there".

## Set it up

- Check that the model is about equally accurate on both kinds. If not, compare only the questions it gets
  right in both, and say so.
- Build **twins**: the same question in both forms, or two prompts that differ only in the property you are
  comparing. Most tests below compare twins.
- Decide which tokens correspond: the same digit, the same operator, the same answer step.

## The tests

| Test | How | It tells you |
| --- | --- | --- |
| Which components matter | A sweep on each, then `src/analysis/plot_ablations.py --dir` on a folder that holds only those two files | whether the same parts are needed |
| Circuits | One per kind ([find-circuit](../find-circuit/SKILL.md)), then their overlap | how much is shared |
| Swapped circuits | Run each kind of prompt with only the *other* kind's circuit | whether the shared part is enough |
| Similar states | Cosine similarity of twins, layer by layer, at matching tokens | where the two paths meet or part |
| Shared code | A probe trained on one kind and tested on the other | whether a value is written the same way |
| Swapped states | Patch the activation from one twin into the other | whether one kind can use the other's code |
| Routing | The map of reads for each ([trace-routing](../trace-routing/SKILL.md)) | whether information takes the same path |

## Make the comparison fair

- **Overlap needs two reference points.** The lowest is chance, `size A × size B / number of components`.
  The highest is two circuits for the *same* kind, found in different orders, because even those don't
  fully agree.
- **Remove each kind's average first.** Two kinds of prompt differ by a constant offset (other words, other
  positions). Subtract each kind's mean before a cosine. Before a patch, subtract the donor's mean and add
  the recipient's. Try the patch without this too: the difference is a result.
- **Similarity needs a control:** the cosine of two unrelated prompts at the same position.
- **Patching needs a control:** the same patch between two prompts of the *same* kind.
- **Test both directions.** One kind may be able to use the other's code, and not the reverse.

## Reading the result

| You see | It suggests |
| --- | --- |
| High overlap, and each circuit runs the other kind | one mechanism |
| High overlap, but each circuit fails on the other kind | a shared core, plus a few parts each kind can't do without. Find those parts |
| Different early layers, the same later ones | two ways in, one shared procedure |
| Similar states, but patches don't work | the values are there, but in a form the other kind doesn't read |

High overlap alone doesn't show that the mechanism is the same.

## Report

One row per stage of the mechanism (reading the inputs, computing, writing, stopping): the same, different
or unclear, with the test behind it.
