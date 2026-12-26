---
name: stress-test-claims
description: Try to break the findings so far with controls, confidence intervals, new prompts and rival explanations, and list what is still open. Use before writing up, or when asked how sure we are.
---

# Stress-testing the claims

Do this before a finding goes into a report, and whenever the researcher asks how solid something is. The
aim is to find what is wrong, not to confirm what is right.

## 1. List the claims

Collect every claim in the project's notes and pages, one line each, with the number that supports it and
the file the number comes from. Open that file and check the number. A claim with no saved result behind it
gets rerun or removed.

## 2. Test each one

| Ask | Do |
| --- | --- |
| Would anything have worked? | Run a control that is just as large and shouldn't work: a random direction of the same length, another head, another token, the same number of random components |
| Is it more than noise? | Give a 95% interval: Wilson for a percentage, a bootstrap over prompts for anything else. 0 failures in 300 prompts still allows about 1% |
| Does it depend on these prompts? | Repeat on fresh validation questions, and separately on each kind of question |
| Does it depend on a choice we made? | Change the ablation type, the prompts behind the averages, the threshold and the search order, one at a time |
| Was it tuned on the prompts it is tested on? | Split them: fit or search on one half, test on the other |
| Did the interpreted value leak in? | Look for the answer, or something that fixes it, among the inputs of the probe or formula |
| Is there a simpler explanation? | Find prompts where the simple one and yours predict different answers, and run those |

If a control does nearly as well as the real test, the effect isn't specific. If a control turns out to be
unfair, replace it and say why.

## 3. Look for the rule nobody listed

When two rival explanations each fit about half of the deciding prompts, both are probably wrong.

Look at the prompts where each one fails, and ask what single rule would get all of them right.

When you test rules by changing something in the prompt or in the answer so far, try every possible change,
not one. A single choice can sit exactly where the rules can't be told apart.

## 4. Sort what is left

List the open questions in two groups:

- **Could change the answer** to the research question. Do these next.
- **Minor.** Write them down as limits.

Include what this project can't test at all: one trained model, one seed, one size.

## Report

One row per claim: the claim, the test that could have broken it, the result with its interval, and a
verdict: *holds*, *holds with a limit* (say which) or *fails*. A claim that fails is corrected everywhere it
appears. Put the failures first.
