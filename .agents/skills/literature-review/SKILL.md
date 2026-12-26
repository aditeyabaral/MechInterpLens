---
name: literature-review
description: Find papers that solved a problem like ours and work out which of their techniques can find the circuit or attribution graph in our model. Use when starting a mechanism study, when stuck, or for questions about related work.
---

# Finding techniques in the literature

The goal is a short list of techniques to try on *this* model, each taken from a paper that used it on a
similar problem. A summary of the field is not the goal.

## 1. Describe the problem

Read "This project" in `AGENTS.md`, then write down:

- **The task,** and the steps a procedure for it would need. For addition: read the digits, add them, work
  out the carry, write the answer, stop.
- **The model:** layers, heads, how the input is split into tokens.
- **What we want to know,** and what is already known. "Which head brings in the carry?" finds better papers
  than "how does it add?".

If the research question is missing, ask for it first.

## 2. Search

Start with the [reading list](../../../docs/07_reading.md), then search in four directions:

| Look for | Example searches |
| --- | --- |
| The same task | "addition transformer mechanistic interpretability" |
| The same kind of step in another task | "transformer carry state", "copying attention head", "modular arithmetic Fourier" |
| The same kind of model | "one-layer transformer reverse engineering", "algorithmic task small transformer" |
| The method we need | "circuit discovery", "path patching", "attribution graph" |

- arXiv answers plain web requests:
  `https://export.arxiv.org/api/query?search_query=all:grokking+AND+all:addition&max_results=20&sortBy=submittedDate`
- Follow the references of the two or three best papers, and look up who cites them on Google Scholar or
  Semantic Scholar.
- Look beyond papers: transformer-circuits.pub, the Alignment Forum, and the code that authors publish.

Search for topics. Don't put the project's unpublished results into a search box or an online tool. Stop
when new searches only return papers you already have.

## 3. Choose what to read in full

Read the abstract and main figures of each candidate. Keep the five or so that score best on:

- **a similar step or task,** even if the model is different;
- **a method you could repeat:** the steps are described, or the code is public;
- **strong evidence:** the authors changed something inside the model and the answer changed as they
  predicted. A paper with only probes or attention plots gives ideas, not proof.

## 4. Take out the technique

Read those papers in full, the appendix too, since the details are often there. For each, note:

- **Question:** what they wanted to find out.
- **Recipe:** what they measured or changed, on which prompts, at which positions, in what order.
- **Controls:** how they ruled out other explanations.
- **Finding:** the mechanism they report, and how much of the model's behaviour it covers.
- **Conditions:** what the method relies on, such as one token per number, a single layer, or extra trained
  parts.

Never describe a paper from its title or from memory.

## 5. Fit it to our model

| Technique, from | What it would tell us | What differs here | How to do it here | First small test |
| --- | --- | --- | --- | --- |
| Fourier analysis of number representations, [Nanda et al., 2023](https://arxiv.org/abs/2301.05217) | whether digits are stored as points on circles | they have one token per number and a modulus; we have digits and a carry | [decode-representations](../decode-representations/SKILL.md) | average the activations for each ones digit, at one position |

For "how to do it here", use one of these if it fits, and say what the paper adds to it:

| The paper's technique | Here |
| --- | --- |
| Ablation, circuit discovery, pruning | [find-circuit](../find-circuit/SKILL.md) |
| Path patching, attention analysis | [trace-routing](../trace-routing/SKILL.md) |
| Probing, Fourier analysis | [decode-representations](../decode-representations/SKILL.md) |
| Neuron analysis, fitted formulas | [explain-neurons](../explain-neurons/SKILL.md) |
| Attribution graphs | [build-attribution-graph](../build-attribution-graph/SKILL.md) |
| Comparing tasks or formats | [compare-conditions](../compare-conditions/SKILL.md) |

Methods for large models often need extra parts. The
[attribution graphs of large models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html),
for example, first train a replacement for the MLPs. A tiny model can often do without, because its heads
and neurons are few enough to test one by one.

**Borrow the method, not the answer.** Another model can solve the same task in another way. Treat the
paper's mechanism as a hypothesis: write down what it predicts for our model, and what would prove it wrong.

## 6. Recommend

Give the researcher the two or three techniques most likely to move the question forward, best first. For
each: the paper, what it would tell us, the first small test, and what could go wrong. Let them choose. If
you are leading the study, start with the first and say why
([what to do next](../run-analysis/SKILL.md#what-to-do-next)).

If a paper already answers the research question, say so first.

## Save it

Put the table from step 5 in `docs/related-work.md`, with the date, the search terms, and which papers you
read in full. Copy each title, author list, year and link from the paper's own page: mixed-up references are
an easy mistake for an agent to make. Leave out any paper you couldn't open.
