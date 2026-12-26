---
name: build-attribution-graph
description: Draw the graph of how one input flows through heads and MLPs to each answer token, check that its nodes are enough, and build an interactive page. Use when asked to trace or visualise the mechanism.
---

# Building an attribution graph

An **attribution graph** is a map of how one input becomes one answer token. Each node is a head or an MLP at
one token position, and each edge means that one node uses what another wrote. For `47+85=`, it could show a
head that brings the `7` and the `5` to the `=`, and an MLP that turns them into the `2`. A circuit, in
contrast, is one set of parts for the whole task ([explained for readers](../../../docs/06_after-the-sweep.md#attribution-graph)).

Use the fast model ([build-fast-model](../build-fast-model/SKILL.md)).

## 1. Build the graph of one answer step

A **node** is one head or one MLP at one position. Do this for each answer step, `<eos>` included:

1. For every node, measure the margin (the answer token's logit minus the best other one) with that node
   replaced by its average at that position, over many prompts.
2. Go from the node with the smallest effect to the largest. Leave it out if, with everything left out so
   far also averaged, the model still writes the same token and keeps at least 80% of the margin this
   input adds: its full margin minus the margin with every node averaged.
3. What remains is the graph. Draw an edge where one kept node reads from another, or feeds it through the
   residual stream, and check important edges by cutting only that path.

## 2. Check it

| Check | Why |
| --- | --- |
| With only the graph's nodes kept, the model writes the same token | otherwise the picture isn't what the model does |
| Nodes per graph, out of the total | a graph that keeps everything explains nothing |
| Build it again with averages from other prompts, and in a random order | shows which nodes to trust. The order usually changes more than the averages |
| A random set of the same size | it should fail |

Say in the caption that the graph is *enough* for this input. It isn't the only one, or the smallest.

Label each node with what earlier tests showed it does, and leave a node unlabelled if no test covers it.
Don't write a label from the graph alone.

## 3. The page

If the researcher wants a page, agree what it is for and who will read it. Then:

- **Any input.** Put the weights in the page and run the model in the browser. A tiny GPT-2 needs fewer than a
  hundred lines of JavaScript. A page with a few saved examples can't answer "what about 38+45?".
- **Check the JavaScript against Python.** Save the logits and graphs of a few dozen inputs, including
  every answer length and the smallest and largest values, and compare them in the page.
- **Refuse what the model never saw.** Check the input, and say so if it is outside the training format.
- **One step at a time.** Tokens at the bottom, layers going up, the answer at the top. Play it forward,
  pause, and click any node to see what it reads, what it writes and how it was tested.
- **Plain words first,** exact numbers on demand. No node without an explanation or an honest "not known".
- One self-contained HTML file that opens without a server. Look at it in a browser, in a narrow window
  too, and click through one full example before showing it.

## Traps

- Averaging over many inputs and calling the result the graph of an input.
- Averages taken over one kind of prompt hide what those prompts share. If all of them are additions, the
  nodes that carry "this is an addition" will look unnecessary.

## Next

Test how far the graphs can be trusted with [stress-test-claims](../stress-test-claims/SKILL.md), and put
the page in the report ([write-report](../write-report/SKILL.md)).
