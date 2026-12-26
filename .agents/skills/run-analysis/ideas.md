# Ideas to look at

Questions to think with, in no order. The list is incomplete, and a task may need none of them. When the
researcher wants options, offer the few that fit. For a route through a whole study, see
[what to do next](SKILL.md#what-to-do-next).

## About the model's behaviour

- **When it is wrong, what kind of wrong is it?** Group the wrong answers: one token off, the right
  answer to a different question, not stopping. The kinds of mistake can hint at the steps inside.
- **Are some questions harder than others?** Accuracy by any property in the prompts' metadata
  (`plot_ablations.py --group-by`).
- **How does it know when to stop?** Writing `<eos>` is a decision too, and other components may make it
  (`plot_ablations.py --metric step:eos`).

## About one component

- **Where in the prompt does it act?** Compare its drop at one position with its drop everywhere
  (`--ablation-position`).
- **What does a head read, at each answer step?** Its attention can change completely from one answer
  token to the next (`attention.py --queries`, with the answer included in `--prompt`).
- **What makes a neuron fire?** Plot it against the inputs, the answer, or a value the task needs along
  the way (`neuron.py --by`).
- **Does it act directly or through others?** A component can matter a lot and write almost nothing to
  the answer itself (`logit_attribution.py`).

## About several components

- **Do they back each other up?** Compare removing them together with removing them one at a time
  (groups in `--intervention`). A small drop alone doesn't mean a component is unused.
- **Do two kinds of question use the same components?** Run a sweep on each kind and compare
  (`plot_ablations.py` and `plot_circuits.py`, with `--dir` a folder that holds both files). Sharing a
  component doesn't mean it does the same job in both.
- **How few components are enough?** Keep a set, ablate all the others, and see whether the model still
  answers.

## About information

- **Where does a value first appear?** A value could be an input, a carry or a category. Probe for it
  layer by layer and position by position (`lasso.py`, `build_target`).
- **Does a value move with a component?** Take two prompts that differ only in that value, patch the
  component from one to the other, and see whether the answer follows (`patch.py`). Choose the pair so
  that competing explanations predict different answers.
- **Does the model use its own earlier answer tokens?** Give it a wrong first token and see whether the
  next one changes to match.

## About an explanation the researcher has

- **What does it predict that hasn't been tested?** Look for a prompt where it and the simplest
  alternative disagree.
- **Can it be written as a rule?** Code the explanation, run it on new prompts, and compare its answers
  with the model's, including the wrong ones.
- **What does it leave out?** The prompts where the rule and the model disagree are often the most
  useful ones to look at.

The [reading list](../../../docs/07_reading.md) has the papers behind these techniques.
