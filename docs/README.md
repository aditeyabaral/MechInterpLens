# MechInterpLens documentation

| Page | What it covers |
| --- | --- |
| [Concepts](01_concepts.md) | A mechinterp primer: the big picture, every term the template uses, zero vs mean ablation, and what probes can and can't tell you |
| [Building a model](02_building-a-model.md) | Steps 1–3: the tokenizer, the dataset and training |
| [Analysing a model](03_analysing-a-model.md) | Steps 4–7: prompts, capturing activations, the lasso shortlist, ablation sweeps (also at one position or in groups) with their plots and tables, and patching between prompts |
| [Outputs](04_outputs.md) | Which token positions are recorded, what each run saves (captures, sweeps and patches), and how to load it |
| [Customising](05_customising.md) | What to fill in for your task, tips and pitfalls, pretrained and non-GPT-2 models |
| [After the sweep](06_after-the-sweep.md) | Reading the results critically, and techniques (each with a script) for finding out *how* a component works, and what fast models, attribution graphs and calculators are |
| [Reading list](07_reading.md) | Papers, guides and courses, in the order to read them |

## Where to start

- **New to mechanistic interpretability?** Read [concepts](01_concepts.md), then follow
  [building a model](02_building-a-model.md) and [analysing a model](03_analysing-a-model.md) on your task.
  [After the sweep](06_after-the-sweep.md) and the [reading list](07_reading.md) take it from there.
- **Just want to see it run?** Open the [quickstart notebook](../examples/quickstart.ipynb) (or
  [in Colab](https://colab.research.google.com/github/aditeyabaral/MechInterpLens/blob/main/examples/quickstart.ipynb)):
  every step and analysis on the example task, with a note reading each result.
- **Looking something up?** [Outputs](04_outputs.md) has the saved-file layout;
  [customising](05_customising.md) has every `TODO` you can fill in.
