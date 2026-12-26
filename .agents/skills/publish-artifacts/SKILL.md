---
name: publish-artifacts
description: Push models, datasets, tokenizers and results to the Hugging Face Hub, write their cards, and log runs to Weights & Biases. Use when asked to upload, share, back up or clean up anything online.
---

# Publishing models, data and results

Uploading is publishing: other people can copy it before you delete it. For each upload, confirm with the
researcher **what** goes, **where** (the full name, `user/repo`), and whether it is **public or private**.
A yes for one upload isn't a yes for the next.

## Before the first upload

- `uv run hf auth whoami` shows which account is logged in. If there is none, ask the researcher to run
  `uv run hf auth login` themselves. Never ask for a token in the chat, and never write one to a file.
- New repositories are public unless you create them as private first:
  `uv run hf repos create user/my-model --private` (add `--type dataset` for a dataset).
- Look for secrets and personal data in what you are about to send: `.env` files, tokens in logs or
  notebooks, home-folder paths, names.

## Models, datasets, tokenizers

The training scripts upload with `--hub-name`:

| Script | What it pushes |
| --- | --- |
| `train_tokenizer.py`, `create_dataset.py` | the tokenizer; every split of the dataset |
| `train_model.py` | the newest checkpoint while it trains, also in `last-checkpoint/` for resuming. At the end, the best one at the top level, with its results |

To upload a model that is already trained:
`uv run hf upload user/my-model saved_models/2L-2H-32D --exclude "checkpoint-*/*"`.

Both ways upload the model's whole folder, apart from its checkpoints. Look inside first: if the model is in
`saved_models` itself, other models in subfolders, such as `saved_models/check`, would go along with it.

Choose names that say what differs between models: the task, the size, the number of steps, as in
`my-task-2L-2H-32D-5k`.

## Cards

A card is the repository's `README.md`. The automatic one says little, so write one with:

- what it is, in one sentence, and a link to the project;
- **one exact prompt and answer,** as the model sees them;
- for a model: layers, heads, width, parameters, the training command, validation accuracy overall and by
  kind, and known failures;
- for a dataset: columns, rows and distinct questions per split, what is held out, and how it was made;
- which model, dataset and tokenizer belong together.

Take every number from the saved files. Show the card to the researcher before you upload it with
`uv run hf upload user/my-model card.md README.md`.

## Results

Sweeps and captures are too large for git. A Hub *bucket* is plain storage for them:

```bash
uv run hf buckets create user/my-results --private
uv run hf sync results/ hf://buckets/user/my-results --dry-run   # lists what would change
uv run hf sync results/ hf://buckets/user/my-results
```

- **`--delete` removes every remote file that isn't in your local folder.** Use it only from a machine that
  has *all* the results, after a dry run, and once the researcher has seen what would go.
- `--ignore-times` compares sizes only. It avoids uploading everything again after a fresh download, but it
  skips a file that changed and kept its size.

## Weights & Biases

Pass `--report-to wandb --run-name NAME` to `train_model.py`. Use the same name as the Hub repository, so
that the two can be matched.

## Deleting online files

Only when the researcher asks, and only what they name. List the exact repositories or files, what each one
holds and whether a local copy exists, then wait for a yes. A deleted repository can't be restored.

## Check afterwards

Load the published version by its Hub name and run a few prompts:
`uv run python src/main.py -m user/my-model -p 20 --capture-activations -out captures/hub-check.pt`. Then
put the names in "This project" in `AGENTS.md`.
