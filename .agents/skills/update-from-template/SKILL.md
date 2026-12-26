---
name: update-from-template
description: Bring newer changes from the MechInterpLens template into a project that was made from it, without losing the project's own code. Use when asked to update from, sync with or merge the template.
---

# Updating a project from the template

A project made with GitHub's "Use this template" button starts with a new history. Git doesn't know which
version of the template it came from, and refuses to merge. Tell it once, and every later update is an
ordinary merge.

This makes two commits on a new branch. Explain that and get a yes before you start, and begin from a clean
`git status`. If the project has a trained model, first save a small capture and a small sweep with a fixed
`--seed`, to compare with in step 4.

## 1. See what would change

```bash
git remote add template https://github.com/aditeyabaral/MechInterpLens.git
git fetch template main
git merge-base HEAD template/main
```

If the last command prints a commit, that is `BASE`, and the histories are already linked: skip step 2. If
it prints nothing, find the template version closest to the project's first commit:

```bash
first=$(git rev-list --max-parents=0 HEAD | tail -1)
for c in $(git rev-list template/main); do
  echo "$(git diff --shortstat "$c" "$first" | awk '{print $4 + $6}') $c"
done | sort -n | head -3
```

The first number counts the lines that differ, and the top commit is `BASE`. The next ones can be close
behind, because neighbouring versions differ little. Check that its date (`git show -s --format=%cd BASE`) is
just before the researcher made the project.

Tell the researcher in words what is new since then, from `git log --oneline BASE..template/main` and
`git diff --stat BASE template/main`. They may want only part of it.

## 2. Link the histories, once

```bash
git switch -c update-template
git merge -s ours --allow-unrelated-histories -m "Record the template version this project started from" BASE
git diff --stat HEAD~1 HEAD
```

The last command must print nothing: this commit changes no file.

## 3. Merge

```bash
git merge --no-commit template/main
```

Solve each conflict by asking whose code it is:

| Files | Keep |
| --- | --- |
| Task code: the functions that were `TODO`s, the prompts, the task's names and arguments | the project's |
| Generic code around it: inference, scoring, plotting, the training loop | the template's, with the project's own changes put back in |
| `README.md`, and "This project" in `AGENTS.md` | the project's |
| Files the project deleted on purpose, such as the example notebook | deleted |
| `pyproject.toml` | the template's versions plus the project's own packages, then `uv lock` and `uv sync` |

Look at the files that merged *without* a conflict too. A renamed field or a changed default merges cleanly
and breaks something later. Search the project's own scripts for every name the template renamed.

## 4. Check that results didn't change

Run the capture and the sweep from before the merge again, with the same commands, and compare:

- the prompts and answers are the same;
- activations and logits agree to about 1e-5;
- every `accuracy_drop` is identical.

Also run the lint command from `AGENTS.md`, and `check_core.py` if the project has one. If something
differs, find the template change behind it. It may be a fix, and then older results need a note.

## 5. Finish

Report what came in, what was kept, how each conflict was solved, and whether the results match. Commit when
the researcher agrees.

If it goes through a pull request, use a **merge commit, not a squash**. A squash throws away the link from
step 2, and the next update has to start over.
