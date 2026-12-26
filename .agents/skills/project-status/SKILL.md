---
name: project-status
description: Work out where the project stands, say what is done, running and next, and leave a handover that any person or agent can continue from. Use when asked for status, next steps, or a handover.
---

# Project status and handover

## Find out what is true now

Check the files, not only the notes. Notes go out of date.

1. "This project" in `AGENTS.md`: the task, the decisions, the last status.
2. `git status`, `git log --oneline -15` and the branches: what is committed, what isn't, what isn't pushed.
3. `saved_models/`, `results/` and the `.pt` files from `src/main.py`, which land in the project folder unless
   `-out` put them elsewhere: which runs exist, how recent they are, and whether they finished. A finished
   training run has `eval_results.json`.
4. `docs/mechanism/README.md`, if there is one: the tests done so far and their results.
5. Anything still running on this machine or elsewhere.

Where the notes and the files disagree, trust the files and correct the notes.

If decisions seem to be missing, ask the researcher. With their permission you can search earlier agent
sessions, which Claude Code keeps in `~/.claude/projects/` and Codex in `~/.codex/sessions/`. They can
contain private text and passwords, so copy only the decision itself.

## Answer the question

Lead with one sentence: where things stand against the research question. Then:

- **Done:** results, each with its number and where it is saved.
- **Running:** what, how far, when it should finish. For training, give only the latest evaluation: the
  step, and the training and validation accuracy.
- **Next:** at most three steps, the most useful first, and why.
- **Needs you:** decisions only the researcher can make.

Leave out sections with nothing in them. Say what you didn't check.

"What's left?" means what stands between here and the answer to the research question. Keep that apart from
things that would only be nice to have.

## Update the notes

Rewrite "Status and next step" in "This project" so it describes now, and is short:

- what is established, with a pointer to each result;
- what was tried and didn't work, so nobody repeats it;
- the next step, and the exact command if there is one;
- files that aren't in git and where they live (models, sweeps, results).

Replace old text instead of adding to it. New decisions go under "Decisions", with the date and the reason.

## Handing over

Whoever continues sees only the repository. Before you stop:

- Would someone with only `AGENTS.md` and the files know what to do first? Read it once as that person.
- Name everything by path or command, never "the script from before".
- List uncommitted work. Offer to commit it; don't do it unasked.
