"""Tabulate paired changes from a single saved sweep, optionally grouped by prompt metadata."""

import json
import math
from collections import defaultdict

import torch
from rich.table import Column, Table

from inference import NOT_APPLICABLE, whole_answer_correct
from utils.ablations import neuron_label
from utils.tables import print_table


def _summarize(before: torch.Tensor, after: torch.Tensor, metric: str, steps: list[str]) -> tuple:
    """Return baseline/ablated accuracy, denominator and counts of losses and gains."""
    if metric == "accuracy_drop":
        left, right = whole_answer_correct(before), whole_answer_correct(after)
    elif metric == "mean_step_accuracy_drop":
        present = before != NOT_APPLICABLE
        counts = present.sum(0)
        valid = counts > 0
        a = ((before == 1).sum(0)[valid] / counts[valid].double()).mean().item()
        b = ((after == 1).sum(0)[valid] / counts[valid].double()).mean().item()
        return a, b, len(before), None, None
    else:
        step = metric.removeprefix("step:")
        if step not in steps:
            return None, None, 0, 0, 0
        col = steps.index(step)
        present = before[:, col] != NOT_APPLICABLE
        left, right = before[present, col] == 1, after[present, col] == 1
    n = len(left)
    return (
        left.sum().item() / n if n else None,
        right.sum().item() / n if n else None,
        n,
        (left & ~right).sum().item(),
        (~left & right).sum().item(),
    )


def _saved_rates(run: dict, entry: dict, metric: str) -> tuple:
    """Use the available aggregate statistics in older sweep files."""
    if metric == "accuracy_drop":
        return run.get("baseline_accuracy"), entry.get("accuracy"), entry.get("accuracy_drop")
    steps = entry.get("step_accuracy_drop", {})
    base, ablated = run.get("baseline_step_accuracy", {}), entry.get("step_accuracy", {})
    if metric.startswith("step:"):
        key = metric[5:]
        return base.get(key), ablated.get(key), steps.get(key)
    return tuple(sum(values.values()) / len(values) if values else None for values in (base, ablated, steps))


def _percent(value: float | None) -> str:
    """A rate as a percentage with two decimals, or "—" when it is missing or undefined."""
    return "—" if value is None or not math.isfinite(value) else f"{100 * value:.2f}"


def _count(value: int | None) -> str:
    """A count as text, or "—" when the file doesn't record it."""
    return "—" if value is None else str(value)


def _subsets(run: dict, group_by: str | None) -> dict:
    """The table's prompt subsets: {"all": every prompt}, or the prompt indices for each value of metadata[group_by].

    Values are compared as JSON, so lists and dicts work too; prompts without the field go under "(missing)".
    """
    if group_by is None:
        return {"all": slice(None)}
    groups = defaultdict(list)
    for i, row in enumerate(run["baseline"]):
        metadata = row["metadata"]
        key = (
            json.dumps(metadata[group_by], sort_keys=True, ensure_ascii=False) if group_by in metadata else "(missing)"
        )
        groups[key].append(i)
    if set(groups) == {"(missing)"}:
        raise ValueError(f"No baseline prompt has metadata field {group_by!r}")
    return groups


def _print_sweep_summary(label: str, run: dict) -> None:
    """Summarize whole-answer accuracy over individual components, counting joint groups separately."""
    meta = run.get("metadata", {})
    before = run.get("baseline_correct")
    if before is not None:
        n = len(before)
        baseline = f"{int(whole_answer_correct(before).sum())}/{n}"
    else:
        n = meta.get("num_prompts", len(run["baseline"]) if "baseline" in run else None)
        baseline = _percent(run.get("baseline_accuracy"))
        if baseline != "—":
            baseline += "%"
    components = run["ablations"]
    drops = [a["accuracy_drop"] for a in components if math.isfinite(a["accuracy_drop"])]
    details = [f"{_count(n)} prompts", f"baseline {baseline}"]
    if "ablation_type" in meta:
        details.append(f"{meta['ablation_type']} ablation")
    if "ablation_position" in meta:
        details.append(f"position {meta['ablation_position']}")
    details.append(f"{len(components)} components")
    if run.get("joint_ablations"):
        details.append(f"{len(run['joint_ablations'])} joint groups")
    print(f"{label} · " + " · ".join(details))
    decreased = sum(drop > 0 for drop in drops)
    equal = sum(drop == 0 for drop in drops)
    increased = sum(drop < 0 for drop in drops)
    outcome = f"decreased for {decreased}, stayed equal for {equal}, increased for {increased}"
    if len(drops) < len(components):
        outcome += f", unavailable for {len(components) - len(drops)}"
    print(f"Whole-answer accuracy across individual components: {outcome}.")


def _report_row(
    run: dict, entry: dict, metric: str, indices: slice | list[int], grouped: bool, show_steps: bool
) -> tuple[float | None, list[str]]:
    """Format scores and optional per-step losses for one intervention on one subset."""
    before = run.get("baseline_correct")
    steps = run.get("metadata", {}).get("step_names", [])
    per_step = []
    n = loss = gain = None
    if before is not None and "correct" in entry:
        before, after = before[indices], entry["correct"][indices]
        a, b, n, loss, gain = _summarize(before, after, metric, steps)
        drop = None if a is None else a - b
        if show_steps:
            losses = ((before == 1) & (after == 0)).sum(0).tolist()
            eligible = (before != NOT_APPLICABLE).sum(0).tolist()
            per_step = [f"{lost}/{total}" for lost, total in zip(losses, eligible, strict=True)]
    elif grouped:
        raise ValueError("Grouping requires saved per-prompt correctness matrices")
    else:
        a, b, drop = _saved_rates(run, entry, metric)
        if show_steps:
            per_step = ["—"] * len(steps)
    return drop, [_count(n), _percent(a), _percent(b), _percent(drop), _count(loss), _count(gain), *per_step]


def print_ablation_report(
    label: str, run: dict, metric: str, group_by: str | None, sort_by: str = "saved", show_steps: bool = False
) -> None:
    """Print the sweep summary and all component/group effects before releasing the per-prompt tensors."""
    _print_sweep_summary(label, run)
    steps = run.get("metadata", {}).get("step_names", [])
    table = Table(
        Column("Component", overflow="fold"),
        Column(group_by or "Subset", overflow="fold"),
        "N",
        "Base %",
        "Ablated %",
        "Drop pp",
        "Lost",
        "Gained",
        title=f"{label} · {metric}",
        caption="Lost counts right → wrong. Gained counts wrong → right.",
    )
    if show_steps and steps:
        for step in steps:
            table.add_column(f"{step} lost")
        table.caption += " Step columns show losses / eligible prompts at each teacher-forced step."
    elif show_steps:
        print("This file has no recorded answer steps.")
    subsets = _subsets(run, group_by)
    rows = []
    for entry in [*run["ablations"], *run.get("joint_ablations", [])]:
        component = (
            f"group {entry['group']}"
            if "group" in entry
            else neuron_label(entry["layer_idx"], entry["type"], entry["local_idx"])
        )
        for subset, indices in subsets.items():
            drop, cells = _report_row(run, entry, metric, indices, group_by is not None, show_steps and bool(steps))
            order = drop if drop is not None and math.isfinite(drop) else -math.inf
            rows.append((order, [component, subset, *cells]))
    if sort_by == "drop":
        rows.sort(key=lambda row: row[0], reverse=True)
    for _, cells in rows:
        table.add_row(*cells)
    print_table(table)
