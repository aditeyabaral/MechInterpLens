"""What makes one MLP neuron fire: its activation at each position, and against the prompts' metadata.

    python src/analysis/neuron.py -m saved_models <capture .pt> --layer 1 --neuron 13 [--by sum] [--color-by carry]

Two views of the neuron over the prompts of a capture (main.py --capture-activations):

  BY POSITION (top panel): the neuron's average activation at every token of the prompt followed by its
  ground-truth answer, from one forward pass per prompt. Positions are counted from the end of the prompt
  (-1 is the last prompt token, answer_0 the answer's first token), so prompts of different lengths line
  up where the answer begins; each tick also shows the token there in one example (the first of the longest
  prompts with their answers). A neuron that is silent
  where the answer is worked out but active elsewhere is a warning for mean ablation, which adds its
  average there.

  BY METADATA (--by KEY, one panel per --positions name): the activation the capture recorded at that
  position, one point per prompt, against the prompt's metadata[KEY]. Numbers are drawn as a scatter (its
  points coloured by a second key with --color-by) and printed as the mean per value, or per range of
  values when there are more than 10 (--bin-width sets the range); anything else (a bool, a category) is
  drawn and printed as the mean per value.

A neuron can mix several features (superposition), so a clean pattern is a find, not a guarantee. See
docs/06_after-the-sweep.md (inspecting a neuron).
"""

import argparse
import math
import sys
from numbers import Number
from pathlib import Path

import matplotlib
import torch
from rich.table import Table

matplotlib.use("Agg")  # headless backend: render to a file without a display server
import matplotlib.pyplot as plt  # noqa: E402

# This script lives in src/analysis/; put src/ on the import path so model.py and utils.* resolve when run from
# the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import load_model  # noqa: E402
from utils.plotting import categorical_color_map, save_figure  # noqa: E402
from utils.tables import print_table  # noqa: E402


def _by_metadata(keys: list, values: list[float], bin_width: float | None) -> dict[str, list[float]]:
    """Activations grouped by metadata value, or for numbers by range.

    Numbers go into ranges bin_width wide when it is given, or when there are more than 10 distinct ones (then
    about 10 ranges of a round width: 1, 2 or 5 times a power of ten).
    """
    numeric = all(isinstance(key, Number) and not isinstance(key, bool) for key in keys)
    groups: dict[str, list[float]] = {}
    if not numeric or (bin_width is None and len(set(keys)) <= 10):
        for key, value in sorted(zip(keys, values), key=lambda pair: str(pair[0]) if not numeric else pair[0]):
            groups.setdefault(str(key), []).append(value)
        return groups
    if bin_width is None:
        raw = (max(keys) - min(keys)) / 10
        magnitude = 10 ** math.floor(math.log10(raw))
        bin_width = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    integers = all(isinstance(key, int) for key in keys) and float(bin_width).is_integer()
    for key, value in sorted(zip(keys, values)):
        start = math.floor(key / bin_width) * bin_width
        end = start + bin_width - 1 if integers else start + bin_width  # integer ranges include both ends
        groups.setdefault(f"{start:g} to {end:g}", []).append(value)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="What makes one MLP neuron fire.")
    parser.add_argument(
        "--model-path", "-m", type=str, required=True, help="HuggingFace repo or local path to the model."
    )
    parser.add_argument("path", help="A capture .pt from main.py --capture-activations.")
    parser.add_argument("--layer", type=int, required=True, help="The neuron's layer.")
    parser.add_argument("--neuron", type=int, required=True, help="The neuron's index within --layer.")
    parser.add_argument("--by", help="A metadata key to plot the activation against, e.g. a number or a category.")
    parser.add_argument(
        "--color-by",
        help="A metadata key to colour the scatter's points by, e.g. a bool or a category (numeric --by only).",
    )
    parser.add_argument(
        "--positions",
        nargs="+",
        default=["answer_0"],
        help="Captured positions to plot against --by: answer_0, answer_1, ... or a find_positions_of_interest "
        "name. Defaults to answer_0.",
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        help="Group a numeric --by into ranges this wide in the printed table (e.g. 10). By default, numbers with "
        "more than 10 distinct values go into about 10 ranges of a round width.",
    )
    parser.add_argument("--output", "-o", default="plots", help="Directory to write the figure into.")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model = load_model(args.model_path)
    rows = torch.load(args.path, map_location="cpu", weights_only=False)["baseline"]
    name = f"L{args.layer}MLP{args.neuron}"

    # By position, counted from the end of the prompt.
    by_offset: dict[int, list[float]] = {}
    example: dict[int, str] = {}  # one prompt with its answer, by offset, to label the positions
    if any("answer" not in row["metadata"] for row in rows):
        raise SystemExit("Every prompt's metadata needs an 'answer' (see PromptDataset.generate_prompts)")
    for row in rows:
        prompt = model.to_tokens(row["prompt"])[0].cpu()
        answer = model.tokenizer(row["metadata"]["answer"], add_special_tokens=False)["input_ids"]
        tokens = torch.cat([prompt, torch.tensor(answer, dtype=prompt.dtype)])
        hook = f"blocks.{args.layer}.mlp.hook_post"
        _, cache = model.run_with_cache(tokens[None].to(model.cfg.device), names_filter=hook)
        for position, value in enumerate(cache[hook][0, :, args.neuron].tolist()):
            by_offset.setdefault(position - len(prompt), []).append(value)
        if len(tokens) > len(example):
            example = {i - len(prompt): model.tokenizer.decode(token) for i, token in enumerate(tokens)}
    offsets = sorted(by_offset)
    labels = [f"answer_{offset}" if offset >= 0 else str(offset) for offset in offsets]
    # The example token at each position (blank where the example, a shorter prompt, has none).
    shown = [repr(example[offset]) if offset in example else "" for offset in offsets]
    means = [sum(by_offset[offset]) / len(by_offset[offset]) for offset in offsets]
    table = Table("Position", "Example token", "Mean", "Prompts", title=f"{name} by position")
    for label, token, offset, mean in zip(labels, shown, offsets, means):
        table.add_row(label, token, f"{mean:+.2f}", str(len(by_offset[offset])))
    print_table(table)

    panels = [["position"] * len(args.positions)]
    if args.by:
        panels.append(args.positions)
    fig, axes = plt.subplot_mosaic(panels, figsize=(max(7, 1 + 0.9 * len(offsets)), 3.5 * len(panels)))
    axes["position"].bar(range(len(offsets)), means)
    axes["position"].set_xticks(range(len(offsets)), [f"{label}\n{token}" for label, token in zip(labels, shown)])
    axes["position"].set(title=f"{name}: average activation at each position", ylabel="activation")

    # Against the metadata, at each captured position.
    for position in args.positions if args.by else []:
        recorded = [row for row in rows if position in row["result"].get("activations", {})]
        if not recorded:
            raise SystemExit(f"No activations at {position!r} in {args.path}; capture with --capture-activations")
        for key in [args.by, args.color_by] if args.color_by else [args.by]:
            if any(key not in row["metadata"] for row in recorded):
                raise SystemExit(f"Not every prompt's metadata has {key!r} (see PromptDataset.generate_prompts)")
        keys = [row["metadata"][args.by] for row in recorded]
        values = [row["result"]["activations"][position][args.layer]["mlp"][args.neuron].item() for row in recorded]
        table = Table(args.by, "Mean", "Prompts", title=f"{name} at {position} by {args.by}")
        groups = _by_metadata(keys, values, args.bin_width)
        for group, members in groups.items():
            table.add_row(group, f"{sum(members) / len(members):+.2f}", str(len(members)))
        print_table(table)
        ax = axes[position]
        if all(isinstance(key, Number) and not isinstance(key, bool) for key in keys):
            hues = [row["metadata"][args.color_by] if args.color_by else None for row in recorded]
            for hue, colour in categorical_color_map(sorted(set(hues), key=str)).items():
                points = [(key, value) for key, value, h in zip(keys, values, hues) if h == hue]
                ax.scatter(*zip(*points), s=12, color=colour, label=str(hue))
            if args.color_by:
                ax.legend(title=args.color_by)
        else:
            ax.bar(list(groups), [sum(members) / len(members) for members in groups.values()])
        ax.set(title=f"{name} at {position}", xlabel=args.by, ylabel="activation")

    fig.tight_layout()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_dir / f"neuron_{name}.png", dpi=150)
