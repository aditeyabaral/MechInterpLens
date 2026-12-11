"""Draw one attention head's pattern on a prompt: which tokens does each position read from?

    python src/analysis/attention.py -m saved_models --prompt "47+85=" --layer 0 --head 1 [--output plots]

A head's attention pattern says, for each position (a query), how much of what the head writes there
it takes from each earlier position (a key); each row sums to 1. A head that a sweep marked as
important usually moves information from somewhere to where the answer is written, and its pattern
shows from where. The pattern is drawn as a heatmap (rows: positions, columns: where each looks), and
the positions most attended to are printed for each position in --queries.

The prompt can include part of the answer (e.g. "47+85=2") to see what the head reads while the model
writes a later answer token. One prompt is an example, not a measurement: check a few before drawing a
conclusion. See docs/06_after-the-sweep.md (attention patterns).
"""

import argparse
import sys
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
from utils.plotting import save_figure  # noqa: E402
from utils.tables import print_table  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw one attention head's pattern on a prompt.")
    parser.add_argument(
        "--model-path", "-m", type=str, required=True, help="HuggingFace repo or local path to the model."
    )
    parser.add_argument("--prompt", required=True, help="The text to run, tokenized as main.py tokenizes prompts.")
    parser.add_argument("--layer", type=int, required=True, help="The head's layer.")
    parser.add_argument("--head", type=int, required=True, help="The head's index within --layer.")
    parser.add_argument(
        "--queries",
        type=int,
        nargs="+",
        default=[-1],
        help="Token positions to print the most-attended positions for; negative counts from the end. "
        "Defaults to -1, the last token, which predicts the next one.",
    )
    parser.add_argument("--top", type=int, default=3, help="How many attended positions to print per query (3).")
    parser.add_argument("--output", "-o", default="plots", help="Directory to write the figure into.")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    model = load_model(args.model_path)
    _, cache = model.run_with_cache(model.to_tokens(args.prompt))
    tokens = model.to_str_tokens(args.prompt)
    pattern = cache[f"blocks.{args.layer}.attn.hook_pattern"][0, args.head].cpu()  # [query position, key position]
    name = f"L{args.layer}A{args.head}"

    table = Table("Position", "Token", "Attends most to")
    for query in args.queries:
        if not -len(tokens) <= query < len(tokens):
            parser.error(f"--queries {query} is outside the prompt's {len(tokens)} tokens")
        query %= len(tokens)
        # A position only attends to itself and earlier ones; later ones are masked (weight 0).
        top = pattern[query, : query + 1].argsort(descending=True)[: args.top].tolist()
        table.add_row(
            str(query), repr(tokens[query]), ", ".join(f"{tokens[k]!r} at {k} ({pattern[query, k]:.2f})" for k in top)
        )
    table.title = f"{name} on {args.prompt!r}"
    print_table(table)

    labels = [token.replace("\n", "\\n") for token in tokens]  # show a newline token as \n
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(tokens), 0.6 + 0.6 * len(tokens)))
    ax.imshow(pattern, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tokens)), labels)
    ax.set_yticks(range(len(tokens)), labels)
    ax.set(xlabel="attends to", ylabel="position", title=f"{name} attention on {args.prompt!r}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_dir / f"attention_{name}.png", dpi=150)
