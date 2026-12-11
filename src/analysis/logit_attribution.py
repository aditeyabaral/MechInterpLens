"""Direct logit attribution: how much does each head and MLP push the model towards the correct token?

    python src/analysis/logit_attribution.py -m saved_models <a .pt from main.py> [--step 0] [--output plots]

The logits are (up to the final layer norm) a sum of what every component writes into the residual
stream. With the layer norm's scale frozen at its value on each prompt, that sum is linear, so each
attention head's output and each layer's MLP output gets a share of the correct token's logit: its
DIRECT effect. The script feeds each prompt with the first --step tokens of its ground-truth answer
(teacher forcing, as the sweeps do) and measures every component's share of the logit of answer token
--step (--step equal to the answer's length scores the <eos> after it). It prints the mean and standard
deviation over the prompts and draws them as bars.

A large share means the component writes the answer itself. A component whose ablation breaks the
answer but whose share is near 0 matters INDIRECTLY: it writes something that later components read.
The prompts and answers come from the "baseline" rows of any file main.py saves (a capture or a
sweep), so every prompt needs an "answer" in its metadata. The final norm is taken to be a LayerNorm, as
in GPT-2 and every model src/train/ builds (an RMSNorm does not centre). See docs/06_after-the-sweep.md
(direct logit attribution).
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
    parser = argparse.ArgumentParser(description="Direct logit attribution to the correct answer token.")
    parser.add_argument(
        "--model-path", "-m", type=str, required=True, help="HuggingFace repo or local path to the model."
    )
    parser.add_argument("path", help="A .pt file from main.py (capture or intervention); its prompts are used.")
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Which answer token to attribute: 0 (the first, the default), 1, ...; the answer's length means "
        "the <eos> after it. Prompts whose answer has no such token are skipped.",
    )
    parser.add_argument("--output", "-o", default="plots", help="Directory to write the figure into.")
    args = parser.parse_args()
    if args.step < 0:
        parser.error("--step must be 0 or more")

    torch.set_grad_enabled(False)
    model = load_model(args.model_path)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    labels = [f"L{layer}A{head}" for layer in range(n_layers) for head in range(n_heads)]
    labels += [f"L{layer} MLP" for layer in range(n_layers)]
    names = [f"blocks.{layer}.attn.hook_z" for layer in range(n_layers)]
    names += [f"blocks.{layer}.hook_mlp_out" for layer in range(n_layers)] + ["ln_final.hook_scale"]

    effects = []
    for row in torch.load(args.path, map_location="cpu", weights_only=False)["baseline"]:
        if "answer" not in row["metadata"]:
            raise SystemExit("Every prompt's metadata needs an 'answer' (see PromptDataset.generate_prompts)")
        # The answer as training tokenized it, then <eos> (as build_teacher_forced_batches in src/inference.py).
        targets = model.tokenizer(row["metadata"]["answer"], add_special_tokens=False)["input_ids"]
        targets.append(model.tokenizer.eos_token_id)
        if args.step >= len(targets):
            continue
        prompt = model.to_tokens(row["prompt"])[0].cpu()
        tokens = torch.cat([prompt, torch.tensor(targets[: args.step], dtype=prompt.dtype)])
        _, cache = model.run_with_cache(tokens[None].to(model.cfg.device), names_filter=names)
        # The final layer norm centres the residual stream, divides by its scale and multiplies by a weight;
        # with the scale frozen at its value in this run, that is linear, so each component's share adds up.
        scale = cache["ln_final.hook_scale"][0, -1]
        direction = model.ln_final.w * model.W_U[:, targets[args.step]]  # [d_model]
        outputs = [
            cache[f"blocks.{layer}.attn.hook_z"][0, -1, head] @ model.W_O[layer, head]
            for layer in range(n_layers)
            for head in range(n_heads)
        ]
        outputs += [cache[f"blocks.{layer}.hook_mlp_out"][0, -1] for layer in range(n_layers)]
        effects.append(torch.stack([((output - output.mean()) / scale) @ direction for output in outputs]).cpu())
    if not effects:
        raise SystemExit(f"No prompt in {args.path} has an answer token at --step {args.step}")
    effects = torch.stack(effects)  # [prompts, components]

    table = Table(
        "Component", "Mean", "Std", title=f"Direct effect on answer token {args.step} ({len(effects)} prompts)"
    )
    for label, mean, std in zip(labels, effects.mean(0), effects.std(0)):
        table.add_row(label, f"{mean:+.2f}", f"{std:.2f}")
    print_table(table)

    fig, ax = plt.subplots(figsize=(1 + 0.5 * len(labels), 3.5))
    ax.bar(labels, effects.mean(0), yerr=effects.std(0), color="tab:blue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set(ylabel="direct effect on the logit", title=f"Direct logit attribution to answer token {args.step}")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_dir / f"logit_attribution_step{args.step}.png", dpi=150)
