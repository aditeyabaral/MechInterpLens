"""Paired activation patching: copy one component's activation from a donor prompt into a recipient prompt.

    python src/patch.py -m saved_models --site head --layer 0 --index 1 --output patches.pt

The pairs come from PromptDataset.generate_pairs (src/utils/dataset.py), which you write for your
research question: two prompts that differ in the one thing you want to test. For each pair, the
component's activation at the donor position (--donor-position) replaces its activation at the recipient
position (--recipient-position), and the recipient is answered greedily with that patch in place. The
donor and recipient are also answered unpatched, so each saved row compares three predictions. Positions
are "last_prompt_token" or a name returned by find_positions_of_interest (src/inference.py). See
docs/03_analysing-a-model.md (Patching between prompts) and docs/04_outputs.md for the saved format.
"""

import argparse
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.table import Table
from tqdm.auto import tqdm
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge

from inference import resolve_prompt_position
from model import load_model
from train.scoring import is_correct
from utils.dataset import PromptDataset
from utils.tables import print_table


def _greedy(
    model: TransformerBridge, tokens: torch.Tensor, limit: int, hooks: list, expected: str | None
) -> dict[str, Any]:
    """Decode greedily, re-running the full prefix so the patched prompt site is active at every prediction.

    Returns:
        {"token_ids", "text", "logits" [n_generated, vocab], "expected_answer", "correct"}: correct is
        None without an expected answer, else whether the exact answer tokens and <eos> were generated.
    """
    ids, scores = [], []
    for _ in range(limit):
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)[0, -1]
        next_id = int(logits.argmax().item())
        ids.append(next_id)
        scores.append(logits.detach().cpu().clone())
        if next_id == model.tokenizer.eos_token_id:
            break
        tokens = torch.cat((tokens, tokens.new_tensor([[next_id]])), dim=1)
    correct = None
    if expected is not None:
        answer_ids = model.tokenizer(expected, add_special_tokens=False)["input_ids"]
        correct = is_correct(ids, answer_ids, model.tokenizer.eos_token_id)
    return {
        "token_ids": ids,
        "text": model.tokenizer.decode(ids),
        "logits": torch.stack(scores),
        "expected_answer": expected,
        "correct": correct,
    }


@torch.inference_mode()
def patch_pair(
    model: TransformerBridge,
    pair: dict,
    layer: int,
    site: str,
    index: int | None,
    donor_position: str,
    recipient_position: str,
    max_new_tokens: int,
) -> dict:
    """Copy a head output, MLP neuron, or post-block residual between named prompt positions.

    Args:
        model: The TransformerLens bridge.
        pair: One entry from PromptDataset.generate_pairs: {"donor", "recipient", optional "expected_answer"}.
        layer: The layer of the patched component (--layer).
        site: "head", "mlp" or "residual" (--site).
        index: The head or MLP neuron within the layer; None for "residual" (--index).
        donor_position: The donor token to copy from (--donor-position, see resolve_prompt_position).
        recipient_position: The recipient token to write to (--recipient-position).
        max_new_tokens: Maximum tokens generated per prediction.

    Returns:
        {"pair", "donor_index", "recipient_index", "donor", "recipient", "patched"}: the resolved token
        indices and the three greedy predictions (see _greedy), the last with the patch in place.
    """
    if not 0 <= layer < model.cfg.n_layers:
        raise ValueError(f"--layer must be in [0, {model.cfg.n_layers})")
    if site == "residual" and index is None:
        suffix, component = "hook_resid_post", slice(None)
    elif site == "head" and index is not None and 0 <= index < model.cfg.n_heads:
        suffix, component = "attn.hook_z", index
    elif site == "mlp" and index is not None and 0 <= index < model.cfg.d_mlp:
        suffix, component = "mlp.hook_post", index
    else:
        raise ValueError("Specify a valid --index for head/mlp, or omit it for residual")
    name = f"blocks.{layer}.{suffix}"
    donor, recipient = pair["donor"], pair["recipient"]
    source, target = model.to_tokens(donor["prompt"]), model.to_tokens(recipient["prompt"])
    src = resolve_prompt_position(model, donor, donor_position, source.shape[1])
    dst = resolve_prompt_position(model, recipient, recipient_position, target.shape[1])
    if src is None:
        raise ValueError(f"Donor position {donor_position!r} is missing from prompt {donor['prompt']!r}")
    if dst is None:
        raise ValueError(f"Recipient position {recipient_position!r} is missing from prompt {recipient['prompt']!r}")
    _, cache = model.run_with_cache(source, names_filter=[name])
    value = cache[name][:, src, component].clone()

    def patch(act: torch.Tensor, hook: HookPoint) -> torch.Tensor:
        act[:, dst, component] = value
        return act

    return {
        "pair": pair,
        "donor_index": src,
        "recipient_index": dst,
        "donor": _greedy(model, source, max_new_tokens, [], donor.get("metadata", {}).get("answer")),
        "recipient": _greedy(model, target, max_new_tokens, [], recipient.get("metadata", {}).get("answer")),
        "patched": _greedy(model, target, max_new_tokens, [(name, patch)], pair.get("expected_answer")),
    }


def _print_summary(rows: list[dict], args: argparse.Namespace) -> None:
    """Print how often each of the three predictions was right, and how often the patch changed the answer.

    Args:
        rows: The patch_pair results, one per pair.
        args: The parsed CLI arguments (they name the patched component and positions in the title).
    """
    component = f"L{args.layer} {args.site}" + ("" if args.index is None else f" {args.index}")
    print(f"{component} · donor {args.donor_position} -> recipient {args.recipient_position} · {len(rows)} pairs")
    table = Table("Prediction", "Scored against", "Correct")
    for side, target in (
        ("donor", "donor answer"),
        ("recipient", "recipient answer"),
        ("patched", "expected_answer"),
    ):
        scored = [row[side]["correct"] for row in rows if row[side]["correct"] is not None]
        table.add_row(side, target, f"{sum(scored)}/{len(scored)}" if scored else "not scored")
    print_table(table)
    changed = sum(row["patched"]["token_ids"] != row["recipient"]["token_ids"] for row in rows)
    print(f"The patch changed the recipient's output on {changed}/{len(rows)} pairs.")


def main(argv: Sequence[str] | None = None) -> None:
    """Run paired activation patching on a saved toy model."""
    parser = argparse.ArgumentParser(description="Patch a component between donor and recipient prompts.")
    parser.add_argument(
        "--model-path", "-m", type=str, required=True, help="HuggingFace repo or local path to the model."
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=100,
        help="Number of pairs to build with PromptDataset.generate_pairs. Defaults to 100.",
    )
    parser.add_argument(
        "--site",
        choices=("head", "mlp", "residual"),
        required=True,
        help="What to patch: 'head' (one attention head's output, blocks.L.attn.hook_z), 'mlp' (one MLP "
        "neuron, blocks.L.mlp.hook_post) or 'residual' (the whole residual stream after block L).",
    )
    parser.add_argument("--layer", type=int, required=True, help="The layer of the patched component.")
    parser.add_argument(
        "--index", type=int, help="The head or MLP neuron index within --layer. Omit it for --site residual."
    )
    parser.add_argument(
        "--donor-position",
        default="last_prompt_token",
        help="Copy from this token in the donor prompt. Defaults to 'last_prompt_token'. "
        "For a custom position, pass a name returned by find_positions_of_interest() in src/inference.py.",
    )
    parser.add_argument(
        "--recipient-position",
        default="last_prompt_token",
        help="Write to this token in the recipient prompt. Defaults to 'last_prompt_token'. "
        "A custom name is resolved on the recipient independently of the donor.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
        help="Maximum tokens to generate per prediction; leave room for the answer and <eos>. Defaults to 16.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility. Defaults to 42.")
    parser.add_argument("--output", type=Path, required=True, help="Path of the output .pt file.")
    args = parser.parse_args(argv)
    if args.num_pairs < 1 or args.max_new_tokens < 1:
        parser.error("--num-pairs and --max-new-tokens must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = load_model(args.model_path)
    print(f"Device: {model.cfg.device}")
    pairs = PromptDataset.generate_pairs(args.num_pairs)
    rows = [
        patch_pair(
            model,
            pair,
            args.layer,
            args.site,
            args.index,
            args.donor_position,
            args.recipient_position,
            args.max_new_tokens,
        )
        for pair in tqdm(pairs, desc="Patching pairs")
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"patches": rows, "metadata": {**vars(args), "output": str(args.output), "device": str(model.cfg.device)}},
        args.output,
    )
    _print_summary(rows, args)
    print(f"Saved {len(rows)} pairs to {args.output}")


if __name__ == "__main__":
    main()
