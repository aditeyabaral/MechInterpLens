"""Prompt dataset for inference: builds the prompts that main.py runs the model on.

A "prompt" is just the input string you feed the model. The model reads it, generates a
continuation, and we capture its internal activations while it does so. So your prompts ARE
your experiment: they decide what behaviour you get to study. This file is where you define them.

You implement `PromptDataset.generate_prompts`. A small self-contained example (two-digit
addition) is shown in comments -- uncomment it to see the pipeline run, then replace it with
prompts for your own task.
"""


class PromptDataset:
    """A collection of prompts to run activation-extraction inference on.

    `inference.run` iterates over `self.prompts`, a list of {"prompt": str, "metadata": dict}
    entries; that is the only interface the rest of the pipeline relies on. "prompt" is the string
    fed to the model; "metadata" is an optional free-form dict that can carry that prompt's ground truth
    (e.g. the operands and correct answer). It's passed straight through to each result row. The
    pipeline reads only its "answer" (the correct answer as text), which scoring compares the model's
    output against; everything else is yours.
    """

    def __init__(self) -> None:
        """Initialize an empty dataset."""
        self.prompts: list[dict] = []

    def __len__(self) -> int:
        """Return the number of prompts in the dataset."""
        return len(self.prompts)

    @classmethod
    def generate_prompts(cls, num_prompts: int) -> "PromptDataset":
        """Build the list of prompts to run inference on.

        Args:
            num_prompts: How many prompts to generate (comes from `--num-prompts`).

        Returns:
            A PromptDataset whose `.prompts` is a list of `num_prompts` {"prompt": str,
            "metadata": dict} entries.
        """
        # ----------------------------------------------------------------------------------- #
        # TODO: build your prompts and append each one to `instance.prompts` as a dict
        #     {"prompt": <string>, "metadata": <dict of ground truth>}.
        #
        # WHAT a prompt should be:
        #   The model continues whatever you give it, so end the prompt right where you want the
        #   answer to begin. For arithmetic you'd end with "47+85=" so the model produces the sum
        #   (the example below writes it ones digit first: "231").
        #   Whatever the model then generates is parsed by find_answer_span in src/inference.py.
        #
        # WHAT metadata is for:
        #   A free-form dict of that prompt's ground truth (e.g. {"a": 7, "b": 5, "answer": "12"}).
        #   It's copied verbatim onto the result row, so downstream code (scoring, lasso.py) can
        #   compare the model's output against the truth. The pipeline itself reads only "answer"
        #   (the correct answer as text): baseline accuracy and the ablation sweep are
        #   scored against it, and the sweep needs it on every prompt. Everything else is yours.
        #
        # FEW-SHOT prompting (optional):
        #   You can show a few solved examples ("shots") before the real question, separated by
        #   newlines, so the model can infer the rule from them. A model trained from scratch on one
        #   task (like the example below) gains nothing from them, and they add tokens to analyse;
        #   they help when one model is asked to do several tasks.
        #
        # TIPS:
        #   - Keep answers short (a few tokens at most) so the analysis is clean.
        #   - Use a fixed random seed (main.py already seeds RNGs) so runs are reproducible.
        #   - For a model you trained yourself, prefer questions it never trained on: a model is
        #     easiest to study on questions it has learned to GENERALISE to, not ones it may have
        #     memorised. One way is to load your dataset's validation split (datasets.load_dataset)
        #     and turn its rows into prompts.
        #   - If your task needs extra knobs (operator, number of shots, digit count, ...), add
        #     them as CLI arguments in src/utils/parser.py and as parameters to this method,
        #     then pass them through from src/main.py.
        # ----------------------------------------------------------------------------------- #
        #
        # Example (two-digit addition, operands zero-padded, answer ones digit first, as in
        # src/train/create_dataset.py's example) -- uncomment to run the pipeline, then replace:
        #
        #     import random
        #     instance = cls()
        #     for _ in range(num_prompts):
        #         a, b = random.randint(0, 99), random.randint(0, 99)
        #         instance.prompts.append(
        #             {
        #                 "prompt": f"{a:02}+{b:02}=",          # e.g. "07+85=", answer to come
        #                 "metadata": {
        #                     "a": a,
        #                     "b": b,
        #                     "sum": a + b,  # a number to group activations by (src/analysis/neuron.py --by sum)
        #                     "answer": str(a + b)[::-1],
        #                     "carry": a % 10 + b % 10 >= 10,
        #                 },
        #             }
        #         )
        #     return instance
        #
        # ----------------------------------------------------------------------------------- #
        raise NotImplementedError("Implement PromptDataset.generate_prompts() -- see the example in comments.")

    @classmethod
    def generate_pairs(cls, num_pairs: int) -> list[dict]:
        """Build the prompt pairs used by src/patch.py for a paired activation-patching experiment.

        Args:
            num_pairs: Number of donor/recipient pairs to construct (`--num-pairs`). Each pair
                produces two ordinary predictions and one prediction on the patched recipient.

        Returns:
            A list of `num_pairs` dicts, in the order they should appear in the results.
            Each dict has a `"donor"` and a `"recipient"`. Each side has a `"prompt"` string
            and may have its own `"metadata"` dict, just like an entry from generate_prompts.
            The optional top-level `"expected_answer"` is the predicted answer after patching.
        """
        # ----------------------------------------------------------------------------------- #
        # TODO (paired patching only): choose two prompts and predict what transferring an
        # activation between them should do. Return the list of pairs directly.
        #
        # The DONOR supplies the activation. The RECIPIENT is the prompt the model answers
        # with that activation inserted. Write both prompts in the format your model saw in
        # training, ending where generation should begin. For a controlled contrast, keep
        # everything else the same (including any few-shot examples) and vary the input you want
        # to study.
        #
        # Each side's metadata["answer"] scores its ordinary prediction. The pair's
        # expected_answer scores the patched recipient. Supply these as strings, e.g. "12".
        # Scoring requires the exact answer tokens followed by EOS, so leave room for both
        # in --max-new-tokens. You may omit any answer whose prediction you only want to
        # inspect: patch.py still saves its generated tokens and logits, with correct=None.
        #
        # Choose the component and token positions on the patch.py command line. The default
        # last_prompt_token picks the last token independently on each side (the final "=" below).
        # For a task-defined position, return its index from find_positions_of_interest in
        # src/inference.py. Its metadata argument is the metadata for that side of the pair.
        # A self-patch control uses the same prompt and position on both sides: the recipient
        # and patched predictions should agree, including their logits up to numerical precision.
        # ----------------------------------------------------------------------------------- #
        #
        # Example (paired two-digit addition, as in generate_prompts) -- uncomment to try:
        #
        #     import random
        #
        #     pairs = []
        #     for _ in range(num_pairs):
        #         a = random.randint(0, 99)                     # the first operand, shared
        #         donor_b, recipient_b = random.sample(range(100), 2)  # two different second operands
        #         pairs.append({
        #             "donor": {
        #                 "prompt": f"{a:02}+{donor_b:02}=",
        #                 "metadata": {"a": a, "b": donor_b, "answer": str(a + donor_b)[::-1]},
        #             },
        #             "recipient": {
        #                 "prompt": f"{a:02}+{recipient_b:02}=",
        #                 "metadata": {"a": a, "b": recipient_b, "answer": str(a + recipient_b)[::-1]},
        #             },
        #             "expected_answer": str(a + donor_b)[::-1],
        #         })
        #     return pairs
        #
        # For donor "47+85=" and recipient "47+21=", the ordinary answers are "231" and "86"
        # (132 and 68, ones digit first). If the patch transfers the second operand, the recipient
        # should now produce "231". Copying the donor's whole answer makes the same prediction on
        # this pair. To tell those hypotheses apart, try donating from "47+85=" to "30+12=":
        # transferring just the second operand predicts "511" (115), whereas transferring the
        # donor answer predicts "231".
        #
        # ----------------------------------------------------------------------------------- #
        raise NotImplementedError(
            "Implement generate_pairs() for your patching experiment -- see the example in comments."
        )
