"""Turns a conversation dataset into the only thing the benchmark needs from it: a table of
(prompt_length, output_length) token-count pairs.

The engine generates random token identifiers, so the text itself is irrelevant -- what the
workload has to reproduce is the joint distribution of input and output lengths, which is
what drives KV footprint, preemption, and queueing. Running this once writes a small CSV
that can be committed, so neither the multi-hundred-megabyte source file nor a tokenizer is
needed at benchmark time.

Lengths are written unfiltered apart from dropping degenerate turns; capping belongs to the
benchmark, which knows the model's position limit.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

from tokenizers import Tokenizer

TOKENIZE_CHUNK_SIZE = 4096


def load_tokenizer(reference: str) -> Tokenizer:
    """
    Resolves a tokenizer from either a local `tokenizer.json` or a Hugging Face repository
    identifier, downloading in the latter case.

    @param reference: Filesystem path to a tokenizer file, or a hub repository identifier.
    @return: Loaded tokenizer.
    """
    path = pathlib.Path(reference)
    if path.is_file():
        return Tokenizer.from_file(str(path))
    return Tokenizer.from_pretrained(reference)


def count_tokens(tokenizer: Tokenizer, texts: list[str]) -> list[int]:
    """
    Tokenizes in chunks so a large dataset does not hold every encoding in memory at once.

    @param tokenizer: Tokenizer to count with.
    @param texts: Strings to measure, in order.
    @return: Token count per string, in the same order.
    """
    counts = []
    for start in range(0, len(texts), TOKENIZE_CHUNK_SIZE):
        chunk = texts[start : start + TOKENIZE_CHUNK_SIZE]
        counts.extend(len(encoding.ids) for encoding in tokenizer.encode_batch(chunk))
    return counts


def read_sharegpt_pairs(path: pathlib.Path, tokenizer: Tokenizer) -> list[tuple[int, int]]:
    """
    Takes the first human turn as the prompt and the first assistant reply as the output,
    matching how the PagedAttention paper and vLLM's own benchmark sample this dataset.
    Conversations that do not open with a human/assistant pair are skipped.

    @param path: ShareGPT JSON file.
    @param tokenizer: Tokenizer to measure lengths with.
    @return: One (prompt_length, output_length) pair per usable conversation.
    """
    conversations = json.loads(path.read_text())
    prompts, outputs = [], []
    for conversation in conversations:
        turns = conversation.get("conversations", [])
        if len(turns) < 2 or turns[0]["from"] != "human" or turns[1]["from"] != "gpt":
            continue
        prompts.append(turns[0]["value"])
        outputs.append(turns[1]["value"])
    return list(zip(count_tokens(tokenizer, prompts), count_tokens(tokenizer, outputs)))


def read_alpaca_pairs(path: pathlib.Path, tokenizer: Tokenizer) -> list[tuple[int, int]]:
    """
    Joins each example's instruction with its optional input to form the prompt, and takes
    the response as the output.

    @param path: Alpaca parquet file.
    @param tokenizer: Tokenizer to measure lengths with.
    @return: One (prompt_length, output_length) pair per example.
    """
    import pyarrow.parquet

    table = pyarrow.parquet.read_table(path, columns=["instruction", "input", "output"])
    instructions = table.column("instruction").to_pylist()
    inputs = table.column("input").to_pylist()
    outputs = table.column("output").to_pylist()
    prompts = [
        instruction if not extra else f"{instruction}\n{extra}"
        for instruction, extra in zip(instructions, inputs)
    ]
    return list(zip(count_tokens(tokenizer, prompts), count_tokens(tokenizer, outputs)))


READERS = {"sharegpt": read_sharegpt_pairs, "alpaca": read_alpaca_pairs}


def write_pairs(path: pathlib.Path, pairs: list[tuple[int, int]]) -> None:
    """
    Writes the length table, dropping pairs with an empty side.

    @param path: Destination CSV, overwritten if present.
    @param pairs: Token-count pairs to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prompt_length", "output_length"])
        writer.writerows(
            (prompt_length, output_length)
            for prompt_length, output_length in pairs
            if prompt_length > 0 and output_length > 0
        )


def describe(pairs: list[tuple[int, int]]) -> str:
    """
    Summarizes the length distribution so the tail is visible without opening the CSV.

    @param pairs: Token-count pairs.
    @return: One line per side with median, 90th and 99th percentile, and maximum.
    """
    lines = []
    for label, index in (("prompt", 0), ("output", 1)):
        values = sorted(pair[index] for pair in pairs)
        quantile = lambda fraction: values[int(fraction * (len(values) - 1))]
        lines.append(
            f"{label:7s} median {quantile(0.5):5d}  p90 {quantile(0.9):5d}  "
            f"p99 {quantile(0.99):6d}  max {values[-1]:6d}"
        )
    return "\n".join(lines)


def main() -> None:
    """Parses arguments, builds the length table, and reports its distribution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(READERS))
    parser.add_argument("input", type=pathlib.Path, help="source JSON or parquet file")
    parser.add_argument("output", type=pathlib.Path, help="destination CSV of length pairs")
    parser.add_argument(
        "--tokenizer",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="local tokenizer.json or hub repository id; must match the model being simulated",
    )
    arguments = parser.parse_args()

    tokenizer = load_tokenizer(arguments.tokenizer)
    pairs = READERS[arguments.dataset](arguments.input, tokenizer)
    write_pairs(arguments.output, pairs)
    print(f"{len(pairs)} pairs -> {arguments.output}\n{describe(pairs)}")


if __name__ == "__main__":
    main()
