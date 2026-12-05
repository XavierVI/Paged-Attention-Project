#!/usr/bin/env bash
# Downloads the ShareGPT and Alpaca source files and rebuilds the length tables that
# scripts/run_experiment.py reads. Every file is checked against the SHA-256 of the copy the
# report's results were produced from, so a changed upstream file or tokenizer fails loudly
# instead of silently changing the workload.
#
# Safe to rerun: a source file already present with the right hash is not downloaded again,
# and a download goes to a .part file that is renamed only after its hash checks out.
set -euo pipefail

DATA_DIRECTORY="$(dirname "$0")/../data"
# The length tables were built with this tokenizer, not TinyLlama's; see docs/architecture.md.
TOKENIZER="Qwen/Qwen2.5-1.5B-Instruct"

SHAREGPT_URL="https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_FILE="ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_SHA256="35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
SHAREGPT_LENGTHS_SHA256="32cec565737c76c0c4be8fe1ed9c9dd124f7ca861dfbf0eb1ef0995792a8cbcb"

ALPACA_URL="https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
ALPACA_FILE="train-00000-of-00001-a09b74b3ef9c3b56.parquet"
ALPACA_SHA256="06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"
ALPACA_LENGTHS_SHA256="f900e2fb2d1d5086f2b52dd8f38004019c1464be3d9c2527cf00789eea36ca46"

# Succeeds when the file exists and its SHA-256 equals the expected digest.
has_expected_hash() {
    local path="$1" expected_sha256="$2"
    [[ -f "$path" ]] && [[ "$(sha256sum "$path" | cut -d ' ' -f 1)" == "$expected_sha256" ]]
}

# Downloads a source file unless a verified copy is already present.
fetch_verified() {
    local url="$1" path="$2" expected_sha256="$3"
    if has_expected_hash "$path" "$expected_sha256"; then
        echo "already present: $path"
        return
    fi
    curl --fail --location --output "$path.part" "$url"
    if ! has_expected_hash "$path.part" "$expected_sha256"; then
        echo "hash mismatch for $url" >&2
        exit 1
    fi
    mv "$path.part" "$path"
}

# Rebuilds one length table and stops if it differs from the one the report used.
build_lengths() {
    local dataset="$1" source_path="$2" lengths_path="$3" expected_sha256="$4"
    python "$(dirname "$0")/preprocess_trace.py" "$dataset" "$source_path" "$lengths_path" \
        --tokenizer "$TOKENIZER"
    if ! has_expected_hash "$lengths_path" "$expected_sha256"; then
        echo "length table $lengths_path differs from the one the report used" >&2
        exit 1
    fi
}

mkdir -p "$DATA_DIRECTORY"
fetch_verified "$SHAREGPT_URL" "$DATA_DIRECTORY/$SHAREGPT_FILE" "$SHAREGPT_SHA256"
fetch_verified "$ALPACA_URL" "$DATA_DIRECTORY/$ALPACA_FILE" "$ALPACA_SHA256"
build_lengths sharegpt "$DATA_DIRECTORY/$SHAREGPT_FILE" "$DATA_DIRECTORY/sharegpt_lengths.csv" "$SHAREGPT_LENGTHS_SHA256"
build_lengths alpaca "$DATA_DIRECTORY/$ALPACA_FILE" "$DATA_DIRECTORY/alpaca_lengths.csv" "$ALPACA_LENGTHS_SHA256"
echo "traces ready in $DATA_DIRECTORY"
