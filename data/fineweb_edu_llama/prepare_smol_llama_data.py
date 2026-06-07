"""Compile local FineWeb-Edu parquet files with the SmolLM2 tokenizer. This file is not run from this directory.

Run from the repository root:
    conda run -n fulltorch python Temp/prepare_smol_llama_data.py

This script deliberately has no command-line interface. Edit the constants below
when the experiment changes. It does not download tokenizer files or data.
"""

from pathlib import Path
import json
import pickle

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datas"
TOKENIZER_DIR = ROOT / "SmolLM2-135M"
MODEL_CONFIG = TOKENIZER_DIR / "config.json"
OUT_DIR = ROOT / "nanoGPT" / "data" / "fineweb_edu_llama"

EXPECTED_PARQUET_FILES = 20
TEXT_COLUMN = "text"
TOKEN_COUNT_COLUMN = "token_count"
BATCH_SIZE = 1024

# Keep validation as tail documents from the final sorted parquet shard. This
# preserves document boundaries and assumes the source shards are already mixed.
VAL_TOKENS_APPROX = 10_000_000

# SmolLM2-135M has vocab_size=49,152, so uint16 is enough.
BIN_DTYPE = np.uint16


class BinWriter:
    def __init__(self, path: Path, dtype: np.dtype, flush_tokens: int = 2_000_000):
        self.path = path
        self.dtype = dtype
        self.flush_tokens = flush_tokens
        self.buffer: list[int] = []
        self.tokens = 0
        self.docs = 0
        self.file = path.open("wb")

    def write(self, ids: list[int]) -> None:
        self.buffer.extend(ids)
        self.tokens += len(ids)
        self.docs += 1
        if len(self.buffer) >= self.flush_tokens:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            np.asarray(self.buffer, dtype=self.dtype).tofile(self.file)
            self.buffer.clear()

    def close(self) -> None:
        self.flush()
        self.file.close()


def get_parquet_files() -> list[Path]:
    files = sorted(DATA_DIR.glob("*.parquet"))
    if len(files) != EXPECTED_PARQUET_FILES:
        raise RuntimeError(f"Expected {EXPECTED_PARQUET_FILES} parquet files, found {len(files)}.")
    return files


def validation_start_row(parquet_path: Path) -> tuple[int, int]:
    """Find a document boundary near the desired validation token budget."""

    parquet_file = pq.ParquetFile(parquet_path)
    row_group_starts: list[int] = []
    row_cursor = 0
    for group_idx in range(parquet_file.metadata.num_row_groups):
        row_group_starts.append(row_cursor)
        row_cursor += parquet_file.metadata.row_group(group_idx).num_rows

    collected_tokens = 0
    for group_idx in reversed(range(parquet_file.metadata.num_row_groups)):
        table = parquet_file.read_row_group(group_idx, columns=[TOKEN_COUNT_COLUMN])
        counts = table.column(TOKEN_COUNT_COLUMN).to_pylist()
        group_start = row_group_starts[group_idx]

        for offset in reversed(range(len(counts))):
            collected_tokens += int(counts[offset] or 0)
            if collected_tokens >= VAL_TOKENS_APPROX:
                return group_start + offset, collected_tokens

    return 0, collected_tokens


def write_shard(
    parquet_path: Path,
    tokenizer,
    eos_token_id: int,
    train_writer: BinWriter,
    val_writer: BinWriter,
    val_start_row_in_this_file: int | None,
) -> None:
    parquet_file = pq.ParquetFile(parquet_path)
    row_idx = 0

    for batch in parquet_file.iter_batches(batch_size=BATCH_SIZE, columns=[TEXT_COLUMN]):
        texts = batch.column(TEXT_COLUMN).to_pylist()
        for text in texts:
            if not text:
                row_idx += 1
                continue

            ids = tokenizer.encode(text, add_special_tokens=False)
            ids.append(eos_token_id)

            if val_start_row_in_this_file is not None and row_idx >= val_start_row_in_this_file:
                val_writer.write(ids)
            else:
                train_writer.write(ids)

            row_idx += 1


def main() -> None:
    files = get_parquet_files()
    last_file = files[-1]
    val_start_row, val_tokens_estimate = validation_start_row(last_file)
    model_config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    model_vocab_size = model_config["vocab_size"]

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise RuntimeError("The tokenizer must define eos_token_id.")
    if model_vocab_size > np.iinfo(BIN_DTYPE).max + 1:
        raise RuntimeError(f"Model vocab size {model_vocab_size} does not fit into {BIN_DTYPE}.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_writer = BinWriter(OUT_DIR / "train.bin", BIN_DTYPE)
    val_writer = BinWriter(OUT_DIR / "val.bin", BIN_DTYPE)

    try:
        for path in tqdm(files, desc="tokenizing parquet files"):
            boundary = val_start_row if path == last_file else None
            write_shard(path, tokenizer, tokenizer.eos_token_id, train_writer, val_writer, boundary)
    finally:
        train_writer.close()
        val_writer.close()

    meta = {
        "dataset": "FineWeb-Edu local parquet shards",
        "source_dir": str(DATA_DIR),
        "source_files": [p.name for p in files],
        "tokenizer_dir": str(TOKENIZER_DIR),
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_size": len(tokenizer),
        "vocab_size": model_vocab_size,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": np.dtype(BIN_DTYPE).name,
        "validation_policy": "tail documents from the last sorted parquet file",
        "validation_file": last_file.name,
        "validation_start_row": val_start_row,
        "validation_tokens_estimate_from_parquet": val_tokens_estimate,
        "train_docs": train_writer.docs,
        "train_tokens": train_writer.tokens,
        "val_docs": val_writer.docs,
        "val_tokens": val_writer.tokens,
    }

    with (OUT_DIR / "meta.pkl").open("wb") as f:
        pickle.dump(meta, f)
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"train: {train_writer.tokens:,} tokens from {train_writer.docs:,} docs")
    print(f"val:   {val_writer.tokens:,} tokens from {val_writer.docs:,} docs")
    print(f"wrote: {OUT_DIR}")


if __name__ == "__main__":
    main()
