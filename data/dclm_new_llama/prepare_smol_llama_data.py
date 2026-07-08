"""Compile globally shuffled local DCLM-Baseline jsonl.zst files.

Run from this directory or from the repository root:
    conda run -n fulltorch python nanoGPT/data/dclm_new_llama/prepare_smol_llama_data.py

This script deliberately has no command-line interface. Edit the constants below
when the experiment changes. It does not download tokenizer files or data.
"""

from pathlib import Path
import io
import json
import pickle
import shutil
import struct

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer
import zstandard as zstd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "DCLM" / "global-shard_01_of_10" / "local-shard_0_of_10"
TOKENIZER_DIR = ROOT / "SmolLM2-135M"
MODEL_CONFIG = TOKENIZER_DIR / "config.json"
OUT_DIR = SCRIPT_DIR
TEMP_DIR = OUT_DIR / "_shuffle_buckets"

EXPECTED_ZST_FILES = 279
TEXT_FIELD = "text"

# Manual train/val split. The final val count can exceed the target by one
# document because documents are not cut.
VAL_FRACTION_BY_TOKENS = 0.001

# External shuffle settings.
# Each document receives one deterministic 64-bit random key. The top bits choose
# a bucket; records are sorted by key inside each bucket, and buckets are emitted
# in key order. This is a true global shuffle over all documents without keeping
# all document text in memory.
SHUFFLE_SEED = 2605
SHUFFLE_BUCKETS = 512

# SmolLM2-135M has vocab_size=49,152, so uint16 is enough.
BIN_DTYPE = np.uint16
RECORD_HEADER = struct.Struct("<QQI")  # uint64 key, uint64 doc_ordinal, uint32 token_count

# Safety: do not overwrite compiled bins unless this is explicitly changed.
OVERWRITE_OUTPUT = False
KEEP_TEMP_BUCKETS = False

# Preflight checks sample only a few lines per compressed file. Full token counts
# are computed during the real compile pass.
PREFLIGHT_SAMPLE_LINES = 32


class BinWriter:
    def __init__(self, path: Path, dtype: np.dtype, flush_bytes: int = 8_000_000):
        self.path = path
        self.dtype = np.dtype(dtype)
        self.flush_bytes = flush_bytes
        self.buffer = bytearray()
        self.tokens = 0
        self.docs = 0
        self.file = path.open("wb")

    def write_token_bytes(self, token_bytes: bytes, token_count: int) -> None:
        self.buffer.extend(token_bytes)
        self.tokens += token_count
        self.docs += 1
        if len(self.buffer) >= self.flush_bytes:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.file.write(self.buffer)
            self.buffer.clear()

    def close(self) -> None:
        self.flush()
        self.file.close()


class BucketWriters:
    def __init__(self, bucket_dir: Path, num_buckets: int):
        self.bucket_dir = bucket_dir
        self.num_buckets = num_buckets
        self.files = [
            (bucket_dir / f"bucket_{bucket_id:04d}.bin").open("wb")
            for bucket_id in range(num_buckets)
        ]
        self.docs = 0
        self.tokens = 0

    def write(self, key: int, doc_ordinal: int, token_bytes: bytes, token_count: int) -> None:
        bucket_id = bucket_id_from_key(key)
        self.files[bucket_id].write(RECORD_HEADER.pack(key, doc_ordinal, token_count))
        self.files[bucket_id].write(token_bytes)
        self.docs += 1
        self.tokens += token_count

    def close(self) -> None:
        for file in self.files:
            file.close()


def splitmix64(x: int) -> int:
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def stable_doc_key(file_index: int, line_index: int) -> int:
    x = SHUFFLE_SEED & ((1 << 64) - 1)
    x ^= (file_index + 1) * 0xD6E8FEB86659FD93
    x ^= (line_index + 1) * 0xA5A3564E27F886B7
    return splitmix64(x)


def bucket_id_from_key(key: int) -> int:
    if SHUFFLE_BUCKETS & (SHUFFLE_BUCKETS - 1) != 0:
        raise RuntimeError("SHUFFLE_BUCKETS must be a power of two.")
    return key >> (64 - int(np.log2(SHUFFLE_BUCKETS)))


def get_zst_files() -> list[Path]:
    files = sorted(DATA_DIR.glob("*.jsonl.zst"))
    if len(files) != EXPECTED_ZST_FILES:
        raise RuntimeError(f"Expected {EXPECTED_ZST_FILES} jsonl.zst files in {DATA_DIR}, found {len(files)}.")

    expected_names = {f"shard_{index:08d}_processed.jsonl.zst" for index in range(EXPECTED_ZST_FILES)}
    found_names = {path.name for path in files}
    if found_names != expected_names:
        missing = sorted(expected_names - found_names)[:10]
        extra = sorted(found_names - expected_names)[:10]
        raise RuntimeError(f"DCLM shard filenames are not the expected 0..278 sequence. missing={missing}, extra={extra}")
    return files


def open_zst_text(path: Path):
    dctx = zstd.ZstdDecompressor()
    file = path.open("rb")
    reader = dctx.stream_reader(file)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return file, reader, text


def iter_jsonl_zst(path: Path):
    file, reader, text = open_zst_text(path)
    try:
        for line_index, line in enumerate(text):
            try:
                yield line_index, json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON in {path} at line {line_index}") from exc
    finally:
        text.close()
        reader.close()
        file.close()


def check_zst_files(files: list[Path]) -> None:
    for path in tqdm(files, desc="checking DCLM jsonl.zst files"):
        if not path.is_file():
            raise RuntimeError(f"Missing DCLM shard: {path}")
        if path.stat().st_size == 0:
            raise RuntimeError(f"Empty DCLM shard: {path}")

        nonempty_texts = 0
        sampled_lines = 0
        for _, obj in iter_jsonl_zst(path):
            sampled_lines += 1
            if TEXT_FIELD not in obj:
                raise RuntimeError(f"JSON object lacks required field {TEXT_FIELD!r}: {path}")
            text = obj[TEXT_FIELD]
            if text is not None and not isinstance(text, str):
                raise RuntimeError(f"Field {TEXT_FIELD!r} is not a string in {path}")
            if text:
                nonempty_texts += 1
            if sampled_lines >= PREFLIGHT_SAMPLE_LINES:
                break

        if sampled_lines == 0:
            raise RuntimeError(f"DCLM shard has no JSON lines: {path}")
        if nonempty_texts == 0:
            raise RuntimeError(f"Sampled text is entirely empty in DCLM shard: {path}")


def check_output_paths() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [OUT_DIR / "train.bin", OUT_DIR / "val.bin", OUT_DIR / "meta.pkl", OUT_DIR / "meta.json"]
    existing = [path for path in outputs if path.exists()]
    if existing and not OVERWRITE_OUTPUT:
        names = ", ".join(path.name for path in existing)
        raise RuntimeError(f"Refusing to overwrite existing output files: {names}. Set OVERWRITE_OUTPUT=True.")
    if TEMP_DIR.exists():
        if not OVERWRITE_OUTPUT:
            raise RuntimeError(f"Refusing to reuse existing temp directory: {TEMP_DIR}. Set OVERWRITE_OUTPUT=True.")
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)


def encode_to_bytes(tokenizer, eos_token_id: int, text: str) -> tuple[bytes, int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids.append(eos_token_id)
    array = np.asarray(ids, dtype=BIN_DTYPE)
    return array.tobytes(), int(array.size)


def build_token_buckets(files: list[Path], tokenizer, eos_token_id: int) -> tuple[int, int, int]:
    bucket_writers = BucketWriters(TEMP_DIR, SHUFFLE_BUCKETS)
    doc_ordinal = 0
    empty_docs = 0
    try:
        for file_index, path in enumerate(tqdm(files, desc="tokenizing DCLM shards into shuffle buckets")):
            for line_index, obj in iter_jsonl_zst(path):
                if TEXT_FIELD not in obj:
                    raise RuntimeError(f"JSON object lacks required field {TEXT_FIELD!r}: {path}:{line_index}")
                text = obj[TEXT_FIELD]
                if not text:
                    empty_docs += 1
                    continue
                if not isinstance(text, str):
                    raise RuntimeError(f"Field {TEXT_FIELD!r} is not a string in {path}:{line_index}")

                key = stable_doc_key(file_index, line_index)
                token_bytes, token_count = encode_to_bytes(tokenizer, eos_token_id, text)
                bucket_writers.write(key, doc_ordinal, token_bytes, token_count)
                doc_ordinal += 1
    finally:
        bucket_writers.close()
    return bucket_writers.docs, bucket_writers.tokens, empty_docs


def read_bucket_records(bucket_path: Path) -> list[tuple[int, int, bytes, int]]:
    records: list[tuple[int, int, bytes, int]] = []
    with bucket_path.open("rb") as file:
        while True:
            header = file.read(RECORD_HEADER.size)
            if not header:
                break
            if len(header) != RECORD_HEADER.size:
                raise RuntimeError(f"Truncated record header in {bucket_path}.")
            key, doc_ordinal, token_count = RECORD_HEADER.unpack(header)
            byte_count = token_count * np.dtype(BIN_DTYPE).itemsize
            token_bytes = file.read(byte_count)
            if len(token_bytes) != byte_count:
                raise RuntimeError(f"Truncated token payload in {bucket_path}.")
            records.append((key, doc_ordinal, token_bytes, token_count))
    records.sort(key=lambda item: (item[0], item[1]))
    return records


def materialize_bins(target_val_tokens: int) -> tuple[dict, dict]:
    val_writer = BinWriter(OUT_DIR / "val.bin", BIN_DTYPE)
    train_writer = None
    val_done = False

    try:
        for bucket_id in tqdm(range(SHUFFLE_BUCKETS), desc="writing val.bin then train.bin"):
            bucket_path = TEMP_DIR / f"bucket_{bucket_id:04d}.bin"
            records = read_bucket_records(bucket_path)
            for _, _, token_bytes, token_count in records:
                if not val_done:
                    val_writer.write_token_bytes(token_bytes, token_count)
                    if val_writer.tokens >= target_val_tokens:
                        val_writer.close()
                        val_done = True
                        train_writer = BinWriter(OUT_DIR / "train.bin", BIN_DTYPE)
                    continue

                if train_writer is None:
                    train_writer = BinWriter(OUT_DIR / "train.bin", BIN_DTYPE)
                train_writer.write_token_bytes(token_bytes, token_count)
    finally:
        if not val_done:
            val_writer.close()
        if train_writer is not None:
            train_writer.close()

    if train_writer is None:
        raise RuntimeError("No train documents were written.")

    val_stats = {"docs": val_writer.docs, "tokens": val_writer.tokens}
    train_stats = {"docs": train_writer.docs, "tokens": train_writer.tokens}
    return train_stats, val_stats


def main() -> None:
    check_output_paths()
    files = get_zst_files()
    check_zst_files(files)
    model_config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    model_vocab_size = model_config["vocab_size"]

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True, use_fast=True)
    if tokenizer.eos_token_id is None:
        raise RuntimeError("The tokenizer must define eos_token_id.")
    if model_vocab_size > np.iinfo(BIN_DTYPE).max + 1:
        raise RuntimeError(f"Model vocab size {model_vocab_size} does not fit into {BIN_DTYPE}.")

    bucket_docs, bucket_tokens, empty_docs = build_token_buckets(files, tokenizer, tokenizer.eos_token_id)
    target_val_tokens = max(1, int(round(bucket_tokens * VAL_FRACTION_BY_TOKENS)))
    train_stats, val_stats = materialize_bins(target_val_tokens)

    if train_stats["tokens"] + val_stats["tokens"] != bucket_tokens:
        raise RuntimeError("Token count mismatch between bucket stage and final bin stage.")
    if train_stats["docs"] + val_stats["docs"] != bucket_docs:
        raise RuntimeError("Document count mismatch between bucket stage and final bin stage.")

    config_copy_path = OUT_DIR / "smollm2_135m_config.json"
    config_copy_path.write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    total_tokens = train_stats["tokens"] + val_stats["tokens"]
    meta = {
        "dataset": "DCLM-Baseline 1.0 local jsonl.zst shards",
        "source_dir": str(DATA_DIR),
        "source_files": [path.name for path in files],
        "source_compressed_bytes": sum(path.stat().st_size for path in files),
        "json_text_field": TEXT_FIELD,
        "tokenizer_dir": str(TOKENIZER_DIR),
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_size": len(tokenizer),
        "vocab_size": model_vocab_size,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": np.dtype(BIN_DTYPE).name,
        "validation_policy": "first documents from one globally shuffled document stream",
        "val_fraction_by_tokens_target": VAL_FRACTION_BY_TOKENS,
        "target_val_tokens": target_val_tokens,
        "shuffle_policy": "external global document shuffle by deterministic 64-bit key",
        "shuffle_seed": SHUFFLE_SEED,
        "shuffle_buckets": SHUFFLE_BUCKETS,
        "record_format": "bucket records are uint64 key, uint64 doc_ordinal, uint32 token_count, uint16 token payload",
        "all_text_loaded_in_memory": False,
        "temporary_bucket_dir": str(TEMP_DIR),
        "temporary_bucket_docs": bucket_docs,
        "temporary_bucket_tokens": bucket_tokens,
        "empty_docs_skipped": empty_docs,
        "train_docs": train_stats["docs"],
        "train_tokens": train_stats["tokens"],
        "val_docs": val_stats["docs"],
        "val_tokens": val_stats["tokens"],
        "total_docs": train_stats["docs"] + val_stats["docs"],
        "total_tokens": total_tokens,
        "val_fraction_by_tokens": val_stats["tokens"] / total_tokens,
        "train_fraction_by_tokens": train_stats["tokens"] / total_tokens,
        "config_copy": config_copy_path.name,
    }

    with (OUT_DIR / "meta.pkl").open("wb") as f:
        pickle.dump(meta, f)
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not KEEP_TEMP_BUCKETS:
        shutil.rmtree(TEMP_DIR)

    print(f"val:   {val_stats['tokens']:,} tokens from {val_stats['docs']:,} docs")
    print(f"train: {train_stats['tokens']:,} tokens from {train_stats['docs']:,} docs")
    print(f"wrote: {OUT_DIR}")


if __name__ == "__main__":
    main()
