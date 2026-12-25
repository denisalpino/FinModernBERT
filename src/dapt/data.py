"""Article cleaning, chronological splitting, token windows, and dataset caches."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk


_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\\b[^>]*>.*?</\\1>", flags=re.IGNORECASE | re.DOTALL
)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:p|div|br|li|tr|h[1-6]|section|article)\\b[^>]*>",
    flags=re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f]")
_SPACE_RE = re.compile(r"[ \\t\\f\\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\\n{3,}")


def clean_financial_text(value: Any) -> str:
    """Normalize HTML-like article text while preserving paragraph boundaries."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _BLOCK_TAG_RE.sub("\\n", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _CONTROL_RE.sub(" ", text)
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = _SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\\n\\n", text)
    return text.strip()


def prepare_articles(
    dataset: Dataset,
    text_column: str = "text",
    min_chars: int = 80,
    deduplicate_exact: bool = True,
) -> Dataset:
    """Clean article text, discard short rows, and optionally remove exact duplicates."""
    required = {text_column}
    if not required.issubset(dataset.column_names):
        raise KeyError(f"Missing columns: {sorted(required - set(dataset.column_names))}")

    def clean_batch(batch):
        return {"_clean_text": [clean_financial_text(x) for x in batch[text_column]]}

    cleaned = dataset.map(clean_batch, batched=True, desc="Cleaning article text")
    cleaned = cleaned.remove_columns([text_column]).rename_column("_clean_text", text_column)
    cleaned = cleaned.filter(
        lambda row: len(row[text_column]) >= min_chars,
        desc=f"Filtering articles shorter than {min_chars} characters",
    )

    if deduplicate_exact:
        seen: set[str] = set()

        def keep_first(row):
            digest = hashlib.sha1(row[text_column].encode("utf-8")).hexdigest()
            if digest in seen:
                return False
            seen.add(digest)
            return True

        before = len(cleaned)
        cleaned = cleaned.filter(keep_first, num_proc=1, desc="Removing exact duplicates")
        print(f"Removed exact duplicates: {before - len(cleaned):,}")
    return cleaned


def temporal_split(
    dataset: Dataset,
    datetime_column: str = "datetime",
    train_size: float = 0.85,
    valid_size: float = 0.10,
    test_size: float = 0.05,
) -> DatasetDict:
    """Sort by time and create non-overlapping train, validation, and test partitions."""
    if datetime_column not in dataset.column_names:
        raise KeyError(f"'{datetime_column}' not found in {dataset.column_names}")
    sizes = (train_size, valid_size, test_size)
    if any(size <= 0 or size >= 1 for size in sizes) or not np.isclose(sum(sizes), 1.0):
        raise ValueError(f"Split fractions must be positive and sum to 1; got {sizes}.")
    if len(dataset) < 3:
        raise ValueError("At least three documents are required.")

    ordered = dataset.sort(datetime_column)
    n = len(ordered)
    train_end = max(1, min(int(n * train_size), n - 2))
    valid_end = max(train_end + 1, min(train_end + int(n * valid_size), n - 1))
    result = DatasetDict({
        "train": ordered.select(range(train_end)),
        "valid": ordered.select(range(train_end, valid_end)),
        "test": ordered.select(range(valid_end, n)),
    })
    for name, split in result.items():
        values = [value for value in split[datetime_column] if value is not None]
        print(
            f"{name:>5}: {len(split):>10,} documents | "
            f"{min(values) if values else 'N/A'} → {max(values) if values else 'N/A'}"
        )
    return result


def tokenize_and_window(
    dataset: Dataset,
    tokenizer,
    max_length: int,
    overlap_tokens: int,
    min_new_tokens: int = 32,
    text_column: str = "text",
    batch_size: int = 128,
) -> Dataset:
    """Tokenize documents and split them into overlapping, special-token-wrapped windows."""
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    content_length = max_length - special_count
    if content_length <= 0 or not 0 <= overlap_tokens < content_length:
        raise ValueError("Invalid max_length / overlap_tokens combination.")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("Tokenizer must define CLS and SEP token IDs.")
    stride = content_length - overlap_tokens

    def tokenize_batch(batch):
        windows = []
        for text in batch[text_column]:
            token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
            for start in range(0, len(token_ids), stride):
                chunk = token_ids[start : start + content_length]
                if not chunk:
                    break
                if start > 0 and len(chunk) <= overlap_tokens + min_new_tokens:
                    break
                window = [tokenizer.cls_token_id, *chunk, tokenizer.sep_token_id]
                if len(window) > max_length:
                    raise RuntimeError("Generated token window exceeds max_length.")
                windows.append(window)
                if start + content_length >= len(token_ids):
                    break
        return {"input_ids": windows}

    result = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=batch_size,
        remove_columns=dataset.column_names,
        desc="Tokenizing and windowing articles",
    )
    if not len(result):
        raise ValueError("Tokenization produced no windows.")
    return result


def _manifest_matches(found: dict, expected: dict) -> bool:
    return all(found.get(key) == value for key, value in expected.items())


def load_or_create_tokenized_splits(
    document_splits: DatasetDict | None,
    tokenizer,
    cache_root: str | Path,
    manifest: dict,
    max_length: int,
    overlap_tokens: int,
    min_new_tokens: int = 32,
    text_column: str = "text",
) -> tuple[dict[str, Dataset], Path]:
    """Load a compatible three-way cache or tokenize and persist all splits."""
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    candidates = sorted(
        (path for path in cache_root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        manifest_path = candidate / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            found = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not _manifest_matches(found, manifest):
                continue
            paths = {name: candidate / name for name in ("train", "valid", "test")}
            if all(path.is_dir() for path in paths.values()):
                loaded = {name: load_from_disk(str(path)) for name, path in paths.items()}
                print(f"Loaded compatible token cache: {candidate}")
                return loaded, candidate
        except (OSError, ValueError, KeyError):
            continue

    if document_splits is None:
        raise FileNotFoundError(
            f"No compatible token cache found in {cache_root}, and source data is unavailable."
        )

    cache_key = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = cache_root / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenized = {
        name: tokenize_and_window(
            split, tokenizer, max_length, overlap_tokens, min_new_tokens, text_column
        )
        for name, split in document_splits.items()
    }
    for name, split in tokenized.items():
        split.save_to_disk(str(cache_dir / name))
    (cache_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    print(f"Saved token cache: {cache_dir}")
    return tokenized, cache_dir


def make_fixed_mlm_eval_dataset(
    source: Dataset,
    tokenizer,
    n_samples: int,
    seed: int,
    mlm_probability: float = 0.15,
) -> Dataset:
    """Create deterministic masked inputs and labels for comparable validation runs."""
    if tokenizer.mask_token_id is None:
        raise ValueError("Tokenizer has no mask token.")
    n_samples = min(n_samples, len(source))
    if n_samples == 0:
        raise ValueError("Cannot create evaluation data from an empty dataset.")

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(source), size=n_samples, replace=False))
    special_ids = set(tokenizer.all_special_ids)
    vocab_size = len(tokenizer)
    rows = []

    for index in indices:
        original = np.asarray(source[int(index)]["input_ids"], dtype=np.int64)
        eligible = np.array([int(token) not in special_ids for token in original])
        selected = eligible & (rng.random(len(original)) < mlm_probability)
        if not selected.any() and eligible.any():
            selected[np.flatnonzero(eligible)[0]] = True

        labels = np.full_like(original, -100)
        labels[selected] = original[selected]
        corrupted = original.copy()
        decisions = rng.random(len(original))
        mask_positions = selected & (decisions < 0.80)
        random_positions = selected & (decisions >= 0.80) & (decisions < 0.90)
        corrupted[mask_positions] = tokenizer.mask_token_id
        if random_positions.any():
            corrupted[random_positions] = rng.integers(
                0, vocab_size, size=int(random_positions.sum())
            )
        rows.append({"input_ids": corrupted.tolist(), "labels": labels.tolist()})

    return Dataset.from_list(rows)
