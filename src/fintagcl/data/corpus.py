"""Load and validate chronological train/validation corpora.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from IPython.display import display
from tqdm.auto import tqdm

from ..runtime import log_data

_FINTAGCL_IMPORT_NAMES = ("Path", "np", "pd", "pq", "display", "tqdm", "log_data")


def prepare_stage() -> None:
    global CORPUS_FULL_DOCS, CORPUS_TEXTS, CORPUS_TITLES, TRAIN_CORPUS_FILE, VALID_CORPUS_FILE, df, doc_ts, load_corpus, n_docs, n_train_docs, train_df, train_ids, train_latest, valid_df, valid_earliest, valid_fraction_tag, valid_ids
    def load_corpus(
        path: Path,
        fraction: float,
        seed: int,
        min_sample_rows: int = 20,
    ) -> pd.DataFrame:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}.")
        if min_sample_rows < 1:
            raise ValueError(f"min_sample_rows must be >= 1, got {min_sample_rows}.")

        parquet = pq.ParquetFile(path)
        n_rows = parquet.metadata.num_rows
        available = set(parquet.schema.names)
        required = {TITLE_COL, TEXT_COL}
        if not required.issubset(available):
            raise KeyError(f"Missing required columns {required - available} in {path}")

        columns = [TITLE_COL, TEXT_COL]
        if DATETIME_COL in available:
            columns.append(DATETIME_COL)

        rng = np.random.default_rng(seed)
        selected = None
        if fraction < 1.0:
            count = min(n_rows, max(min_sample_rows, int(round(n_rows * fraction))))
            selected = np.sort(rng.choice(n_rows, size=count, replace=False))

        chunks, offset = [], 0
        for record_batch in tqdm(
            parquet.iter_batches(batch_size=50_000, columns=columns),
            desc=f"[DATA] Read {path.name}",
        ):
            frame = record_batch.to_pandas()
            end = offset + len(frame)
            if selected is None:
                part = frame.copy()
                part["orig_row"] = np.arange(offset, end, dtype=np.int64)
                chunks.append(part)
            else:
                left = np.searchsorted(selected, offset, side="left")
                right = np.searchsorted(selected, end, side="left")
                if right > left:
                    rows = selected[left:right] - offset
                    part = frame.iloc[rows].copy()
                    part["orig_row"] = selected[left:right]
                    chunks.append(part)
            offset = end

        if not chunks:
            raise RuntimeError(f"No rows were loaded from {path}.")

        corpus = pd.concat(chunks, ignore_index=True)
        corpus[TITLE_COL] = corpus[TITLE_COL].fillna("").astype(str).str.strip()
        corpus[TEXT_COL] = corpus[TEXT_COL].fillna("").astype(str).str.strip()
        corpus = corpus[
            (corpus[TITLE_COL].str.len() > 0)
            & (corpus[TEXT_COL].str.len() > 0)
        ].copy()

        if DATETIME_COL not in corpus.columns:
            corpus[DATETIME_COL] = pd.NaT
        corpus[DATETIME_COL] = pd.to_datetime(corpus[DATETIME_COL], errors="coerce", utc=True)
        corpus = corpus.sort_values(DATETIME_COL, kind="mergesort", na_position="last").reset_index(drop=True)

        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        corpus["ts_sec"] = (
            ((corpus[DATETIME_COL] - epoch) // pd.Timedelta("1s"))
            .fillna(-1)
            .to_numpy(dtype=np.int64, copy=True)
        )
        return corpus


    TRAIN_CORPUS_FILE = CORPUS_CACHE_DIR / "sampled_train_corpus.parquet"

    valid_fraction_tag = f"{VALID_SAMPLE_FRACTION:.6f}".rstrip("0").rstrip(".").replace(".", "p")
    if VALID_SAMPLE_FRACTION == 1.0:
        # Reuse the original full-validation cache when the full set is requested.
        VALID_CORPUS_FILE = CORPUS_CACHE_DIR / "validation_corpus.parquet"
    else:
        VALID_CORPUS_FILE = CORPUS_CACHE_DIR / f"validation_corpus_fraction_{valid_fraction_tag}.parquet"

    if TRAIN_CORPUS_FILE.exists():
        train_df = pd.read_parquet(TRAIN_CORPUS_FILE)
        log_data(f"Loaded cached train corpus: {TRAIN_CORPUS_FILE}")
    else:
        train_df = load_corpus(TRAIN_PATH, SAMPLE_FRACTION, SEED, min_sample_rows=20)
        if len(train_df) < 2:
            raise RuntimeError(f"At least 2 training documents are required; found {len(train_df)}.")
        train_df.to_parquet(TRAIN_CORPUS_FILE, index=False)
        log_data(f"Saved sampled train corpus: {TRAIN_CORPUS_FILE}")

    if VALID_CORPUS_FILE.exists():
        valid_df = pd.read_parquet(VALID_CORPUS_FILE)
        log_data(f"Loaded cached validation corpus: {VALID_CORPUS_FILE}")
    else:
        valid_df = load_corpus(
            VALID_PATH,
            VALID_SAMPLE_FRACTION,
            SEED + 1,
            min_sample_rows=2,
        )
        if len(valid_df) < 2:
            raise RuntimeError(f"At least 2 validation documents are required; found {len(valid_df)}.")
        valid_df.to_parquet(VALID_CORPUS_FILE, index=False)
        log_data(f"Saved validation corpus ({VALID_SAMPLE_FRACTION:.1%} requested): {VALID_CORPUS_FILE}")

    train_latest = train_df[DATETIME_COL].max()
    valid_earliest = valid_df[DATETIME_COL].min()
    if pd.notna(train_latest) and pd.notna(valid_earliest) and train_latest > valid_earliest:
        raise ValueError(
            "The supplied validation parquet is not chronologically after the training parquet: "
            f"latest train={train_latest}, earliest validation={valid_earliest}."
        )

    train_df = train_df.copy()
    valid_df = valid_df.copy()
    train_df["dataset_split"] = "train"
    valid_df["dataset_split"] = "validation"

    n_train_docs = len(train_df)
    df = pd.concat([train_df, valid_df], ignore_index=True)
    df["local_id"] = np.arange(len(df), dtype=np.int64)

    n_docs = len(df)
    train_ids = np.arange(n_train_docs, dtype=np.int64)
    valid_ids = np.arange(n_train_docs, n_docs, dtype=np.int64)

    doc_ts = df["ts_sec"].to_numpy(dtype=np.int64, copy=True)
    CORPUS_TITLES = df[TITLE_COL].tolist()
    CORPUS_TEXTS = df[TEXT_COL].tolist()
    CORPUS_FULL_DOCS = [
        (title + "\n\n" + body).strip()
        for title, body in zip(CORPUS_TITLES, CORPUS_TEXTS)
    ]

    if len(np.intersect1d(train_ids, valid_ids)) or len(train_ids) + len(valid_ids) != n_docs:
        raise RuntimeError("Train and validation document IDs are inconsistent.")

    log_data(
        f"Documents: {n_docs:,} | Train: {len(train_ids):,} | "
        f"Validation: {len(valid_ids):,} ({VALID_SAMPLE_FRACTION:.1%} requested)"
    )
    display(df[["local_id", "dataset_split", DATETIME_COL, TITLE_COL]].head(3))
    display(df[["local_id", "dataset_split", DATETIME_COL, TITLE_COL]].tail(3))

_FINTAGCL_DEFINED_NAMES = ['CORPUS_FULL_DOCS', 'CORPUS_TEXTS', 'CORPUS_TITLES', 'TRAIN_CORPUS_FILE', 'VALID_CORPUS_FILE', 'df', 'doc_ts', 'load_corpus', 'n_docs', 'n_train_docs', 'train_df', 'train_ids', 'train_latest', 'valid_df', 'valid_earliest', 'valid_fraction_tag', 'valid_ids']
