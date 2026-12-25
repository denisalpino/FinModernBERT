"""Build DAPT document embeddings, the shared directed kNN graph, mutual edges, and temporal hard negatives.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForMaskedLM

from ..runtime import free_gpu_pools, get_encoder, log_data

_FINTAGCL_IMPORT_NAMES = ("os", "pickle", "Path", "faiss", "np", "pd", "torch", "F", "tqdm", "AutoModelForMaskedLM", "free_gpu_pools", "get_encoder", "log_data")


def prepare_stage() -> None:
    global DAPT_EMBED_PATH, EDGE_CACHE_PATH, HARD_NEG_CACHE_PATH, KNN_IDS_PATH, KNN_SCORES_PATH, _valid_npy, delta, doc_id, dst, dst_value, edge_df, edges, encode_corpus_to_fp16_memmap, end, file, hn_coverage, ids, ids_row, ids_store, ids_tmp, index, keep, knn_ids, knn_scores, max_hard_neg_seconds, min_hard_neg_seconds, queries, rank_idx, raw_dapt_embeddings, row, same_event_seconds, scores, scores_row, scores_store, scores_tmp, src, start, t_dst, t_src, temporal_hard_negs, train_mask, vectors
    def _valid_npy(path: Path, expected_shape: tuple[int, ...] | None = None) -> bool:
        if not path.exists():
            return False
        try:
            arr = np.load(path, mmap_mode="r")
            return arr.ndim > 0 and (expected_shape is None or arr.shape == expected_shape)
        except Exception:
            return False


    def encode_corpus_to_fp16_memmap(
        texts: list[str],
        output_path: Path,
        max_length: int,
        batch_size: int,
        description: str,
    ) -> np.ndarray:
        expected_shape = (len(texts), 768)
        if _valid_npy(output_path) and np.load(output_path, mmap_mode="r").shape[0] == len(texts):
            cached = np.load(output_path, mmap_mode="r")
            log_data(f"Loaded cached {description}: {cached.shape}")
            return cached

        free_gpu_pools()
        model = AutoModelForMaskedLM.from_pretrained(
            MERGED_DAPT_DIR,
            dtype=MODEL_DTYPE,
            attn_implementation="flash_attention_2",
            use_kernels=False,
        ).to(DEVICE)
        model.eval()
        hidden_size = int(model.config.hidden_size)
        expected_shape = (len(texts), hidden_size)
        tmp_path = output_path.with_name(output_path.stem + ".tmp.npy")
        store = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=expected_shape)

        with torch.inference_mode():
            for start in tqdm(range(0, len(texts), batch_size), desc=f"[DATA] {description}"):
                end = min(start + batch_size, len(texts))
                batch = tokenizer(
                    texts[start:end], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt",
                )
                batch = {key: value.to(DEVICE) for key, value in batch.items()}
                hidden = get_encoder(model)(**batch, return_dict=True).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                pooled = F.normalize(pooled, p=2, dim=1)
                vectors = pooled.cpu().numpy()
                if not np.isfinite(vectors).all():
                    raise FloatingPointError(f"Non-finite embeddings in rows {start}:{end} ({description}).")
                store[start:end] = vectors.astype(np.float16)

        store.flush()
        del store, model
        free_gpu_pools()
        os.replace(tmp_path, output_path)
        result = np.load(output_path, mmap_mode="r")
        log_data(f"Saved {description}: {output_path} {result.shape}")
        return result


    DAPT_EMBED_PATH = EMBEDDING_CACHE_DIR / f"dapt_documents_len{TRAIN_MAX_LENGTH}_fp16.npy"

    raw_dapt_embeddings = encode_corpus_to_fp16_memmap(
        CORPUS_TEXTS,
        DAPT_EMBED_PATH,
        TRAIN_MAX_LENGTH,
        EMBED_BATCH_SIZE,
        f"DAPT embeddings ({TRAIN_MAX_LENGTH} tokens)",
    )

    KNN_IDS_PATH = GRAPH_CACHE_DIR / f"common_knn_ids_k{KNN_TOP_K}.npy"
    KNN_SCORES_PATH = GRAPH_CACHE_DIR / f"common_knn_scores_k{KNN_TOP_K}.npy"

    if _valid_npy(KNN_IDS_PATH, (n_docs, KNN_TOP_K)) and _valid_npy(KNN_SCORES_PATH, (n_docs, KNN_TOP_K)):
        knn_ids = np.load(KNN_IDS_PATH, mmap_mode="r")
        knn_scores = np.load(KNN_SCORES_PATH, mmap_mode="r")
        log_data(f"Loaded common directed kNN graph: {knn_ids.shape}")
    else:
        index = faiss.IndexHNSWFlat(int(raw_dapt_embeddings.shape[1]), HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = EF_CONSTRUCTION
        index.hnsw.efSearch = EF_SEARCH

        for start in tqdm(range(0, n_docs, ANN_BATCH_SIZE), desc="[DATA] Build common FAISS HNSW"):
            end = min(start + ANN_BATCH_SIZE, n_docs)
            vectors = np.ascontiguousarray(raw_dapt_embeddings[start:end], dtype=np.float32)
            index.add(vectors)

        ids_tmp = KNN_IDS_PATH.with_name(KNN_IDS_PATH.stem + ".tmp.npy")
        scores_tmp = KNN_SCORES_PATH.with_name(KNN_SCORES_PATH.stem + ".tmp.npy")
        ids_store = np.lib.format.open_memmap(ids_tmp, mode="w+", dtype=np.int32, shape=(n_docs, KNN_TOP_K))
        scores_store = np.lib.format.open_memmap(scores_tmp, mode="w+", dtype=np.float32, shape=(n_docs, KNN_TOP_K))

        for start in tqdm(range(0, n_docs, ANN_BATCH_SIZE), desc="[DATA] Search common kNN"):
            end = min(start + ANN_BATCH_SIZE, n_docs)
            queries = np.ascontiguousarray(raw_dapt_embeddings[start:end], dtype=np.float32)
            scores, ids = index.search(queries, KNN_TOP_K + 1)
            for row, doc_id in enumerate(range(start, end)):
                keep = ids[row] != doc_id
                ids_row = ids[row][keep][:KNN_TOP_K]
                scores_row = scores[row][keep][:KNN_TOP_K]
                ids_store[doc_id] = -1
                scores_store[doc_id] = 0.0
                ids_store[doc_id, :len(ids_row)] = ids_row
                scores_store[doc_id, :len(scores_row)] = scores_row

        ids_store.flush()
        scores_store.flush()
        del ids_store, scores_store, index
        os.replace(ids_tmp, KNN_IDS_PATH)
        os.replace(scores_tmp, KNN_SCORES_PATH)
        knn_ids = np.load(KNN_IDS_PATH, mmap_mode="r")
        knn_scores = np.load(KNN_SCORES_PATH, mmap_mode="r")
        free_gpu_pools()
        log_data(f"Saved common kNN graph: {KNN_IDS_PATH}")

    EDGE_CACHE_PATH = GRAPH_CACHE_DIR / f"common_mutual_edges_k{KNN_TOP_K}.parquet"
    HARD_NEG_CACHE_PATH = GRAPH_CACHE_DIR / f"temporal_hard_negatives_k{KNN_TOP_K}.pkl"

    if EDGE_CACHE_PATH.exists() and HARD_NEG_CACHE_PATH.exists():
        edge_df = pd.read_parquet(EDGE_CACHE_PATH)
        with open(HARD_NEG_CACHE_PATH, "rb") as file:
            temporal_hard_negs = pickle.load(file)
        log_data("Loaded mutual-edge table and temporal hard negatives.")
    else:
        train_mask = np.zeros(n_docs, dtype=bool)
        train_mask[train_ids] = True
        temporal_hard_negs = [[] for _ in range(n_docs)]
        edges = []
        same_event_seconds = SAME_EVENT_HOURS * 3600
        min_hard_neg_seconds = HARD_NEG_MIN_DAYS * 86400
        max_hard_neg_seconds = HARD_NEG_MAX_DAYS * 86400

        for src in tqdm(range(n_docs), desc="[DATA] Mutual edges and temporal hard negatives"):
            t_src = int(doc_ts[src])
            for rank_idx, dst_value in enumerate(knn_ids[src]):
                dst = int(dst_value)
                if dst < 0:
                    continue
                t_dst = int(doc_ts[dst])
                delta = abs(t_src - t_dst) if t_src >= 0 and t_dst >= 0 else -1

                if (
                    train_mask[src] and train_mask[dst]
                    and rank_idx >= HARD_NEG_MIN_RANK
                    and min_hard_neg_seconds <= delta <= max_hard_neg_seconds
                ):
                    temporal_hard_negs[src].append(dst)

                if dst > src and (delta < 0 or delta > same_event_seconds):
                    if np.any(np.asarray(knn_ids[dst]) == src):
                        edges.append((src, dst))

        edge_df = pd.DataFrame(edges, columns=["src", "dst"])
        edge_df.to_parquet(EDGE_CACHE_PATH, index=False)
        with open(HARD_NEG_CACHE_PATH, "wb") as file:
            pickle.dump(temporal_hard_negs, file, protocol=pickle.HIGHEST_PROTOCOL)
        log_data(f"Saved {len(edge_df):,} mutual edges and temporal hard negatives.")

    hn_coverage = sum(bool(temporal_hard_negs[int(i)]) for i in train_ids) / max(1, len(train_ids))
    log_data(f"Common graph: mutual edges={len(edge_df):,} | train docs with temporal hard negatives={hn_coverage:.1%}")

_FINTAGCL_DEFINED_NAMES = ['DAPT_EMBED_PATH', 'EDGE_CACHE_PATH', 'HARD_NEG_CACHE_PATH', 'KNN_IDS_PATH', 'KNN_SCORES_PATH', '_valid_npy', 'delta', 'doc_id', 'dst', 'dst_value', 'edge_df', 'edges', 'encode_corpus_to_fp16_memmap', 'end', 'file', 'hn_coverage', 'ids', 'ids_row', 'ids_store', 'ids_tmp', 'index', 'keep', 'knn_ids', 'knn_scores', 'max_hard_neg_seconds', 'min_hard_neg_seconds', 'queries', 'rank_idx', 'raw_dapt_embeddings', 'row', 'same_event_seconds', 'scores', 'scores_row', 'scores_store', 'scores_tmp', 'src', 'start', 't_dst', 't_src', 'temporal_hard_negs', 'train_mask', 'vectors']
