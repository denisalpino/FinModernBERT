"""Construct weighted STS positive groups from the mutual kNN graph.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import gc
import os
import pickle

import cupy as cp
import numpy as np
import torch
from cuml.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from ..runtime import log_data

_FINTAGCL_IMPORT_NAMES = ("gc", "os", "pickle", "cp", "np", "torch", "TfidfVectorizer", "tqdm", "log_data")


def prepare_stage() -> None:
    global _extract_mutual_knn_edges, _gather_csr_gpu, build_fintagcl_positive_groups, percentile_scale, train_sts_groups, valid_sts_groups
    def percentile_scale(values: np.ndarray, low: float = 5.0, high: float = 95.0) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            return values
        lower, upper = np.percentile(values, [low, high])
        if upper <= lower:
            return np.zeros_like(values)
        return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


    def _extract_mutual_knn_edges(
        sorted_split_ids: np.ndarray,
        knn_ids: np.ndarray,
        knn_scores: np.ndarray,
        show_progress: bool = True,
        split_name: str = "",
        node_chunk_size: int = 65_536,
        cand_chunk_size: int = 1_000_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_split = len(sorted_split_ids)
        k_top = knn_ids.shape[1]
        if n_split == 0 or k_top == 0:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_i16 = np.empty(0, dtype=np.int16)
            empty_f32 = np.empty(0, dtype=np.float32)
            return empty_i32, empty_i32, empty_f32, empty_i16, empty_i16

        local_knn = np.full((n_split, k_top), -1, dtype=np.int32)
        u_parts, v_parts, rank_u_parts = [], [], []

        for start in range(0, n_split, node_chunk_size):
            end = min(start + node_chunk_size, n_split)
            global_nodes = sorted_split_ids[start:end]
            nbr_global = np.asarray(knn_ids[global_nodes], dtype=np.int64)

            valid_global = nbr_global >= 0
            pos = np.searchsorted(sorted_split_ids, np.where(valid_global, nbr_global, 0))
            in_split = valid_global & (pos < n_split) & (sorted_split_ids[np.minimum(pos, n_split - 1)] == nbr_global)

            chunk_local = np.where(in_split, pos, -1).astype(np.int32)
            local_knn[start:end] = chunk_local

            local_u_grid = np.arange(start, end, dtype=np.int32)[:, None]
            upper_mask = chunk_local > local_u_grid
            rows, cols = np.nonzero(upper_mask)
            if len(rows):
                u_parts.append((rows + start).astype(np.int32))
                v_parts.append(chunk_local[rows, cols])
                rank_u_parts.append((cols + 1).astype(np.int16))

        if not u_parts:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_i16 = np.empty(0, dtype=np.int16)
            empty_f32 = np.empty(0, dtype=np.float32)
            return empty_i32, empty_i32, empty_f32, empty_i16, empty_i16

        cand_u = np.concatenate(u_parts)
        cand_v = np.concatenate(v_parts)
        cand_rank_u = np.concatenate(rank_u_parts)
        del u_parts, v_parts, rank_u_parts

        n_cands = len(cand_u)
        mut_u_parts, mut_v_parts, rank_src_parts, rank_dst_parts, s_emb_parts = [], [], [], [], []

        with tqdm(
            total=n_cands,
            desc=f"[DATA] STS mutual kNN ({split_name})",
            unit="edge",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n_cands, cand_chunk_size):
                end = min(start + cand_chunk_size, n_cands)
                u_ch = cand_u[start:end]
                v_ch = cand_v[start:end]
                ru_ch = cand_rank_u[start:end]

                matches = local_knn[v_ch] == u_ch[:, None]
                has_rev = matches.any(axis=1)
                if np.any(has_rev):
                    u_m = u_ch[has_rev]
                    v_m = v_ch[has_rev]
                    ru_m = ru_ch[has_rev]
                    rd_m = (matches[has_rev].argmax(axis=1) + 1).astype(np.int16)

                    mut_u_parts.append(u_m)
                    mut_v_parts.append(v_m)
                    rank_src_parts.append(ru_m)
                    rank_dst_parts.append(rd_m)
                    s_emb_parts.append(
                        np.asarray(knn_scores[sorted_split_ids[u_m], ru_m - 1], dtype=np.float32)
                    )
                pbar.update(end - start)

        del local_knn, cand_u, cand_v, cand_rank_u
        if not mut_u_parts:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_i16 = np.empty(0, dtype=np.int16)
            empty_f32 = np.empty(0, dtype=np.float32)
            return empty_i32, empty_i32, empty_f32, empty_i16, empty_i16

        return (
            np.concatenate(mut_u_parts),
            np.concatenate(mut_v_parts),
            np.concatenate(s_emb_parts),
            np.concatenate(rank_src_parts),
            np.concatenate(rank_dst_parts),
        )


    def _gather_csr_gpu(
        row_ids: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        n_vocab: int,
    ):
        from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix

        starts = indptr[row_ids]
        ends = indptr[row_ids + 1]
        lengths = ends - starts
        out_indptr = np.empty(len(row_ids) + 1, dtype=np.int32)
        out_indptr[0] = 0
        np.cumsum(lengths, out=out_indptr[1:])
        total_nnz = int(out_indptr[-1])
        if total_nnz == 0:
            return cp_csr_matrix((len(row_ids), n_vocab), dtype=cp.float32)

        row_offsets = np.repeat(starts - out_indptr[:-1], lengths)
        flat_pos = np.arange(total_nnz, dtype=np.int64) + row_offsets
        out_indices = cp.asarray(indices[flat_pos])
        out_data = cp.asarray(data[flat_pos])
        return cp_csr_matrix(
            (out_data, out_indices, cp.asarray(out_indptr)),
            shape=(len(row_ids), n_vocab),
        )


    def build_fintagcl_positive_groups(
        split_doc_ids: np.ndarray,
        split_name: str,
        show_progress: bool = True,
        tf_fit_max_docs: int = 65_536,
        tf_chunk_size: int = 8_192,
        lex_chunk_size: int = 32_768,
        max_doc_chars: int = 32_768,
    ) -> dict:
        """Build weighted STS positives from the shared 512-token directed kNN graph."""
        cache_path = STS_POSITIVE_CACHE_DIR / f"positive_groups_{split_name}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as file:
                cached_groups = pickle.load(file)
            log_data(f"Loaded STS {split_name} positive groups: {len(cached_groups):,} anchors")
            return cached_groups

        sorted_split_ids = np.sort(np.unique(np.asarray(split_doc_ids, dtype=np.int64)))
        n_split = len(sorted_split_ids)

        with tqdm(
            total=4,
            desc=f"[DATA] STS positives ({split_name})",
            unit="stage",
            leave=True,
            disable=not show_progress,
        ) as stage_bar:
            # Stage 1: fast mutual-edge lookup without Python dictionaries or per-edge loops.
            stage_bar.set_postfix_str("mutual kNN graph")
            u_local, v_local, s_emb, rank_src, rank_dst = _extract_mutual_knn_edges(
                sorted_split_ids=sorted_split_ids,
                knn_ids=knn_ids,
                knn_scores=knn_scores,
                show_progress=show_progress,
                split_name=split_name,
            )
            n_mutual = len(u_local)
            if n_mutual == 0:
                raise RuntimeError(f"No mutual kNN edges found for STS {split_name} split.")
            stage_bar.update(1)

            # Stage 2: fit TF-IDF on a bounded sample and transform only the required documents in chunks.
            stage_bar.set_postfix_str("TF-IDF fit & chunked transform")
            gc.collect()
            if "torch" in globals() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            cp.get_default_memory_pool().free_all_blocks()

            used_local, inv_edges = np.unique(np.concatenate([u_local, v_local]), return_inverse=True)
            u_used = inv_edges[:n_mutual].astype(np.int32, copy=False)
            v_used = inv_edges[n_mutual:].astype(np.int32, copy=False)
            used_doc_ids = sorted_split_ids[used_local]
            n_used = len(used_doc_ids)

            rng_tf = np.random.default_rng(42)
            if n_split > tf_fit_max_docs:
                fit_doc_ids = rng_tf.choice(sorted_split_ids, size=tf_fit_max_docs, replace=False)
            else:
                fit_doc_ids = sorted_split_ids

            fit_docs = [CORPUS_FULL_DOCS[int(doc_id)][:max_doc_chars] for doc_id in fit_doc_ids]
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1 if len(fit_docs) < 20 else 2,
                max_df=0.98,
                max_features=1_000_000,
                sublinear_tf=True,
                dtype=np.float32,
                output_type="cupy",
            )
            vectorizer.fit(fit_docs)
            del fit_docs, fit_doc_ids
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()

            indptr_parts = [np.zeros(1, dtype=np.int64)]
            indices_parts = []
            data_parts = []
            nnz_offset = np.int64(0)
            n_vocab = 0

            with tqdm(
                total=n_used,
                desc=f"[DATA] STS TF-IDF transform ({split_name})",
                unit="doc",
                unit_scale=True,
                leave=False,
                disable=not show_progress,
            ) as tf_bar:
                for start in range(0, n_used, tf_chunk_size):
                    end = min(start + tf_chunk_size, n_used)
                    chunk_docs = [CORPUS_FULL_DOCS[int(doc_id)][:max_doc_chars] for doc_id in used_doc_ids[start:end]]
                    tfidf_chunk = vectorizer.transform(chunk_docs).get()
                    n_vocab = int(tfidf_chunk.shape[1])

                    indptr_parts.append(tfidf_chunk.indptr[1:].astype(np.int64) + nnz_offset)
                    indices_parts.append(tfidf_chunk.indices.astype(np.int32, copy=False))
                    data_parts.append(tfidf_chunk.data.astype(np.float32, copy=False))
                    nnz_offset += np.int64(tfidf_chunk.nnz)

                    del chunk_docs, tfidf_chunk
                    cp.get_default_memory_pool().free_all_blocks()
                    tf_bar.update(end - start)

            del vectorizer, used_local, used_doc_ids, inv_edges
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()

            tfidf_indptr = np.concatenate(indptr_parts)
            tfidf_indices = np.concatenate(indices_parts) if indices_parts else np.empty(0, dtype=np.int32)
            tfidf_data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.float32)
            del indptr_parts, indices_parts, data_parts
            stage_bar.update(1)

            # Stage 3: compute lexical similarity in GPU chunks (bounded per-batch VRAM).
            stage_bar.set_postfix_str("lexical scoring (GPU)")
            s_lex = np.empty(n_mutual, dtype=np.float32)
            with tqdm(
                total=n_mutual,
                desc=f"[DATA] STS lexical similarity ({split_name})",
                unit="edge",
                unit_scale=True,
                leave=False,
                disable=not show_progress,
            ) as lex_bar:
                for start in range(0, n_mutual, lex_chunk_size):
                    end = min(start + lex_chunk_size, n_mutual)
                    a_gpu = _gather_csr_gpu(u_used[start:end], tfidf_indptr, tfidf_indices, tfidf_data, n_vocab)
                    b_gpu = _gather_csr_gpu(v_used[start:end], tfidf_indptr, tfidf_indices, tfidf_data, n_vocab)
                    chunk_scores = a_gpu.multiply(b_gpu).sum(axis=1)
                    s_lex[start:end] = cp.asnumpy(chunk_scores).ravel()
                    del a_gpu, b_gpu, chunk_scores
                    cp.get_default_memory_pool().free_all_blocks()
                    lex_bar.update(end - start)

            del tfidf_indptr, tfidf_indices, tfidf_data, u_used, v_used
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            stage_bar.update(1)

            # Stage 4: compute edge weights, filter early, and group with NumPy lexsort.
            stage_bar.set_postfix_str("weighting & top-M grouping")
            q_emb = percentile_scale(s_emb)
            q_lex = percentile_scale(s_lex)
            q_rank = np.exp(
                -((rank_src.astype(np.float32) - 1.0) + (rank_dst.astype(np.float32) - 1.0))
                / (2.0 * FINTAGCL_RANK_TAU)
            ).astype(np.float32)
            weights = np.clip(
                FINTAGCL_ALPHA * q_emb + FINTAGCL_BETA * q_rank + FINTAGCL_GAMMA * q_lex,
                0.0,
                1.0,
            ).astype(np.float32)
            del s_emb, s_lex, rank_src, rank_dst, q_emb, q_lex, q_rank

            keep = weights >= FINTAGCL_POSITIVE_MIN_WEIGHT
            src_global = sorted_split_ids[u_local[keep]]
            dst_global = sorted_split_ids[v_local[keep]]
            w_kept = weights[keep]
            del u_local, v_local, weights, keep

            anchors = np.concatenate([src_global, dst_global])
            neighbors = np.concatenate([dst_global, src_global])
            dir_weights = np.concatenate([w_kept, w_kept])
            del src_global, dst_global, w_kept

            if len(anchors) == 0:
                raise RuntimeError(
                    f"No STS positive groups survived thresholds for {split_name}; "
                    "inspect FINTAGCL_POSITIVE_MIN_WEIGHT and common graph quality."
                )

            order = np.lexsort((neighbors, -dir_weights, anchors))
            anchors = anchors[order]
            neighbors = neighbors[order]
            dir_weights = dir_weights[order]
            del order

            unique_anchors, group_starts = np.unique(anchors, return_index=True)
            group_ends = np.append(group_starts[1:], len(anchors))
            selected_positive_edges = 0

            groups = {}
            for anchor_id, start, end in zip(unique_anchors.tolist(), group_starts.tolist(), group_ends.tolist()):
                top_end = min(end, start + FINTAGCL_POSITIVE_TOP_M)
                groups[anchor_id] = {
                    "positive_ids": neighbors[start:top_end].tolist(),
                    "weights": dir_weights[start:top_end].tolist(),
                }
                selected_positive_edges += top_end - start

            del anchors, neighbors, dir_weights, unique_anchors, group_starts, group_ends
            gc.collect()

            tmp_path = cache_path.with_name(cache_path.stem + ".tmp.pkl")
            with open(tmp_path, "wb") as file:
                pickle.dump(groups, file, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_path)

            stage_bar.set_postfix_str(f"done ({len(groups):,} anchors)")
            stage_bar.update(1)

        log_data(
            f"Built STS {split_name} from common graph: "
            f"mutual_edges={n_mutual:,} | anchors={len(groups):,} | "
            f"selected_positive_edges={selected_positive_edges:,}"
        )
        return groups


    train_sts_groups = build_fintagcl_positive_groups(train_ids, "train")
    valid_sts_groups = build_fintagcl_positive_groups(valid_ids, "valid")

    log_data(
        f"Shared data ready is ready | common graph={knn_ids.shape} | "
        f"STS anchors train={len(train_sts_groups):,}, valid={len(valid_sts_groups):,}"
    )

_FINTAGCL_DEFINED_NAMES = ['_extract_mutual_knn_edges', '_gather_csr_gpu', 'build_fintagcl_positive_groups', 'percentile_scale', 'train_sts_groups', 'valid_sts_groups']
