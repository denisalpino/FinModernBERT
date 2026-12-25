"""Create Jasper/DAPT teacher pools and sentence/document similarity pairs for Pair and Classification.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import gc
import os
import pickle
import re

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer as TeacherSentenceTransformer
from tqdm.auto import tqdm
from transformers import AutoModelForMaskedLM

from ..runtime import free_gpu_pools, get_encoder, log_data

_FINTAGCL_IMPORT_NAMES = ("gc", "os", "pickle", "re", "faiss", "np", "pd", "torch", "F", "TeacherSentenceTransformer", "tqdm", "AutoModelForMaskedLM", "free_gpu_pools", "get_encoder", "log_data")


def prepare_stage() -> None:
    global POOL_CACHE_FILE, _NUM_RE, _POLARITY_COMPILED, _POLARITY_SWAPS, _dot_products_fp32_chunked, _pick_random_valid_col, _score_pairs_from_subset, _search_knn_local, all_train_sentence_ids, base_sentence_doc_ids, base_sentence_texts, build_pure_neural_doc_pool, build_pure_neural_sent_pool, encode_with_teacher, extract_sentences_from_corpus, file, make_financial_hard_negative_sentence, negative_text, new_sentence_id, original_sentence_id, original_train_sentence_ids, original_valid_sentence_ids, pools, rng_synthetic, sampled_for_synthetic, sent_texts_all, sentence_doc_ids, sentence_teacher_embeddings, synthetic_pairs, teacher_doc_embeddings, tmp_pool_path, train_doc_mask, train_doc_pool, train_nat_sent_pool, train_pair_sent_pool, valid_doc_pool, valid_nat_sent_pool
    _POLARITY_SWAPS = [
        (r"\brose\b", "fell"), (r"\bfell\b", "rose"),
        (r"\bincreased\b", "decreased"), (r"\bdecreased\b", "increased"),
        (r"\bincrease\b", "decrease"), (r"\bdecrease\b", "increase"),
        (r"\bgained\b", "lost"), (r"\blost\b", "gained"),
        (r"\bhigher\b", "lower"), (r"\blower\b", "higher"),
        (r"\bbeat\b", "missed"), (r"\bmissed\b", "beat"),
        (r"\bprofit\b", "loss"), (r"\bloss\b", "profit"),
        (r"\bsurged\b", "plunged"), (r"\bplunged\b", "surged"),
        (r"\bgrowth\b", "decline"), (r"\bdecline\b", "growth"),
        (r"\bupgraded\b", "downgraded"), (r"\bdowngraded\b", "upgraded"),
        (r"\bbuy\b", "sell"), (r"\bsell\b", "buy"),
        (r"\babove\b", "below"), (r"\bbelow\b", "above"),
    ]
    _POLARITY_COMPILED = [(re.compile(pattern, flags=re.IGNORECASE), replacement) for pattern, replacement in _POLARITY_SWAPS]
    _NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(%|percent|billion|million)?\b", flags=re.IGNORECASE)


    def make_financial_hard_negative_sentence(sentence: str, rng: np.random.Generator) -> str | None:
        """Create a sentence-level financial polarity/numeric contradiction for the Pair pool."""
        modified = sentence
        swapped = False
        for index in rng.permutation(len(_POLARITY_COMPILED)):
            pattern, replacement = _POLARITY_COMPILED[int(index)]
            modified, count = pattern.subn(replacement, modified, count=1)
            if count:
                swapped = True
                break

        def perturb_number(match):
            value = float(match.group(1))
            unit = match.group(2) or ""
            factor = float(rng.choice([0.35, 1.85, 2.40]))
            new_value = round(value * factor + 1.5, 1)
            spacing = " " if unit and match.group(0)[len(match.group(1)):].startswith(" ") else ""
            return f"{new_value:g}{spacing}{unit}"

        modified, num_count = _NUM_RE.subn(perturb_number, modified, count=1)
        swapped = swapped or num_count > 0
        return modified if swapped and modified != sentence else None


    def extract_sentences_from_corpus(texts: list[str], max_per_doc: int = MAX_SENTS_PER_DOC):
        sentence_texts, sentence_doc_ids = [], []
        splitter = re.compile(r"(?<=[.!?])\s+")
        for doc_id, text in enumerate(texts):
            parts = [part.strip() for part in splitter.split(text) if 35 <= len(part.strip()) <= 320]
            if not parts:
                snippet = text[:280].strip()
                if len(snippet) >= 25:
                    parts = [snippet]
            for sentence in parts[:max_per_doc]:
                sentence_texts.append(sentence)
                sentence_doc_ids.append(doc_id)
        return sentence_texts, np.asarray(sentence_doc_ids, dtype=np.int64)


    def _dot_products_fp32_chunked(
        emb_a: np.ndarray,
        idx_a: np.ndarray,
        emb_b: np.ndarray,
        idx_b: np.ndarray,
        chunk_size: int = 100_000,
    ) -> np.ndarray:
        """Compute exact FP32 dot products over FP16 memmaps in bounded-RAM chunks."""
        n = len(idx_a)
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            a = np.asarray(emb_a[idx_a[start:end]], dtype=np.float32)
            b = np.asarray(emb_b[idx_b[start:end]], dtype=np.float32)
            out[start:end] = np.sum(a * b, axis=1)
        return out


    def encode_with_teacher(
        texts: list[str],
        max_length: int,
        batch_size: int = 32,
        cache_tag: str = "teacher",
        chunk_multiplier: int = 64,
    ) -> np.ndarray:
        """Stream teacher embeddings directly into an FP16 .npy memmap without holding full FP32 arrays in RAM."""
        if not texts:
            raise ValueError(f"encode_with_teacher received empty texts for {cache_tag}.")

        cache_path = TEACHER_CACHE_DIR / f"{cache_tag}_n{len(texts)}_len{max_length}_fp16.npy"
        if _valid_npy(cache_path):
            cached = np.load(cache_path, mmap_mode="r")
            if cached.shape[0] == len(texts) and cached.dtype == np.float16:
                log_data(f"Loaded FP16 memmap teacher embeddings: {cache_path} {cached.shape}")
                return cached

        free_gpu_pools()
        tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npy")
        if tmp_path.exists():
            tmp_path.unlink()

        macro_chunk = max(batch_size * chunk_multiplier, 2048)
        store = None

        try:
            log_data(f"Loading teacher {TEACHER_MODEL_NAME}: n={len(texts):,}, max_length={max_length}, batch_size={batch_size}")
            teacher = TeacherSentenceTransformer(
                TEACHER_MODEL_NAME,
                device=DEVICE,
                trust_remote_code=True,
                model_kwargs={"dtype": MODEL_DTYPE},
            )
            teacher.max_seq_length = max_length

            for start in tqdm(range(0, len(texts), macro_chunk), desc=f"[DATA] Teacher FP16 ({cache_tag})"):
                end = min(start + macro_chunk, len(texts))
                chunk_vecs = teacher.encode(
                    texts[start:end],
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                ).astype(np.float32)
                if not np.isfinite(chunk_vecs).all():
                    raise FloatingPointError(f"Teacher embeddings contain non-finite values in {start}:{end}: {cache_tag}")

                if store is None:
                    store = np.lib.format.open_memmap(
                        tmp_path,
                        mode="w+",
                        dtype=np.float16,
                        shape=(len(texts), int(chunk_vecs.shape[1])),
                    )
                store[start:end] = chunk_vecs.astype(np.float16)

            del teacher
            free_gpu_pools()
        except Exception as error:
            if store is not None:
                del store
                store = None
            if tmp_path.exists():
                tmp_path.unlink()

            log_data(f"Teacher unavailable ({error!r}); using merged DAPT as a fallback teacher (FP16 memmap).")
            fallback = AutoModelForMaskedLM.from_pretrained(
                MERGED_DAPT_DIR,
                dtype=MODEL_DTYPE,
                attn_implementation="flash_attention_2",
                use_kernels=False,
            ).to(DEVICE)
            fallback.eval()
            hidden_size = int(fallback.config.hidden_size)
            store = np.lib.format.open_memmap(
                tmp_path,
                mode="w+",
                dtype=np.float16,
                shape=(len(texts), hidden_size),
            )
            with torch.inference_mode():
                for start in tqdm(range(0, len(texts), batch_size), desc=f"[DATA] Fallback teacher FP16 ({max_length})"):
                    end = min(start + batch_size, len(texts))
                    batch = tokenizer(
                        texts[start:end], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt",
                    )
                    batch = {key: value.to(DEVICE) for key, value in batch.items()}
                    hidden = get_encoder(fallback)(**batch, return_dict=True).last_hidden_state.float()
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                    vecs = F.normalize(pooled, p=2, dim=1).cpu().numpy()
                    if not np.isfinite(vecs).all():
                        raise FloatingPointError(f"Fallback teacher embeddings contain non-finite values: {cache_tag}")
                    store[start:end] = vecs.astype(np.float16)
            del fallback
            free_gpu_pools()

        store.flush()
        del store
        os.replace(tmp_path, cache_path)
        log_data(f"Saved FP16 memmap teacher embeddings: {cache_path}")
        return np.load(cache_path, mmap_mode="r")


    def _search_knn_local(
        embeddings_fp16: np.ndarray,
        anchors_local: np.ndarray,
        k: int = 12,
        q_chunk_size: int = 4096,
        db_chunk_size: int = 131_072,
        show_progress: bool = True,
        desc: str = "kNN search",
    ) -> np.ndarray:
        n_total = len(embeddings_fp16)
        n_queries = len(anchors_local)
        k = min(k, n_total)
        if n_queries == 0 or k == 0:
            return np.empty((n_queries, 0), dtype=np.int64)

        if torch.cuda.is_available():
            neighbors = np.empty((n_queries, k), dtype=np.int64)
            n_q_chunks = (n_queries + q_chunk_size - 1) // q_chunk_size
            n_db_chunks = (n_total + db_chunk_size - 1) // db_chunk_size
            total_blocks = n_q_chunks * n_db_chunks

            with (
                torch.inference_mode(),
                tqdm(
                    total=total_blocks,
                    desc=f"{desc} (GPU)",
                    unit="blk",
                    leave=False,
                    disable=not show_progress,
                ) as pbar,
            ):
                for q_start in range(0, n_queries, q_chunk_size):
                    q_end = min(q_start + q_chunk_size, n_queries)
                    q_gpu = torch.from_numpy(embeddings_fp16[anchors_local[q_start:q_end]]).to(
                        device="cuda", dtype=torch.float16, non_blocking=True
                    )
                    best_scores = torch.full((q_end - q_start, k), -float("inf"), device="cuda", dtype=torch.float16)
                    best_indices = torch.full((q_end - q_start, k), -1, device="cuda", dtype=torch.int64)

                    for db_start in range(0, n_total, db_chunk_size):
                        db_end = min(db_start + db_chunk_size, n_total)
                        db_gpu = torch.from_numpy(embeddings_fp16[db_start:db_end]).to(
                            device="cuda", dtype=torch.float16, non_blocking=True
                        )
                        sims = torch.matmul(q_gpu, db_gpu.T)
                        cur_k = min(k, db_end - db_start)
                        chunk_scores, chunk_idx = torch.topk(sims, k=cur_k, dim=1)
                        chunk_idx = chunk_idx + db_start

                        merged_scores = torch.cat([best_scores, chunk_scores], dim=1)
                        merged_indices = torch.cat([best_indices, chunk_idx], dim=1)
                        best_scores, top_pos = torch.topk(merged_scores, k=k, dim=1)
                        best_indices = torch.gather(merged_indices, 1, top_pos)
                        pbar.update(1)

                    neighbors[q_start:q_end] = best_indices.cpu().numpy()
            return neighbors

        # CPU fallback (IVFFlat / FlatIP)
        with tqdm(
            total=3,
            desc=f"{desc} (CPU FAISS)",
            unit="step",
            leave=False,
            disable=not show_progress,
        ) as pbar:
            db_f32 = np.ascontiguousarray(embeddings_fp16, dtype=np.float32)
            q_f32 = np.ascontiguousarray(db_f32[anchors_local], dtype=np.float32)
            dim = db_f32.shape[1]
            pbar.update(1)

            if n_total <= 20_000:
                index = faiss.IndexFlatIP(dim)
                index.add(db_f32)
                pbar.update(1)
            else:
                nlist = min(4096, max(64, int(np.sqrt(n_total))))
                quantizer = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
                train_idx = np.linspace(0, n_total - 1, num=min(n_total, max(nlist * 32, 32_768)), dtype=np.int64)
                index.train(db_f32[train_idx])
                index.add(db_f32)
                min_nprobe = ((k * nlist + n_total - 1) // max(1, n_total)) * 4
                index.nprobe = min(nlist, max(16, min_nprobe))
                pbar.update(1)

            _, neighbors = index.search(q_f32, k)
            pbar.update(1)
        return neighbors


    def _pick_random_valid_col(valid_mask: np.ndarray, rng_local: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        has_cand = valid_mask.any(axis=1)
        valid_rows = np.flatnonzero(has_cand)
        if len(valid_rows) == 0:
            return valid_rows, np.empty(0, dtype=np.int64)
        vm = valid_mask[valid_rows]
        counts = vm.sum(axis=1)
        picks = rng_local.integers(0, counts)
        cum = np.cumsum(vm, axis=1, dtype=np.int16)
        chosen_cols = (cum == (picks[:, None] + 1)).argmax(axis=1)
        return valid_rows, chosen_cols


    def _score_pairs_from_subset(
        sorted_ids: np.ndarray,
        subset_fp16: np.ndarray,
        embeddings_memmap: np.ndarray,
        pairs: np.ndarray,
        chunk_size: int = 8_192,
        show_progress: bool = True,
        desc: str = "Scoring pairs",
    ) -> np.ndarray:
        n_pairs = len(pairs)
        scores = np.empty(n_pairs, dtype=np.float32)
        if n_pairs == 0:
            return scores

        use_cuda = torch.cuda.is_available()
        with tqdm(
            total=n_pairs,
            desc=desc,
            unit="pair",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            n_sub = len(sorted_ids)
            if n_sub > 0:
                pos_l = np.searchsorted(sorted_ids, pairs[:, 0])
                pos_r = np.searchsorted(sorted_ids, pairs[:, 1])
                in_sub = (
                    (pos_l < n_sub)
                    & (pos_r < n_sub)
                    & (sorted_ids[np.minimum(pos_l, n_sub - 1)] == pairs[:, 0])
                    & (sorted_ids[np.minimum(pos_r, n_sub - 1)] == pairs[:, 1])
                )
            else:
                pos_l = pos_r = np.empty(0, dtype=np.int64)
                in_sub = np.zeros(n_pairs, dtype=bool)

            sub_rows = np.flatnonzero(in_sub)
            with torch.inference_mode():
                for start in range(0, len(sub_rows), chunk_size):
                    rows = sub_rows[start : start + chunk_size]
                    if use_cuda:
                        a_gpu = torch.from_numpy(subset_fp16[pos_l[rows]]).to(device="cuda", dtype=torch.float32)
                        b_gpu = torch.from_numpy(subset_fp16[pos_r[rows]]).to(device="cuda", dtype=torch.float32)
                        scores[rows] = (a_gpu * b_gpu).sum(dim=1).cpu().numpy()
                    else:
                        a = subset_fp16[pos_l[rows]].astype(np.float32)
                        b = subset_fp16[pos_r[rows]].astype(np.float32)
                        np.multiply(a, b, out=a)
                        scores[rows] = a.sum(axis=1)
                    pbar.update(len(rows))

            if not np.all(in_sub):
                ext_rows = np.flatnonzero(~in_sub)
                scores[ext_rows] = _dot_products_fp32_chunked(
                    embeddings_memmap,
                    pairs[ext_rows, 0],
                    embeddings_memmap,
                    pairs[ext_rows, 1],
                )
                pbar.update(len(ext_rows))

        return scores


    def build_pure_neural_sent_pool(
        split_sent_ids: np.ndarray,
        extra_hard_pairs: np.ndarray,
        sentence_teacher_embeddings: np.ndarray,
        sentence_doc_ids: np.ndarray,
        max_pairs: int,
        seed: int,
        show_progress: bool = True,
        desc_prefix: str = "",
    ) -> dict:
        prefix = f"[{desc_prefix}] " if desc_prefix else ""
        rng_local = np.random.default_rng(seed)
        n_sents = len(split_sent_ids)
        n_target = min(max_pairs, n_sents * 2)
        has_hard = len(extra_hard_pairs) > 0
        n_knn = int(n_target * (0.45 if has_hard else 0.55))
        n_random = int(n_target * (0.35 if has_hard else 0.45))

        with tqdm(
            total=4,
            desc=f"{prefix}Sent pool",
            unit="stage",
            leave=True,
            disable=not show_progress,
        ) as stage_bar:
            # Stage 1: stream the memmap into RAM.
            stage_bar.set_postfix_str("loading embeddings")
            sorted_sent_ids = np.sort(np.asarray(split_sent_ids, dtype=np.int64))
            subset_fp16 = np.ascontiguousarray(sentence_teacher_embeddings[sorted_sent_ids], dtype=np.float16)
            stage_bar.update(1)

            # Stage 2: search for nearest neighbors.
            stage_bar.set_postfix_str("kNN search")
            anchors_local = rng_local.choice(n_sents, size=min(n_knn, n_sents), replace=False) if n_sents > 0 else np.empty(0, dtype=np.int64)
            neighbors_local = _search_knn_local(
                subset_fp16,
                anchors_local,
                k=12,
                show_progress=show_progress,
                desc=f"{prefix}kNN search",
            )
            stage_bar.update(1)

            # Stage 3: vectorized filtering and pair sampling.
            stage_bar.set_postfix_str("filtering & sampling")
            if len(anchors_local) > 0 and neighbors_local.shape[1] > 0:
                valid_nbr = neighbors_local >= 0
                safe_nbr = np.where(valid_nbr, neighbors_local, 0)
                cand_global = sorted_sent_ids[safe_nbr]
                anchor_global = sorted_sent_ids[anchors_local]

                diff_doc = valid_nbr & (sentence_doc_ids[cand_global] != sentence_doc_ids[anchor_global, None])
                valid_rows, chosen_col = _pick_random_valid_col(diff_doc, rng_local)
                knn_pairs = np.column_stack([
                    anchor_global[valid_rows],
                    cand_global[valid_rows, chosen_col],
                ]).astype(np.int64)
                del valid_nbr, safe_nbr, cand_global, anchor_global, diff_doc, valid_rows, chosen_col
            else:
                knn_pairs = np.empty((0, 2), dtype=np.int64)

            del neighbors_local, anchors_local
            if "gc" in globals():
                gc.collect()

            if n_sents > 1 and n_random > 0:
                left = rng_local.choice(sorted_sent_ids, size=n_random, replace=True)
                right = rng_local.choice(sorted_sent_ids, size=n_random, replace=True)
                keep = sentence_doc_ids[left] != sentence_doc_ids[right]
                random_pairs = np.column_stack([left[keep], right[keep]]).astype(np.int64)
                del left, right, keep
            else:
                random_pairs = np.empty((0, 2), dtype=np.int64)

            candidate_parts = [part for part in (knn_pairs, random_pairs, extra_hard_pairs) if len(part)]
            if not candidate_parts:
                del subset_fp16
                stage_bar.update(2)
                return {
                    "pairs": np.empty((0, 2), dtype=np.int64),
                    "scores": np.empty(0, dtype=np.float32),
                    "source": np.empty(0, dtype=np.int8),
                }

            source_parts = [
                np.full(len(part), source_id, dtype=np.int8)
                for source_id, part in enumerate((knn_pairs, random_pairs, extra_hard_pairs))
                if len(part)
            ]
            pairs = np.concatenate(candidate_parts, axis=0)
            sources = np.concatenate(source_parts, axis=0)
            del knn_pairs, random_pairs, candidate_parts, source_parts
            stage_bar.update(1)

            # Stage 4: compute similarity scores for all sampled pairs.
            stage_bar.set_postfix_str("scoring pairs")
            scores = _score_pairs_from_subset(
                sorted_ids=sorted_sent_ids,
                subset_fp16=subset_fp16,
                embeddings_memmap=sentence_teacher_embeddings,
                pairs=pairs,
                show_progress=show_progress,
                desc=f"{prefix}Scoring pairs",
            )
            del subset_fp16
            if "gc" in globals():
                gc.collect()

            if has_hard:
                hard_mask = sources == 2
                scores[hard_mask] = np.minimum(scores[hard_mask], 0.78)
            valid = np.isfinite(scores)
            stage_bar.set_postfix_str(f"done ({int(valid.sum()):,} pairs)")
            stage_bar.update(1)

        return {"pairs": pairs[valid], "scores": scores[valid], "source": sources[valid]}


    def build_pure_neural_doc_pool(
        node_ids: np.ndarray,
        edge_frame: pd.DataFrame,
        teacher_doc_embeddings: np.ndarray,
        dapt_doc_embeddings: np.ndarray,
        max_pairs: int,
        seed: int,
        show_progress: bool = True,
        desc_prefix: str = "",
    ) -> dict:
        prefix = f"[{desc_prefix}] " if desc_prefix else ""
        rng_local = np.random.default_rng(seed)
        sorted_node_ids = np.sort(np.asarray(node_ids, dtype=np.int64))
        n_nodes = len(sorted_node_ids)

        with tqdm(
            total=5,
            desc=f"{prefix}Doc pool",
            unit="stage",
            leave=True,
            disable=not show_progress,
        ) as stage_bar:
            # Stage 1: filter graph edges in chunks and stream teacher embeddings into RAM.
            stage_bar.set_postfix_str("filtering graph & loading teacher")
            n_edges = len(edge_frame)
            if n_nodes > 0 and n_edges > 0:
                src_all = edge_frame["src"].to_numpy(dtype=np.int64, copy=False)
                dst_all = edge_frame["dst"].to_numpy(dtype=np.int64, copy=False)
                graph_chunks = []
                edge_chunk = 1_000_000
                for e_start in range(0, n_edges, edge_chunk):
                    e_end = min(e_start + edge_chunk, n_edges)
                    src = src_all[e_start:e_end]
                    dst = dst_all[e_start:e_end]
                    pos_src = np.searchsorted(sorted_node_ids, src)
                    pos_dst = np.searchsorted(sorted_node_ids, dst)
                    in_nodes = (
                        (pos_src < n_nodes)
                        & (pos_dst < n_nodes)
                        & (sorted_node_ids[np.minimum(pos_src, n_nodes - 1)] == src)
                        & (sorted_node_ids[np.minimum(pos_dst, n_nodes - 1)] == dst)
                    )
                    if np.any(in_nodes):
                        graph_chunks.append(np.column_stack([src[in_nodes], dst[in_nodes]]).astype(np.int64))
                graph_pairs = np.concatenate(graph_chunks, axis=0) if graph_chunks else np.empty((0, 2), dtype=np.int64)
                del graph_chunks
            else:
                graph_pairs = np.empty((0, 2), dtype=np.int64)

            if len(graph_pairs) > max_pairs:
                graph_pairs = graph_pairs[rng_local.choice(len(graph_pairs), size=max_pairs, replace=False)]

            subset_teacher_fp16 = np.ascontiguousarray(teacher_doc_embeddings[sorted_node_ids], dtype=np.float16)
            stage_bar.update(1)

            # Stage 2: retrieve the top-220 neighbors in teacher space.
            stage_bar.set_postfix_str("kNN search (k=220)")
            n_mid = max(200, len(graph_pairs))
            k_search = min(220, n_nodes)
            anchors_local = (
                rng_local.choice(n_nodes, size=min(n_mid, n_nodes), replace=False)
                if n_nodes > 0
                else np.empty(0, dtype=np.int64)
            )
            neighbors_local = _search_knn_local(
                subset_teacher_fp16,
                anchors_local,
                k=k_search,
                show_progress=show_progress,
                desc=f"{prefix}Doc kNN search",
            )
            stage_bar.update(1)

            # Stage 3: vectorized middle-rank selection (rank >= 40) and release of kNN buffers.
            stage_bar.set_postfix_str("sampling middle & random pairs")
            lower_rank = min(40, max(0, k_search - 1))
            if len(anchors_local) > 0 and neighbors_local.shape[1] > lower_rank:
                tail_nbrs = neighbors_local[:, lower_rank:]
                valid_mask = (tail_nbrs >= 0) & (tail_nbrs != anchors_local[:, None])
                valid_rows, chosen_col = _pick_random_valid_col(valid_mask, rng_local)
                chosen_local = tail_nbrs[valid_rows, chosen_col]
                middle_pairs = np.column_stack([
                    sorted_node_ids[anchors_local[valid_rows]],
                    sorted_node_ids[chosen_local],
                ]).astype(np.int64)
                del tail_nbrs, valid_mask, valid_rows, chosen_col, chosen_local
            else:
                middle_pairs = np.empty((0, 2), dtype=np.int64)

            del neighbors_local, anchors_local
            if "gc" in globals():
                gc.collect()

            n_random = max(200, len(graph_pairs))
            if n_nodes > 1:
                left = rng_local.choice(sorted_node_ids, size=n_random, replace=True)
                right = rng_local.choice(sorted_node_ids, size=n_random, replace=True)
                keep = left != right
                random_pairs = np.column_stack([left[keep], right[keep]]).astype(np.int64)
                del left, right, keep
            else:
                random_pairs = np.empty((0, 2), dtype=np.int64)

            pair_parts, source_parts = [], []
            for source_id, pair_array in enumerate((graph_pairs, middle_pairs, random_pairs)):
                if len(pair_array):
                    pair_parts.append(pair_array)
                    source_parts.append(np.full(len(pair_array), source_id, dtype=np.int8))

            if not pair_parts:
                del subset_teacher_fp16
                stage_bar.update(3)
                return {
                    "pairs": np.empty((0, 2), dtype=np.int64),
                    "scores": np.empty(0, dtype=np.float32),
                    "source": np.empty(0, dtype=np.int8),
                }

            pairs = np.concatenate(pair_parts, axis=0)
            sources = np.concatenate(source_parts, axis=0)
            del graph_pairs, middle_pairs, random_pairs, pair_parts, source_parts
            if "gc" in globals():
                gc.collect()
            stage_bar.update(1)

            # Stage 4: compute teacher scores and release the teacher buffer before reading DAPT embeddings.
            stage_bar.set_postfix_str("scoring teacher pairs")
            teacher_scores = _score_pairs_from_subset(
                sorted_ids=sorted_node_ids,
                subset_fp16=subset_teacher_fp16,
                embeddings_memmap=teacher_doc_embeddings,
                pairs=pairs,
                show_progress=show_progress,
                desc=f"{prefix}Teacher scores",
            )
            del subset_teacher_fp16
            if "gc" in globals():
                gc.collect()
            stage_bar.update(1)

            # Stage 5: stream DAPT embeddings, compute DAPT scores, and combine the signals.
            stage_bar.set_postfix_str("scoring dapt pairs")
            subset_dapt_fp16 = np.ascontiguousarray(dapt_doc_embeddings[sorted_node_ids], dtype=np.float16)
            dapt_scores = _score_pairs_from_subset(
                sorted_ids=sorted_node_ids,
                subset_fp16=subset_dapt_fp16,
                embeddings_memmap=dapt_doc_embeddings,
                pairs=pairs,
                show_progress=show_progress,
                desc=f"{prefix}DAPT scores",
            )
            del subset_dapt_fp16
            if "gc" in globals():
                gc.collect()

            scores = (0.70 * teacher_scores + 0.30 * dapt_scores).astype(np.float32)
            del teacher_scores, dapt_scores
            valid = np.isfinite(scores)
            stage_bar.set_postfix_str(f"done ({int(valid.sum()):,} pairs)")
            stage_bar.update(1)

        return {"pairs": pairs[valid], "scores": scores[valid], "source": sources[valid]}


    POOL_CACHE_FILE = TRAINING_DATA_CACHE_DIR / (
        f"teacher_pools_docs{n_docs}_graph{MAX_GRAPH_PAIRS}_sent{MAX_SENT_PAIRS}_seed{SEED}.pkl"
    )

    if POOL_CACHE_FILE.exists():
        with open(POOL_CACHE_FILE, "rb") as file:
            pools = pickle.load(file)
        train_doc_pool = pools["train_doc_pool"]
        valid_doc_pool = pools["valid_doc_pool"]
        train_pair_sent_pool = pools["train_pair_sent_pool"]
        train_nat_sent_pool = pools["train_nat_sent_pool"]
        valid_nat_sent_pool = pools["valid_nat_sent_pool"]
        sent_texts_all = pools["sent_texts_all"]
        del pools
        log_data(f"Loaded cached Pair/Classification teacher pools: {POOL_CACHE_FILE}")
    else:
        teacher_doc_embeddings = encode_with_teacher(
            CORPUS_TEXTS, TRAIN_MAX_LENGTH, batch_size=min(EMBED_BATCH_SIZE, 32), cache_tag="document_teacher"
        )
        train_doc_pool = build_pure_neural_doc_pool(
            train_ids, edge_df, teacher_doc_embeddings, raw_dapt_embeddings,
            MAX_GRAPH_PAIRS, SEED + 1,
        )
        valid_doc_pool = build_pure_neural_doc_pool(
            valid_ids, edge_df, teacher_doc_embeddings, raw_dapt_embeddings,
            max(5_000, MAX_GRAPH_PAIRS // 5), SEED + 2,
        )
        del teacher_doc_embeddings
        free_gpu_pools()

        base_sentence_texts, base_sentence_doc_ids = extract_sentences_from_corpus(
            CORPUS_TEXTS, MAX_SENTS_PER_DOC
        )
        train_doc_mask = np.zeros(n_docs, dtype=bool)
        train_doc_mask[train_ids] = True
        original_train_sentence_ids = np.flatnonzero(train_doc_mask[base_sentence_doc_ids])
        original_valid_sentence_ids = np.flatnonzero(~train_doc_mask[base_sentence_doc_ids])

        rng_synthetic = np.random.default_rng(SEED + 77)
        sent_texts_all = list(base_sentence_texts)
        sentence_doc_ids = list(base_sentence_doc_ids.tolist())
        synthetic_pairs = []
        sampled_for_synthetic = rng_synthetic.choice(
            original_train_sentence_ids,
            size=min(35_000, len(original_train_sentence_ids)),
            replace=False,
        )
        for original_sentence_id in sampled_for_synthetic:
            negative_text = make_financial_hard_negative_sentence(
                sent_texts_all[int(original_sentence_id)], rng_synthetic
            )
            if negative_text is not None:
                new_sentence_id = len(sent_texts_all)
                sent_texts_all.append(negative_text)
                sentence_doc_ids.append(sentence_doc_ids[int(original_sentence_id)])
                synthetic_pairs.append((int(original_sentence_id), new_sentence_id))

        sentence_doc_ids = np.asarray(sentence_doc_ids, dtype=np.int64)
        synthetic_pairs = np.asarray(synthetic_pairs, dtype=np.int64).reshape(-1, 2)
        all_train_sentence_ids = np.flatnonzero(train_doc_mask[sentence_doc_ids])

        sentence_teacher_embeddings = encode_with_teacher(
            sent_texts_all, SENT_MAX_LENGTH, batch_size=EMBED_BATCH_SIZE * 2,
            cache_tag="sentence_teacher",
        )
        train_pair_sent_pool = build_pure_neural_sent_pool(
            all_train_sentence_ids, synthetic_pairs, sentence_teacher_embeddings,
            sentence_doc_ids, MAX_SENT_PAIRS, SEED + 3,
        )
        train_nat_sent_pool = build_pure_neural_sent_pool(
            original_train_sentence_ids, np.empty((0, 2), dtype=np.int64),
            sentence_teacher_embeddings, sentence_doc_ids, MAX_SENT_PAIRS, SEED + 5,
        )
        valid_nat_sent_pool = build_pure_neural_sent_pool(
            original_valid_sentence_ids, np.empty((0, 2), dtype=np.int64),
            sentence_teacher_embeddings, sentence_doc_ids,
            max(4_000, MAX_SENT_PAIRS // 10), SEED + 4,
        )
        del sentence_teacher_embeddings, sentence_doc_ids, base_sentence_texts, base_sentence_doc_ids
        free_gpu_pools()

        pools = {
            "train_doc_pool": train_doc_pool,
            "valid_doc_pool": valid_doc_pool,
            "train_pair_sent_pool": train_pair_sent_pool,
            "train_nat_sent_pool": train_nat_sent_pool,
            "valid_nat_sent_pool": valid_nat_sent_pool,
            "sent_texts_all": sent_texts_all,
        }
        tmp_pool_path = POOL_CACHE_FILE.with_name(POOL_CACHE_FILE.stem + ".tmp.pkl")
        with open(tmp_pool_path, "wb") as file:
            pickle.dump(pools, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_pool_path, POOL_CACHE_FILE)
        log_data(f"Saved Pair/Classification teacher pools: {POOL_CACHE_FILE}")

    log_data(
        f"Pair/Classification pools | doc train={len(train_doc_pool['pairs']):,} "
        f"doc valid={len(valid_doc_pool['pairs']):,} "
        f"sentence train={len(train_pair_sent_pool['pairs']):,} "
        f"natural sentence train={len(train_nat_sent_pool['pairs']):,} "
        f"natural sentence valid={len(valid_nat_sent_pool['pairs']):,}"
    )

_FINTAGCL_DEFINED_NAMES = ['POOL_CACHE_FILE', '_NUM_RE', '_POLARITY_COMPILED', '_POLARITY_SWAPS', '_dot_products_fp32_chunked', '_pick_random_valid_col', '_score_pairs_from_subset', '_search_knn_local', 'all_train_sentence_ids', 'base_sentence_doc_ids', 'base_sentence_texts', 'build_pure_neural_doc_pool', 'build_pure_neural_sent_pool', 'encode_with_teacher', 'extract_sentences_from_corpus', 'file', 'make_financial_hard_negative_sentence', 'negative_text', 'new_sentence_id', 'original_sentence_id', 'original_train_sentence_ids', 'original_valid_sentence_ids', 'pools', 'rng_synthetic', 'sampled_for_synthetic', 'sent_texts_all', 'sentence_doc_ids', 'sentence_teacher_embeddings', 'synthetic_pairs', 'teacher_doc_embeddings', 'tmp_pool_path', 'train_doc_mask', 'train_doc_pool', 'train_nat_sent_pool', 'train_pair_sent_pool', 'valid_doc_pool', 'valid_nat_sent_pool']
