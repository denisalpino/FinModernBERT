"""Create asymmetric Retrieval views, teacher embeddings, and mined hard negatives.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import gc
import os
import pickle
import re
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from ..runtime import free_gpu_pools, log_data

_FINTAGCL_IMPORT_NAMES = ("gc", "os", "pickle", "re", "Path", "np", "torch", "tqdm", "free_gpu_pools", "log_data")


def prepare_stage() -> None:
    global _CAP_TERM_RE, _CONCEPT_DEF_RE, _FIN_METRIC_HINT_RE, _METRIC_RE, _PERIOD_RE, _SENT_SPLIT_RE, _build_canonical_views_for_doc, _compute_mean_fp32_chunked, _extract_window_around, _mine_jasper_hard_negatives, _sanitize_and_center_to_fp16_memmap, prepare_retrieval_distill_data, retrieval_data, retrieval_documents, retrieval_title_dedup_body_views, retrieval_titles
    _SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
    _FIN_METRIC_HINT_RE = re.compile(
        r"(?:\b\d+(?:\.\d+)?\s*(?:%|percent|billion|million|bps|x)\b|\$\s*\d+|\b(?:revenue|ebitda|margin|eps|guidance|operating income|cash flow|debt|yield|rate|valuation|ratio)\b)",
        re.I,
    )
    _CONCEPT_DEF_RE = re.compile(
        r"\b([A-Za-z][A-Za-z\-]{2,}(?:\s+[A-Za-z][A-Za-z\-]{2,}){0,3})\s+(?:is defined as|refers to|measures|represents|denotes|is a type of|is the ratio of)\b",
        re.I,
    )
    _CAP_TERM_RE = re.compile(
        r"\b(?:[A-Z][a-z]{2,}\s+){1,3}(?:Ratio|Margin|Yield|Curve|Spread|Index|Swap|Option|Derivative|Liquidity|Amortization|Capital|Equity|Debt|Return|Rate|Fund|Risk|Valuation|Hedging)\b"
    )
    _PERIOD_RE = re.compile(
        r"\b(?:FY\s*\d{2,4}|Q[1-4]\s*\d{2,4}|20[12]\d|first quarter|second quarter|third quarter|fourth quarter|fiscal year)\b",
        re.I,
    )
    _METRIC_RE = re.compile(
        r"\b(total revenue|net revenue|revenue|operating income|net income|adjusted ebitda|ebitda|gross margin|operating margin|free cash flow|operating cash flow|diluted eps|eps|capital expenditures|capex|total debt|cash and cash equivalents|guidance)\b",
        re.I,
    )


    def _extract_window_around(text: str, center_pos: int, max_chars: int) -> str:
        text = text.strip()
        if len(text) <= max_chars:
            return text
        start = max(0, min(len(text) - max_chars, center_pos - max_chars // 3))
        sp = text.find(" ", start)
        if 0 <= sp - start < 40:
            start = sp + 1
        return text[start : start + max_chars].strip()


    def retrieval_titles(doc_ids, prefix: str = RETRIEVAL_PREFIXES["query"]) -> list[str]:
        return [
            prefix + (CORPUS_TITLES[int(i)].strip() or CORPUS_TEXTS[int(i)].strip()[:120] or "financial document")
            for i in doc_ids
        ]


    def retrieval_documents(doc_ids, prefix: str = RETRIEVAL_PREFIXES["passage"]) -> list[str]:
        return [
            prefix + (CORPUS_TEXTS[int(i)].strip() or CORPUS_TITLES[int(i)].strip() or "financial report")
            for i in doc_ids
        ]


    def retrieval_title_dedup_body_views(doc_ids) -> tuple[list[str], list[str]]:
        queries, passages = [], []
        for doc_id in doc_ids:
            idx = int(doc_id)
            title = CORPUS_TITLES[idx].strip()
            text = CORPUS_TEXTS[idx].strip()
            fb = (text[:200] if text else title) or "financial report"
            safe_t, safe_d = (title or fb[:120]), (text or fb)
            t_clean = safe_t.rstrip(".?!:; ")
            if len(t_clean) >= 12 and safe_d.lower().startswith(t_clean.lower()):
                stripped = safe_d[len(t_clean) :].lstrip(" .:-—–\n\t")
                if len(stripped) >= 60:
                    safe_d = stripped
            queries.append(RETRIEVAL_PREFIXES["query"] + safe_t)
            passages.append(RETRIEVAL_PREFIXES["passage"] + safe_d)
        return queries, passages


    def _build_canonical_views_for_doc(doc_id: int) -> tuple[str, str, str, bool]:
        idx = int(doc_id)
        title = CORPUS_TITLES[idx].strip().rstrip(".?!:; ")
        raw_text = CORPUS_TEXTS[idx].strip()
        max_chars = max(1200, int(TRAIN_MAX_LENGTH) * 4)
        # Limit the regex parsing prefix so very long reports do not slow sentence splitting and joining.
        text = raw_text[: max_chars * 2]
        fb = (text[:200] if text else title) or "financial report"
        safe_t = title if len(title) >= 3 else fb[:80]
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if len(s.strip()) >= 25]

        # 1) ICT sentence query & complementary passage
        if len(sents) >= 3:
            best_i = max(
                range(1, len(sents)),
                key=lambda i: (3.0 if _FIN_METRIC_HINT_RE.search(sents[i]) else 1.0) + min(len(sents[i]), 180) / 180.0,
            )
            ict_q = sents[best_i]
            rem = " ".join(sents[:best_i] + sents[best_i + 1 :]).strip() or text or fb
        elif len(sents) == 2 and len(sents[1]) >= 25 and len(sents[0]) >= 35:
            ict_q, rem = sents[1], sents[0]
        elif len(text) >= 80:
            qs, qe = len(text) // 4, min(len(text), max(len(text) // 4 + 40, (3 * len(text)) // 4))
            ict_q, rem = text[qs:qe].strip(), (text[:qs].strip() + " " + text[qe:].strip()).strip() or text
        else:
            ict_q, rem = safe_t, fb

        # 2) Live extracted financial concept or metric+period phrase (priority order + metric focus anchor)
        spec_q, focus_pos = "", max(int(len(text) * 0.35), max_chars // 2)
        head_text = text[:1500]
        m_def = _CONCEPT_DEF_RE.search(head_text)
        if m_def and 2 <= len(m_def.group(1).split()) <= 5 and len(m_def.group(1).strip()) >= 6:
            spec_q = m_def.group(1).strip()
        if not spec_q:
            m_cap = _CAP_TERM_RE.search(head_text)
            if m_cap:
                spec_q = m_cap.group(0).strip()
        for s in sents:
            m_met, m_per = _METRIC_RE.search(s), _PERIOD_RE.search(s)
            if m_met and m_per:
                if not spec_q:
                    spec_q = f"{safe_t} {m_met.group(1).lower()} {m_per.group(0)}"
                pos = rem.find(s[:50])
                if pos >= 0:
                    focus_pos = pos
                break

        window = _extract_window_around(rem, focus_pos, max_chars) or fb
        if safe_t and safe_t.lower() not in window[:160].lower():
            window = f"{safe_t}. {window}"

        has_spec = bool(spec_q)
        return (
            RETRIEVAL_PREFIXES["query"] + (ict_q or safe_t),
            RETRIEVAL_PREFIXES["passage"] + window,
            RETRIEVAL_PREFIXES["query"] + (spec_q if has_spec else (ict_q or safe_t)),
            has_spec,
        )


    # ------------------------------------------------------------------
    # 2. Sanitized & Centered FP16 Memmap Cache + Two-Level Chunked Mining
    # ------------------------------------------------------------------
    def _compute_mean_fp32_chunked(
        embs: np.ndarray,
        row_ids: np.ndarray,
        chunk_size: int = 32_768,
        show_progress: bool = True,
        desc: str = "[DATA] Computing FP32 mean",
    ) -> np.ndarray:
        """Compute exact FP32 mean over selected rows of an FP16 memmap without copying all rows to RAM."""
        dim = int(embs.shape[1])
        total = np.zeros((1, dim), dtype=np.float64)
        count = 0
        with tqdm(
            total=len(row_ids),
            desc=desc,
            unit="doc",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, len(row_ids), chunk_size):
                end = min(start + chunk_size, len(row_ids))
                chunk = np.asarray(embs[row_ids[start:end]], dtype=np.float32)
                chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
                total += chunk.sum(axis=0, keepdims=True, dtype=np.float64)
                count += end - start
                pbar.update(end - start)
        return (total / max(1, count)).astype(np.float32)


    def _sanitize_and_center_to_fp16_memmap(
        embs: np.ndarray,
        mean_vec: np.ndarray,
        output_path: Path,
        fallback: np.ndarray | None = None,
        chunk_size: int = 32_768,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Center and L2-normalize embeddings in FP32 chunks and save as an FP16 .npy memmap."""
        shape = (int(embs.shape[0]), int(embs.shape[1]))
        if _valid_npy(output_path, shape):
            cached = np.load(output_path, mmap_mode="r")
            if cached.dtype == np.float16:
                log_data(f"Loaded centered FP16 memmap: {output_path.name} {cached.shape}")
                return cached

        tmp_path = output_path.with_name(output_path.stem + ".tmp.npy")
        if tmp_path.exists():
            tmp_path.unlink()

        store = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=shape)
        mean_f32 = np.asarray(mean_vec, dtype=np.float32)

        with tqdm(
            total=shape[0],
            desc=f"[DATA] Centering {output_path.name}",
            unit="vec",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, shape[0], chunk_size):
                end = min(start + chunk_size, shape[0])
                arr = np.asarray(embs[start:end], dtype=np.float32)
                bad = ~np.isfinite(arr).all(axis=1)
                if np.any(bad):
                    if fallback is not None:
                        fb_chunk = np.asarray(fallback[start:end][bad], dtype=np.float32)
                        arr[bad] = np.nan_to_num(fb_chunk, nan=0.0, posinf=0.0, neginf=0.0)
                    else:
                        arr[bad] = 0.0
                centered = arr - mean_f32
                norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
                normed = np.nan_to_num(centered / norms, nan=0.0, posinf=0.0, neginf=0.0)
                store[start:end] = normed.astype(np.float16)
                pbar.update(end - start)

        store.flush()
        del store
        os.replace(tmp_path, output_path)
        log_data(f"Saved centered FP16 memmap: {output_path.name} {shape}")
        return np.load(output_path, mmap_mode="r")


    @torch.inference_mode()
    def _mine_jasper_hard_negatives(
        train_doc_ids: np.ndarray,
        doc_teacher_embs: np.ndarray,
        top_k_per_doc: int = 32,
        show_progress: bool = True,
    ) -> dict[int, np.ndarray]:
        """Two-level chunked top-k mining (512 x 32768) in FP16 Tensor Cores directly from FP16 memmap."""
        train_doc_ids = np.asarray(train_doc_ids, dtype=np.int64)
        n_tr, dim = len(train_doc_ids), int(doc_teacher_embs.shape[1])
        if n_tr == 0:
            return {}

        # Load in FP16 to reduce VRAM use and benefit from Tensor Core throughput.
        t_tr = torch.empty((n_tr, dim), dtype=torch.float16, device=DEVICE)
        for start in range(0, n_tr, 65_536):
            end = min(start + 65_536, n_tr)
            t_tr[start:end] = torch.from_numpy(
                np.asarray(doc_teacher_embs[train_doc_ids[start:end]], dtype=np.float16)
            ).to(device=DEVICE, non_blocking=True)

        same_event_sec = SAME_EVENT_HOURS * 3600
        hard_map: dict[int, np.ndarray] = {}
        row_chunk, col_chunk = 512, 32_768
        k_cand = min(80, n_tr)

        train_ts = np.asarray(doc_ts[train_doc_ids], dtype=np.int64)
        knn_top3 = np.asarray(knn_ids[train_doc_ids, :3], dtype=np.int64)

        with tqdm(
            total=n_tr,
            desc="[DATA] Mining Jasper hard negatives (FP16)",
            unit="doc",
            unit_scale=True,
            leave=True,
            disable=not show_progress,
        ) as pbar:
            for r_start in range(0, n_tr, row_chunk):
                r_end = min(n_tr, r_start + row_chunk)
                q_blk = t_tr[r_start:r_end]
                cur_rows = r_end - r_start

                best_sc = torch.full((cur_rows, k_cand), -float("inf"), dtype=torch.float16, device=DEVICE)
                best_cols = torch.full((cur_rows, k_cand), -1, dtype=torch.int64, device=DEVICE)

                for c_start in range(0, n_tr, col_chunk):
                    c_end = min(n_tr, c_start + col_chunk)
                    cur_k = min(k_cand, c_end - c_start)
                    sc, idx = torch.topk(q_blk @ t_tr[c_start:c_end].T, k=cur_k, dim=1)
                    idx = idx + c_start

                    merged_sc = torch.cat([best_sc, sc], dim=1)
                    merged_cols = torch.cat([best_cols, idx], dim=1)
                    best_sc, meta = torch.topk(merged_sc, k=k_cand, dim=1)
                    best_cols = torch.gather(merged_cols, 1, meta)

                top_cols_np = best_cols[:, 3:].cpu().numpy()  # (cur_rows, <= 77)
                if top_cols_np.shape[1] == 0:
                    for local_row in range(r_start, r_end):
                        hard_map[int(train_doc_ids[local_row])] = np.empty(0, dtype=np.int64)
                    pbar.update(cur_rows)
                    continue

                # Vectorized filtering of self-matches, top-3 kNN neighbors, and the SAME_EVENT_HOURS window.
                anc_ids_blk = train_doc_ids[r_start:r_end]            # (cur_rows,)
                anc_ts_blk = train_ts[r_start:r_end]                  # (cur_rows,)
                knn_excl_blk = knn_top3[r_start:r_end]                # (cur_rows, 3)

                cand_ids_blk = train_doc_ids[top_cols_np]             # (cur_rows, M)
                cand_ts_blk = train_ts[top_cols_np]                   # (cur_rows, M)

                valid_mask = cand_ids_blk != anc_ids_blk[:, None]
                for j in range(knn_excl_blk.shape[1]):
                    excl_col = knn_excl_blk[:, j : j + 1]
                    valid_mask &= (excl_col < 0) | (cand_ids_blk != excl_col)

                both_known_ts = (anc_ts_blk[:, None] >= 0) & (cand_ts_blk >= 0)
                valid_mask &= (~both_known_ts) | (np.abs(cand_ts_blk - anc_ts_blk[:, None]) > same_event_sec)

                for offset in range(cur_rows):
                    anc_id = int(anc_ids_blk[offset])
                    chosen = cand_ids_blk[offset, valid_mask[offset]][:top_k_per_doc]
                    hard_map[anc_id] = np.asarray(chosen, dtype=np.int64)

                pbar.update(cur_rows)

        del t_tr
        free_gpu_pools()
        return hard_map


    def prepare_retrieval_distill_data(show_progress: bool = True) -> dict:
        views_cache_file = TRAINING_DATA_CACHE_DIR / f"retrieval_views_docs{n_docs}_len{TRAIN_MAX_LENGTH}.pkl"
        cache_file = TRAINING_DATA_CACHE_DIR / f"retrieval_distill_docs{n_docs}_len{TRAIN_MAX_LENGTH}_seed{SEED}.pkl"
        all_doc_ids = np.arange(n_docs, dtype=np.int64)

        if views_cache_file.exists():
            with open(views_cache_file, "rb") as f:
                views_payload = pickle.load(f)
            ict_queries = views_payload["ict_queries"]
            mid_passages = views_payload["mid_passages"]
            specific_queries = views_payload["specific_queries"]
            has_specific = views_payload["has_specific"]
            del views_payload
            log_data(f"Loaded cached canonical retrieval views: {len(ict_queries):,} docs")
        else:
            ict_queries = [None] * n_docs
            mid_passages = [None] * n_docs
            specific_queries = [None] * n_docs
            has_specific = np.zeros(n_docs, dtype=bool)

            for i in tqdm(
                range(n_docs),
                desc="[DATA] Building retrieval canonical views",
                unit="doc",
                unit_scale=True,
                disable=not show_progress,
            ):
                iq, mp, sq, hs = _build_canonical_views_for_doc(i)
                ict_queries[i] = iq
                mid_passages[i] = mp
                specific_queries[i] = sq
                has_specific[i] = hs

            tmp_views = views_cache_file.with_name(views_cache_file.stem + ".tmp.pkl")
            with open(tmp_views, "wb") as f:
                pickle.dump(
                    {
                        "ict_queries": ict_queries,
                        "mid_passages": mid_passages,
                        "specific_queries": specific_queries,
                        "has_specific": has_specific,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp_views, views_cache_file)
            log_data(f"Saved canonical retrieval views: {views_cache_file.name}")

        doc_batch_size = min(EMBED_BATCH_SIZE, 16)
        sent_batch_size = EMBED_BATCH_SIZE * 2

        raw_doc = encode_with_teacher(
            retrieval_documents(all_doc_ids), TRAIN_MAX_LENGTH, batch_size=doc_batch_size, cache_tag="retrieval_doc_teacher"
        )
        raw_title = encode_with_teacher(
            retrieval_titles(all_doc_ids), RETRIEVAL_TITLE_MAX_LENGTH, batch_size=sent_batch_size, cache_tag="retrieval_title_teacher"
        )
        raw_mid = encode_with_teacher(
            mid_passages, TRAIN_MAX_LENGTH, batch_size=doc_batch_size, cache_tag="retrieval_middoc_teacher"
        )
        raw_ict_q = encode_with_teacher(
            ict_queries, SENT_MAX_LENGTH, batch_size=sent_batch_size, cache_tag="retrieval_ictq_teacher"
        )
        raw_spec_q = encode_with_teacher(
            specific_queries, RETRIEVAL_TITLE_MAX_LENGTH, batch_size=sent_batch_size, cache_tag="retrieval_specq_teacher"
        )

        doc_mean = _compute_mean_fp32_chunked(raw_doc, train_ids, show_progress=show_progress, desc="[DATA] Doc mean")
        q_mean = _compute_mean_fp32_chunked(raw_title, train_ids, show_progress=show_progress, desc="[DATA] Query mean")

        doc_teacher_embs = _sanitize_and_center_to_fp16_memmap(
            raw_doc, doc_mean,
            TEACHER_CACHE_DIR / f"retrieval_doc_centered_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
            show_progress=show_progress,
        )
        mid_doc_teacher_embs = _sanitize_and_center_to_fp16_memmap(
            raw_mid, doc_mean,
            TEACHER_CACHE_DIR / f"retrieval_middoc_centered_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
            fallback=raw_doc,
            show_progress=show_progress,
        )
        title_teacher_embs = _sanitize_and_center_to_fp16_memmap(
            raw_title, q_mean,
            TEACHER_CACHE_DIR / f"retrieval_title_centered_n{n_docs}_len{RETRIEVAL_TITLE_MAX_LENGTH}_fp16.npy",
            fallback=raw_doc,
            show_progress=show_progress,
        )
        ict_q_teacher_embs = _sanitize_and_center_to_fp16_memmap(
            raw_ict_q, q_mean,
            TEACHER_CACHE_DIR / f"retrieval_ictq_centered_n{n_docs}_len{SENT_MAX_LENGTH}_fp16.npy",
            fallback=raw_title,
            show_progress=show_progress,
        )
        spec_q_teacher_embs = _sanitize_and_center_to_fp16_memmap(
            raw_spec_q, q_mean,
            TEACHER_CACHE_DIR / f"retrieval_specq_centered_n{n_docs}_len{RETRIEVAL_TITLE_MAX_LENGTH}_fp16.npy",
            fallback=raw_ict_q,
            show_progress=show_progress,
        )
        del raw_doc, raw_title, raw_mid, raw_ict_q, raw_spec_q
        gc.collect()

        if cache_file.exists():
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
        else:
            log_data("Mining semantic hard negatives in centered Jasper FP16 memmap space.")
            cached = {
                "jasper_hard_negs": _mine_jasper_hard_negatives(
                    train_ids, doc_teacher_embs, top_k_per_doc=32, show_progress=show_progress
                )
            }
            tmp_path = cache_file.with_name(cache_file.stem + ".tmp.pkl")
            with open(tmp_path, "wb") as f:
                pickle.dump(cached, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_file)

        cached.update({
            "ict_queries": ict_queries, "mid_passages": mid_passages,
            "specific_queries": specific_queries, "has_specific": has_specific,
            "doc_teacher_embs": doc_teacher_embs, "mid_doc_teacher_embs": mid_doc_teacher_embs,
            "title_teacher_embs": title_teacher_embs, "ict_q_teacher_embs": ict_q_teacher_embs,
            "spec_q_teacher_embs": spec_q_teacher_embs,
        })
        return cached


    retrieval_data = prepare_retrieval_distill_data()

_FINTAGCL_DEFINED_NAMES = ['_CAP_TERM_RE', '_CONCEPT_DEF_RE', '_FIN_METRIC_HINT_RE', '_METRIC_RE', '_PERIOD_RE', '_SENT_SPLIT_RE', '_build_canonical_views_for_doc', '_compute_mean_fp32_chunked', '_extract_window_around', '_mine_jasper_hard_negatives', '_sanitize_and_center_to_fp16_memmap', 'prepare_retrieval_distill_data', 'retrieval_data', 'retrieval_documents', 'retrieval_title_dedup_body_views', 'retrieval_titles']
