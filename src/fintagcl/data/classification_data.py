"""Build mid-spectrum PCA features, unsupervised pseudo-clusters, and contrastive sentence pairs.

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
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..runtime import free_gpu_pools, log_data

_FINTAGCL_IMPORT_NAMES = ("gc", "os", "pickle", "re", "faiss", "np", "torch", "F", "tqdm", "free_gpu_pools", "log_data")


def prepare_stage() -> None:
    global _CLS_COMBINED_RE, _CLS_DOMAIN_SWAPS, _CLS_SORTED_SWAPS, _FLS_HINT_RE, _FOMC_HINT_RE, _cls_match_case, _convert_capturing_groups, _extract_mid_pca_features, _fast_faiss_kmeans, _project_mid_pca_chunked, _sample_stratified_sids, cls_data, make_cls_minimal_contrast, prepare_cls_unsupervised_data
    _CLS_DOMAIN_SWAPS = _POLARITY_SWAPS + [
        # FOMC monetary policy stance
        (r"\bhawkish\b", "dovish"), (r"\bdovish\b", "hawkish"),
        (r"\btightening\b", "easing"), (r"\beasing\b", "tightening"),
        (r"\bhike\b", "cut"), (r"\bcut\b", "hike"),
        (r"\bhikes\b", "cuts"), (r"\bcuts\b", "hikes"),
        (r"\bhiking\b", "cutting"), (r"\bcutting\b", "hiking"),
        (r"\brestrictive\b", "accommodative"), (r"\baccommodative\b", "restrictive"),
        (r"\binflationary\b", "disinflationary"), (r"\bdisinflationary\b", "inflationary"),
        (r"\babove target\b", "below target"), (r"\bbelow target\b", "above target"),
        (r"\braise rates\b", "lower rates"), (r"\blower rates\b", "raise rates"),
        (r"\belevated\b", "subdued"), (r"\bsubdued\b", "elevated"),
        (r"\bupward pressure\b", "downward pressure"), (r"\bdownward pressure\b", "upward pressure"),
        (r"\bupside risks\b", "downside risks"), (r"\bdownside risks\b", "upside risks"),
        (r"\boverheating\b", "cooling"), (r"\bcooling\b", "overheating"),
        (r"\brobust\b", "sluggish"), (r"\bsluggish\b", "robust"),
        (r"\baccelerating\b", "moderating"), (r"\bmoderating\b", "accelerating"),
        # Grammar-safe FLS forward-looking vs historical modality (avoids bare 'will <-> did' artifacts)
        (r"\bwill be\b", "was"), (r"\bwill remain\b", "remained"),
        (r"\bwill continue\b", "continued"), (r"\bwill increase\b", "increased"),
        (r"\bwill decrease\b", "decreased"), (r"\bwill grow\b", "grew"),
        (r"\bwill decline\b", "declined"),
        (r"\bexpects\b", "reported"), (r"\bexpected\b", "reported"),
        (r"\bprojected\b", "historical"), (r"\bforecast\b", "actual"),
        (r"\bplans to\b", "completed"), (r"\bguidance\b", "results"),
        (r"\bgoing forward\b", "in the prior quarter"),
        (r"\banticipates\b", "recorded"), (r"\boutlook\b", "performance"),
        # Negation flips
        (r"\bwill not\b", "will"), (r"\bwon't\b", "will"),
        (r"\bis expected to\b", "is not expected to"),
        (r"\bis not expected to\b", "is expected to"),
        (r"\bexpects to\b", "does not expect to"),
        (r"\bdoes not expect to\b", "expects to"),
        (r"\bdid not\b", "did"), (r"\bdoes not\b", "does"),
        (r"\bhas not\b", "has"), (r"\bhave not\b", "have"),
        (r"\bunable to\b", "able to"), (r"\bable to\b", "unable to"),
        # Additional financial sentiment / credit cues
        (r"\bstrong\b", "weak"), (r"\bweak\b", "strong"),
        (r"\boptimistic\b", "pessimistic"), (r"\bpessimistic\b", "optimistic"),
        (r"\binflow\b", "outflow"), (r"\boutflow\b", "inflow"),
        (r"\binflows\b", "outflows"), (r"\boutflows\b", "inflows"),
        (r"\bexpanded\b", "contracted"), (r"\bcontracted\b", "expanded"),
    ]

    def _convert_capturing_groups(pattern: str) -> str:
        """Convert capturing groups to non-capturing, preserving escaped parentheses."""
        return re.sub(r'(?<!\\)\((?!\?)', '(?:', pattern)


    _CLS_SORTED_SWAPS = sorted(
        _CLS_DOMAIN_SWAPS,
        key=lambda x: -len(x[0]),
    )

    _CLS_COMBINED_RE = re.compile(
        "|".join(
            f"({_convert_capturing_groups(pattern)})"
            for pattern, _ in _CLS_SORTED_SWAPS
        )
    )

    _FOMC_HINT_RE = re.compile(
        r"\b(?:fed|federal reserve|fomc|monetary policy|interest rates?|rate hike|rate cut|inflation|treasury yields?|central bank|committee|hawkish|dovish)\b",
        flags=re.IGNORECASE,
    )
    _FLS_HINT_RE = re.compile(
        r"\b(?:will be|will remain|will continue|will increase|will decrease|will grow|will decline|expects?|expected|expecting|guidance|outlook|forecast|projected|plans? to|anticipates?|going forward)\b",
        flags=re.IGNORECASE,
    )


    def _cls_match_case(src: str, replacement: str) -> str:
        if src.isupper():
            return replacement.upper()
        if src[:1].isupper():
            return replacement[:1].upper() + replacement[1:]
        return replacement


    def make_cls_minimal_contrast(sentence: str, rng: np.random.Generator) -> str | None:
        matches = list(_CLS_COMBINED_RE.finditer(sentence))
        if not matches:
            return None
        m = matches[int(rng.integers(len(matches)))]
        if m.lastindex is None:
            return None
        repl_base = _CLS_SORTED_SWAPS[m.lastindex - 1][1]
        repl = _cls_match_case(m.group(0), repl_base)
        modified = sentence[: m.start()] + repl + sentence[m.end() :]
        return modified if modified != sentence else None


    def _sample_stratified_sids(
        pool_sids: np.ndarray,
        texts: list[str],
        rng: np.random.Generator,
        n_fomc: int,
        n_fls: int,
        n_general: int,
        scan_chunk_size: int = 100_000,
        show_progress: bool = True,
        desc: str = "[DATA] Stratified FOMC/FLS scan",
    ) -> np.ndarray:
        pool_sids = np.asarray(pool_sids, dtype=np.int64)
        n_pool = len(pool_sids)
        if n_pool == 0:
            return np.empty(0, dtype=np.int64)

        # Traverse the random permutation; the first K matches provide uniform sampling without replacement.
        perm_sids = rng.permutation(pool_sids)
        fomc_found: list[int] = []
        fls_found: list[int] = []
        fomc_search = _FOMC_HINT_RE.search
        fls_search = _FLS_HINT_RE.search

        with tqdm(
            total=n_pool,
            desc=desc,
            unit="sent",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n_pool, scan_chunk_size):
                if len(fomc_found) >= n_fomc and len(fls_found) >= n_fls:
                    pbar.update(n_pool - start)
                    break
                end = min(start + scan_chunk_size, n_pool)
                for sid_val in perm_sids[start:end].tolist():
                    txt = texts[sid_val]
                    if len(fomc_found) < n_fomc and fomc_search(txt) is not None:
                        fomc_found.append(sid_val)
                    if len(fls_found) < n_fls and fls_search(txt) is not None:
                        fls_found.append(sid_val)
                pbar.update(end - start)

        del perm_sids
        parts = [
            np.asarray(fomc_found[:n_fomc], dtype=np.int64),
            np.asarray(fls_found[:n_fls], dtype=np.int64),
            rng.choice(pool_sids, size=min(n_general, n_pool), replace=False),
        ]
        return np.unique(np.concatenate(parts))


    # ------------------------------------------------------------------
    # 2. Chunked Mid-spectrum PCA over FP16 Memmap + K-Means
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _project_mid_pca_chunked(
        embs_memmap: np.ndarray,
        row_ids: np.ndarray,
        mean_vec: np.ndarray,
        proj_mid: np.ndarray,
        chunk_size: int = 32_768,
        show_progress: bool = True,
        desc: str = "[DATA] Projecting mid-PCs",
    ) -> np.ndarray:
        """Projects FP16 memmap rows onto mid-PCs in GPU chunks without loading full FP32 into RAM."""
        n = len(row_ids)
        out_dim = int(proj_mid.shape[1])
        out_z = np.empty((n, out_dim), dtype=np.float32)
        if n == 0:
            return out_z

        mean_t = torch.as_tensor(mean_vec, dtype=torch.float32, device=DEVICE)
        proj_t = torch.as_tensor(proj_mid, dtype=torch.float32, device=DEVICE)

        with tqdm(
            total=n,
            desc=desc,
            unit="sent",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                xb = torch.as_tensor(embs_memmap[row_ids[start:end]], dtype=torch.float32, device=DEVICE) - mean_t
                zb = F.normalize(xb @ proj_t, p=2, dim=-1)
                out_z[start:end] = zb.cpu().numpy()
                del xb, zb
                pbar.update(end - start)

        del mean_t, proj_t
        return out_z


    @torch.inference_mode()
    def _extract_mid_pca_features(
        embs_memmap: np.ndarray,
        row_ids: np.ndarray,
        remove_top_pcs: int = CLS_REMOVE_TOP_PCS,
        keep_mid_pcs: int = CLS_KEEP_MID_PCS,
        chunk_size: int = 32_768,
        show_progress: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projects FP16 memmap rows onto mid-spectrum PCs in GPU chunks without loading full FP32 into RAM."""
        n, dim = len(row_ids), int(embs_memmap.shape[1])

        with tqdm(
            total=n * 3,
            desc="[DATA] Mid-spectrum PCA (3 passes)",
            unit="sent",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            # Pass 1: exact FP64/FP32 mean
            pbar.set_postfix_str("pass 1/3: mean")
            mean_acc = torch.zeros((1, dim), dtype=torch.float64, device=DEVICE)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                xb = torch.as_tensor(embs_memmap[row_ids[start:end]], dtype=torch.float32, device=DEVICE)
                mean_acc += xb.sum(dim=0, keepdim=True, dtype=torch.float64)
                del xb
                pbar.update(end - start)
            mean = (mean_acc / max(1, n)).float()

            # Pass 2: covariance accumulation
            pbar.set_postfix_str("pass 2/3: covariance & eigh")
            cov_acc = torch.zeros((dim, dim), dtype=torch.float64, device=DEVICE)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                xb = torch.as_tensor(embs_memmap[row_ids[start:end]], dtype=torch.float32, device=DEVICE) - mean
                cov_acc += (xb.T @ xb).to(torch.float64)
                del xb
                pbar.update(end - start)
            cov = (cov_acc / max(1, n - 1)).float()
            _, eigvecs = torch.linalg.eigh(cov)

            end_idx = max(1, dim - remove_top_pcs)
            start_idx = max(0, end_idx - keep_mid_pcs)
            proj_mid = eigvecs[:, start_idx:end_idx]

            # Pass 3: project into compact (N, keep_mid_pcs) output
            pbar.set_postfix_str("pass 3/3: projection")
            out_z = np.empty((n, int(proj_mid.shape[1])), dtype=np.float32)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                xb = torch.as_tensor(embs_memmap[row_ids[start:end]], dtype=torch.float32, device=DEVICE) - mean
                zb = F.normalize(xb @ proj_mid, p=2, dim=-1)
                out_z[start:end] = zb.cpu().numpy()
                del xb, zb
                pbar.update(end - start)

        out_mean = mean.cpu().numpy().astype(np.float32)
        out_proj = proj_mid.cpu().numpy().astype(np.float32)
        del mean_acc, mean, cov_acc, cov, eigvecs, proj_mid
        free_gpu_pools()
        return out_z, out_mean, out_proj


    def _fast_faiss_kmeans(
        vectors: np.ndarray,
        n_clusters: int,
        seed: int,
        max_fit_samples: int = 35_000,
        assign_chunk_size: int = 250_000,
    ) -> np.ndarray:
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        n_vecs = len(vecs)
        if hasattr(faiss, "StandardGpuResources"):
            km = faiss.Kmeans(vecs.shape[1], n_clusters, niter=20, nredo=2, verbose=False, seed=seed, gpu=True)
            km.train(vecs)
        else:
            if n_vecs > max_fit_samples:
                rng_km = np.random.default_rng(seed)
                fit_vecs = np.ascontiguousarray(
                    vecs[rng_km.choice(n_vecs, size=max_fit_samples, replace=False)]
                )
            else:
                fit_vecs = vecs
            km = faiss.Kmeans(vecs.shape[1], n_clusters, niter=15, nredo=1, verbose=False, seed=seed)
            km.train(fit_vecs)

        labels = np.empty(n_vecs, dtype=np.int64)
        for start in range(0, n_vecs, assign_chunk_size):
            end = min(start + assign_chunk_size, n_vecs)
            _, chunk_labels = km.index.search(vecs[start:end], 1)
            labels[start:end] = chunk_labels.ravel()
        return labels


    def prepare_cls_unsupervised_data(show_progress: bool = True) -> dict:
        cls_cache_file = TRAINING_DATA_CACHE_DIR / (
            f"cls_unsupervised_docs{n_docs}_k{CLS_NUM_PSEUDO_CLUSTERS}_"
            f"pc{CLS_REMOVE_TOP_PCS}to{CLS_REMOVE_TOP_PCS + CLS_KEEP_MID_PCS}_seed{SEED}.pkl"
        )
        sent_teacher_mmap = encode_with_teacher(
            sent_texts_all, SENT_MAX_LENGTH, batch_size=EMBED_BATCH_SIZE * 2, cache_tag="sentence_teacher"
        )

        base_sent_texts, base_sent_doc_ids = extract_sentences_from_corpus(CORPUS_TEXTS, MAX_SENTS_PER_DOC)
        n_base = len(base_sent_texts)
        assert sent_texts_all[:n_base] == base_sent_texts, "Sentence cache ordering mismatch."

        train_doc_mask = np.zeros(n_docs, dtype=bool)
        train_doc_mask[train_ids] = True
        train_base_ids = np.flatnonzero(train_doc_mask[base_sent_doc_ids])
        valid_base_ids = np.flatnonzero(~train_doc_mask[base_sent_doc_ids])
        del train_doc_mask

        base_teacher_embs = sent_teacher_mmap[:n_base]  # Zero-RAM FP16 memmap view

        if cls_cache_file.exists():
            with open(cls_cache_file, "rb") as f:
                cached = pickle.load(f)
            cached["base_teacher_embs"] = base_teacher_embs
            log_data(f"Loaded cached Classification data (FP16 memmap): {cls_cache_file}")
            return cached

        with tqdm(
            total=4,
            desc="[DATA] Classification prep",
            unit="stage",
            leave=True,
            disable=not show_progress,
        ) as stage_bar:
            stage_bar.set_postfix_str(f"{n_base:,} sents in FP16 memmap")
            log_data(f"[1/4] Using {n_base:,} teacher sentence embeddings from FP16 memmap...")
            stage_bar.update(1)

            stage_bar.set_postfix_str("mid-spectrum PCA (GPU)")
            log_data(
                f"[2/4] Extracting mid-spectrum PCs ({CLS_REMOVE_TOP_PCS + 1}..{CLS_REMOVE_TOP_PCS + CLS_KEEP_MID_PCS}) on GPU..."
            )
            train_mid, mean_vec, proj_mid = _extract_mid_pca_features(
                base_teacher_embs,
                train_base_ids,
                remove_top_pcs=CLS_REMOVE_TOP_PCS,
                keep_mid_pcs=CLS_KEEP_MID_PCS,
                show_progress=show_progress,
            )
            stage_bar.update(1)

            n_tr_k = min(CLS_NUM_PSEUDO_CLUSTERS, max(32, len(train_base_ids) // 30))
            stage_bar.set_postfix_str(f"clustering into {n_tr_k} clusters")
            log_data(f"[3/4] Clustering into {n_tr_k} pragmatic pseudo-clusters...")
            tr_labels = _fast_faiss_kmeans(train_mid, n_tr_k, seed=SEED)
            del train_mid
            gc.collect()

            # Single-pass O(N log N) grouping instead of n_tr_k full scans over the array.
            order = np.argsort(tr_labels, kind="mergesort")
            sorted_labels = tr_labels[order]
            sorted_members = train_base_ids[order]
            unique_cids, group_starts = np.unique(sorted_labels, return_index=True)
            group_ends = np.append(group_starts[1:], len(sorted_labels))

            cluster_to_sent_ids = {}
            for cid, start, end in zip(unique_cids.tolist(), group_starts.tolist(), group_ends.tolist()):
                if (end - start) >= CLS_SENTS_PER_CLUSTER:
                    cluster_to_sent_ids[int(cid)] = np.ascontiguousarray(sorted_members[start:end])
            del tr_labels, order, sorted_labels, sorted_members, unique_cids, group_starts, group_ends

            # Project validation vectors in GPU chunks without allocating a 10+ GB FP32 RAM buffer.
            valid_mid = _project_mid_pca_chunked(
                base_teacher_embs,
                valid_base_ids,
                mean_vec,
                proj_mid,
                show_progress=show_progress,
                desc="[DATA] Projecting valid mid-PCs",
            )
            n_va_k = min(35, max(8, len(valid_base_ids) // 60))
            va_labels = _fast_faiss_kmeans(valid_mid, n_va_k, seed=SEED + 1)
            del valid_mid
            free_gpu_pools()
            gc.collect()
            stage_bar.update(1)

            stage_bar.set_postfix_str("stratified minimal-pair mining")
            log_data("[4/4] Stratified FOMC/FLS/General minimal-pair mining & teacher filtering...")
            rng_mine = np.random.default_rng(SEED + 313)
            cand_train_sids = _sample_stratified_sids(
                train_base_ids,
                base_sent_texts,
                rng_mine,
                n_fomc=14_000,
                n_fls=14_000,
                n_general=16_000,
                show_progress=show_progress,
                desc="[DATA] Stratified scan (train)",
            )
            raw_train_pairs = []
            for sid in tqdm(
                rng_mine.permutation(cand_train_sids),
                desc="[DATA] Building minimal contrasts (train)",
                unit="sent",
                leave=False,
                disable=not show_progress,
            ):
                orig = base_sent_texts[int(sid)]
                flipped = make_cls_minimal_contrast(orig, rng_mine)
                if flipped is not None:
                    raw_train_pairs.append((orig, flipped))

            pair_texts = [p[0] for p in raw_train_pairs] + [p[1] for p in raw_train_pairs]
            pair_teacher_mmap = encode_with_teacher(
                pair_texts,
                SENT_MAX_LENGTH,
                batch_size=EMBED_BATCH_SIZE * 2,
                cache_tag=f"cls_contrast_teacher_docs{n_docs}_n{len(pair_texts)}_seed{SEED}",
            )
            del pair_texts

            half = len(raw_train_pairs)
            t_anc_all, t_neg_all = pair_teacher_mmap[:half], pair_teacher_mmap[half:]
            pair_cos = _dot_products_fp32_chunked(
                t_anc_all, np.arange(half, dtype=np.int64), t_neg_all, np.arange(half, dtype=np.int64)
            )
            keep_order = np.argsort(pair_cos)
            keep_idx = keep_order[pair_cos[keep_order] < 0.965][:22_000]
            if len(keep_idx) < 2_000:
                keep_idx = keep_order[: min(10_000, len(keep_order))]

            train_contrast_pairs = [raw_train_pairs[int(i)] for i in keep_idx]
            train_contrast_t_anc = np.asarray(t_anc_all[keep_idx], dtype=np.float16)
            train_contrast_t_neg = np.asarray(t_neg_all[keep_idx], dtype=np.float16)
            del pair_teacher_mmap, t_anc_all, t_neg_all, raw_train_pairs
            gc.collect()

            cand_valid_sids = _sample_stratified_sids(
                valid_base_ids,
                base_sent_texts,
                rng_mine,
                n_fomc=1_000,
                n_fls=1_000,
                n_general=1_200,
                show_progress=show_progress,
                desc="[DATA] Stratified scan (valid)",
            )
            valid_contrast_pairs = []
            for sid in rng_mine.permutation(cand_valid_sids):
                orig = base_sent_texts[int(sid)]
                flipped = make_cls_minimal_contrast(orig, rng_mine)
                if flipped is not None:
                    valid_contrast_pairs.append((orig, flipped))
                    if len(valid_contrast_pairs) >= 512:
                        break

            payload = {
                "train_base_ids": train_base_ids,
                "valid_base_ids": valid_base_ids,
                "cluster_to_sent_ids": cluster_to_sent_ids,
                "valid_pseudo_labels": va_labels,
                "train_contrast_pairs": train_contrast_pairs,
                "train_contrast_t_anc": train_contrast_t_anc,
                "train_contrast_t_neg": train_contrast_t_neg,
                "valid_contrast_pairs": valid_contrast_pairs,
            }
            tmp_path = cls_cache_file.with_name(cls_cache_file.stem + ".tmp.pkl")
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cls_cache_file)
            stage_bar.set_postfix_str(f"done ({len(cluster_to_sent_ids)} clusters)")
            stage_bar.update(1)

        payload["base_teacher_embs"] = base_teacher_embs
        log_data(f"Saved Classification data (FP16 memmap): {cls_cache_file}")
        return payload


    cls_data = prepare_cls_unsupervised_data()
    log_data(
        f"Pragmatic pseudo-clusters (train): {len(cls_data['cluster_to_sent_ids'])} | "
        f"Teacher-verified contrast pairs: train={len(cls_data['train_contrast_pairs']):,}, "
        f"valid={len(cls_data['valid_contrast_pairs']):,}"
    )

_FINTAGCL_DEFINED_NAMES = ['_CLS_COMBINED_RE', '_CLS_DOMAIN_SWAPS', '_CLS_SORTED_SWAPS', '_FLS_HINT_RE', '_FOMC_HINT_RE', '_cls_match_case', '_convert_capturing_groups', '_extract_mid_pca_features', '_fast_faiss_kmeans', '_project_mid_pca_chunked', '_sample_stratified_sids', 'cls_data', 'make_cls_minimal_contrast', 'prepare_cls_unsupervised_data']
