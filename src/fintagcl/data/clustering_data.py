"""Build hierarchical spherical pseudo-clusters and graph-safe negative pools for Clustering.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import gc
import os
import pickle
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from cuml.cluster import KMeans as CumlKMeans
from tqdm.auto import tqdm

from ..runtime import free_gpu_pools, log_data

_FINTAGCL_IMPORT_NAMES = ("gc", "os", "pickle", "Path", "cp", "np", "pd", "sp", "torch", "CumlKMeans", "tqdm", "free_gpu_pools", "log_data")


def prepare_stage() -> None:
    global _assign_spherical_labels_chunked, _build_neighbor_map_from_pairs, _build_spherical_pseudo_clusters, _compute_student_centroids_chunked, _derive_mutual_pairs_from_knn, _fit_spherical_kmeans, _fit_spherical_kmeans_from_memmap, _load_clustering_teacher_embs, _load_mutual_knn_neighbor_map, avg_hard_pool, eval_ids, graph_neighbor_map, graph_source, k_coarse, k_fine, n_graph_edges, n_graph_nodes, n_train, teacher_embs, train_cluster_data, val_k_coarse, val_k_fine, valid_cluster_data
    def _load_clustering_teacher_embs(show_progress: bool = True) -> np.ndarray:
        """Return centered & normalized doc teacher embeddings as an FP16 memmap (0 RAM overhead)."""
        for global_name in ("M3_DOC_TEACHER_EMBS", "M3_TEACHER_EMBS", "STS_TEACHER_EMBS"):
            if global_name in globals() and isinstance(globals()[global_name], np.ndarray):
                arr = globals()[global_name]
                if arr.shape[0] == len(CORPUS_FULL_DOCS):
                    return arr

        if "retrieval_data" in globals() and isinstance(retrieval_data, dict):
            for key in ("m3_doc_teacher_embs", "doc_teacher_embs"):
                if key in retrieval_data:
                    return retrieval_data[key]  # Already a centered, L2-normalized FP16 memmap

        centered_cache = TEACHER_CACHE_DIR / f"clustering_centered_teacher_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy"
        if _valid_npy(centered_cache, (n_docs, 1024)) or _valid_npy(centered_cache, (n_docs, 768)):
            cached = np.load(centered_cache, mmap_mode="r")
            if cached.dtype == np.float16:
                return cached

        candidate_paths = [
            TEACHER_CACHE_DIR / f"m3_doc_teacher_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
            TEACHER_CACHE_DIR / f"bge_m3_doc_teacher_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
            TEACHER_CACHE_DIR / f"retrieval_doc_teacher_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
            TEACHER_CACHE_DIR / f"document_teacher_n{n_docs}_len{TRAIN_MAX_LENGTH}_fp16.npy",
        ]
        raw = None
        for path in candidate_paths:
            if _valid_npy(path):
                raw = np.load(path, mmap_mode="r")
                break
        if raw is None:
            raw = raw_dapt_embeddings

        mean_vec = _compute_mean_fp32_chunked(
            raw, train_ids, show_progress=show_progress, desc="[DATA] Clustering teacher mean"
        )
        return _sanitize_and_center_to_fp16_memmap(raw, mean_vec, centered_cache, show_progress=show_progress)


    def _derive_mutual_pairs_from_knn(
        knn_arr: np.ndarray,
        show_progress: bool = True,
        chunk_size: int = 100_000,
    ) -> np.ndarray:
        """Vectorized mutual-edge extraction from directed kNN matrix (avoids 100M+ Python iterations)."""
        n_rows, k_top = knn_arr.shape
        if n_rows == 0 or k_top == 0:
            return np.empty((0, 2), dtype=np.int64)

        u_parts, v_parts = [], []
        with tqdm(
            total=n_rows,
            desc="[DATA] Deriving mutual edges from kNN",
            unit="node",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                block = np.asarray(knn_arr[start:end], dtype=np.int64)
                src_grid = np.arange(start, end, dtype=np.int64)[:, None]
                valid = (block > src_grid) & (block < n_rows)
                rows, cols = np.nonzero(valid)
                if len(rows):
                    u_cand = rows + start
                    v_cand = block[rows, cols]
                    # Check for reverse edges in chunks.
                    for sub_s in range(0, len(u_cand), 500_000):
                        sub_e = min(sub_s + 500_000, len(u_cand))
                        uc = u_cand[sub_s:sub_e]
                        vc = v_cand[sub_s:sub_e]
                        rev_hit = (knn_arr[vc] == uc[:, None]).any(axis=1)
                        if np.any(rev_hit):
                            u_parts.append(uc[rev_hit])
                            v_parts.append(vc[rev_hit])
                pbar.update(end - start)

        if not u_parts:
            return np.empty((0, 2), dtype=np.int64)
        return np.column_stack([np.concatenate(u_parts), np.concatenate(v_parts)]).astype(np.int64)


    def _build_neighbor_map_from_pairs(
        u_arr: np.ndarray,
        v_arr: np.ndarray,
        show_progress: bool = True,
        source_name: str = "graph",
    ) -> dict[int, set[int]]:
        """Fast O(E log E) construction of {doc_id: set(neighbor_ids)} via sorting instead of Python set.add loops."""
        u_arr = np.asarray(u_arr, dtype=np.int64).reshape(-1)
        v_arr = np.asarray(v_arr, dtype=np.int64).reshape(-1)
        keep = (u_arr >= 0) & (v_arr >= 0) & (u_arr != v_arr)
        u_arr = u_arr[keep]
        v_arr = v_arr[keep]
        if len(u_arr) == 0:
            return {}

        all_u = np.concatenate([u_arr, v_arr])
        all_v = np.concatenate([v_arr, u_arr])
        del u_arr, v_arr

        order = np.argsort(all_u, kind="mergesort")
        all_u = all_u[order]
        all_v = all_v[order]
        del order

        unique_u, starts = np.unique(all_u, return_index=True)
        ends = np.append(starts[1:], len(all_u))

        neighbor_map: dict[int, set[int]] = {}
        for uid, s, e in tqdm(
            zip(unique_u.tolist(), starts.tolist(), ends.tolist()),
            total=len(unique_u),
            desc=f"[DATA] Indexing graph ({source_name})",
            unit="node",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ):
            neighbor_map[uid] = set(all_v[s:e].tolist())

        del all_u, all_v, unique_u, starts, ends
        return neighbor_map


    def _load_mutual_knn_neighbor_map(show_progress: bool = True) -> tuple[dict[int, set[int]], str]:
        """Automatically resolve the shared mutual kNN graph into {doc_id: set(neighbor_ids)}."""
        g = globals()
        raw_graph = None
        source_name = ""

        # 1. Explicit override if provided
        if CLUST_GRAPH_VAR_NAME is not None:
            if CLUST_GRAPH_VAR_NAME not in g:
                raise RuntimeError(f"CLUST_GRAPH_VAR_NAME='{CLUST_GRAPH_VAR_NAME}' not found in globals().")
            raw_graph = g[CLUST_GRAPH_VAR_NAME]
            source_name = CLUST_GRAPH_VAR_NAME

        # 2. Direct lookup in globals() (including Section 2's `edge_df`)
        if raw_graph is None:
            direct_candidates = (
                "edge_df",
                "train_doc_graph",
                "doc_graph",
                "mutual_knn_graph",
                "fintagcl_graph",
                "train_graph",
                "knn_graph",
                "mutual_knn_neighbors",
                "knn_neighbors",
                "mutual_knn_indices",
            )
            for name in direct_candidates:
                if name in g and g[name] is not None:
                    raw_graph = g[name]
                    source_name = name
                    break

        # 3. Container dicts in globals()
        if raw_graph is None:
            container_candidates = ("sts_data", "fintagcl_data", "graph_data", "retrieval_data")
            graph_keys = ("edge_df", "mutual_knn_graph", "doc_graph", "train_graph", "graph", "neighbors", "knn_neighbors", "adj")
            for cname in container_candidates:
                obj = g.get(cname)
                if isinstance(obj, dict):
                    for key in graph_keys:
                        if key in obj and obj[key] is not None:
                            raw_graph = obj[key]
                            source_name = f"{cname}['{key}']"
                            break
                if raw_graph is not None:
                    break

        # 4. Cached mutual edge parquet from Section 2 on disk
        if raw_graph is None:
            edge_parquet = g.get("EDGE_CACHE_PATH")
            if edge_parquet is None and "GRAPH_CACHE_DIR" in g and "KNN_TOP_K" in g:
                edge_parquet = Path(g["GRAPH_CACHE_DIR"]) / f"common_mutual_edges_k{g['KNN_TOP_K']}.parquet"
            if edge_parquet is not None and Path(edge_parquet).exists():
                raw_graph = pd.read_parquet(edge_parquet)
                source_name = f"parquet:{Path(edge_parquet).name}"

        # 5. Fallback: derive mutual edges from Section 2's directed `knn_ids` (memory or disk)
        if raw_graph is None:
            knn_arr = g.get("knn_ids")
            knn_src = "knn_ids (mutual)"
            if knn_arr is None:
                knn_path = g.get("KNN_IDS_PATH")
                if knn_path is None and "GRAPH_CACHE_DIR" in g and "KNN_TOP_K" in g:
                    knn_path = Path(g["GRAPH_CACHE_DIR"]) / f"common_knn_ids_k{g['KNN_TOP_K']}.npy"
                if knn_path is not None and _valid_npy(Path(knn_path)):
                    knn_arr = np.load(knn_path, mmap_mode="r")
                    knn_src = f"npy:{Path(knn_path).name} (mutual)"
            if knn_arr is not None:
                raw_graph = _derive_mutual_pairs_from_knn(knn_arr, show_progress=show_progress)
                source_name = knn_src

        # 6. Last fallback: STS positive groups from Section 4
        if raw_graph is None and "train_sts_groups" in g and isinstance(g["train_sts_groups"], dict):
            sts_u, sts_v = [], []
            for grp_name in ("train_sts_groups", "valid_sts_groups"):
                grp = g.get(grp_name)
                if isinstance(grp, dict):
                    for anc, info in grp.items():
                        nbrs = info.get("positive_ids", ())
                        if len(nbrs):
                            sts_u.append(np.full(len(nbrs), int(anc), dtype=np.int64))
                            sts_v.append(np.asarray(nbrs, dtype=np.int64))
            if sts_u:
                raw_graph = np.column_stack([np.concatenate(sts_u), np.concatenate(sts_v)])
                source_name = "train_sts_groups"

        if raw_graph is None:
            raise RuntimeError(
                "Mutual kNN graph not found in memory or cache. Run Section 2 first to build `edge_df` / `knn_ids`."
            )

        train_ids_arr = np.asarray(train_ids, dtype=np.int64)

        if isinstance(raw_graph, pd.DataFrame):
            if {"src", "dst"}.issubset(raw_graph.columns):
                u_arr = raw_graph["src"].to_numpy(dtype=np.int64, copy=False)
                v_arr = raw_graph["dst"].to_numpy(dtype=np.int64, copy=False)
            elif raw_graph.shape[1] >= 2:
                u_arr = raw_graph.iloc[:, 0].to_numpy(dtype=np.int64, copy=False)
                v_arr = raw_graph.iloc[:, 1].to_numpy(dtype=np.int64, copy=False)
            else:
                raise RuntimeError(f"Unsupported DataFrame graph columns in '{source_name}': {list(raw_graph.columns)}")
            neighbor_map = _build_neighbor_map_from_pairs(u_arr, v_arr, show_progress=show_progress, source_name=source_name)
        elif isinstance(raw_graph, dict):
            if "neighbors" in raw_graph or "indices" in raw_graph:
                nbr_arr = np.asarray(raw_graph.get("neighbors", raw_graph.get("indices")), dtype=np.int64)
                node_ids = np.asarray(
                    raw_graph.get("doc_ids", train_ids_arr if len(nbr_arr) == len(train_ids_arr) else np.arange(len(nbr_arr))),
                    dtype=np.int64,
                )
                u_arr = np.repeat(node_ids, nbr_arr.shape[1])
                v_arr = nbr_arr.reshape(-1)
                neighbor_map = _build_neighbor_map_from_pairs(u_arr, v_arr, show_progress=show_progress, source_name=source_name)
            else:
                u_parts, v_parts = [], []
                for k, val in raw_graph.items():
                    u = int(k)
                    if isinstance(val, dict) and "positive_ids" in val:
                        nbrs = val["positive_ids"]
                    else:
                        nbrs = val[0] if isinstance(val, tuple) else val
                    if sp.issparse(nbrs):
                        nbrs = nbrs.indices
                    nbr_vec = np.asarray(nbrs, dtype=np.int64).reshape(-1)
                    if len(nbr_vec):
                        u_parts.append(np.full(len(nbr_vec), u, dtype=np.int64))
                        v_parts.append(nbr_vec)
                if u_parts:
                    neighbor_map = _build_neighbor_map_from_pairs(
                        np.concatenate(u_parts), np.concatenate(v_parts), show_progress=show_progress, source_name=source_name
                    )
                else:
                    neighbor_map = {}
        elif sp.issparse(raw_graph):
            coo = raw_graph.tocoo()
            local_to_global = train_ids_arr if (coo.shape[0] == len(train_ids_arr) and coo.shape[0] != n_docs) else None
            u_arr = local_to_global[coo.row] if local_to_global is not None else coo.row.astype(np.int64)
            v_arr = local_to_global[coo.col] if local_to_global is not None else coo.col.astype(np.int64)
            neighbor_map = _build_neighbor_map_from_pairs(u_arr, v_arr, show_progress=show_progress, source_name=source_name)
        else:
            arr = raw_graph.detach().cpu().numpy() if torch.is_tensor(raw_graph) else np.asarray(raw_graph)
            if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] != arr.shape[1]:
                neighbor_map = _build_neighbor_map_from_pairs(
                    arr[:, 0], arr[:, 1], show_progress=show_progress, source_name=source_name
                )
            elif arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] in (n_docs, len(train_ids_arr)):
                local_to_global = train_ids_arr if (arr.shape[0] == len(train_ids_arr) and arr.shape[0] != n_docs) else None
                rows, cols = np.nonzero(arr)
                u_arr = local_to_global[rows] if local_to_global is not None else rows.astype(np.int64)
                v_arr = local_to_global[cols] if local_to_global is not None else cols.astype(np.int64)
                neighbor_map = _build_neighbor_map_from_pairs(u_arr, v_arr, show_progress=show_progress, source_name=source_name)
            elif arr.ndim == 2:
                local_to_global = train_ids_arr if (arr.shape[0] == len(train_ids_arr) and arr.shape[0] != n_docs) else None
                row_ids = local_to_global if local_to_global is not None else np.arange(arr.shape[0], dtype=np.int64)
                u_arr = np.repeat(row_ids, arr.shape[1])
                v_flat = arr.reshape(-1).astype(np.int64)
                valid_v = v_flat >= 0
                u_arr = u_arr[valid_v]
                v_arr = local_to_global[v_flat[valid_v]] if local_to_global is not None else v_flat[valid_v]
                neighbor_map = _build_neighbor_map_from_pairs(u_arr, v_arr, show_progress=show_progress, source_name=source_name)
            else:
                raise RuntimeError(f"Unsupported graph format in '{source_name}': shape={getattr(arr, 'shape', None)}")

        if not neighbor_map:
            raise RuntimeError(f"Resolved graph '{source_name}' contains 0 edges.")
        return neighbor_map, source_name


    @torch.inference_mode()
    def _assign_spherical_labels_chunked(
        embs_memmap: np.ndarray,
        doc_ids: np.ndarray,
        centers: np.ndarray,
        chunk_size: int = 32_768,
        show_progress: bool = True,
        desc: str = "[DATA] Assigning spherical cluster labels",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assigns L2-normalized cluster labels and accumulates mean intra-cluster [0, 1] similarity in 1 GPU pass."""
        n = len(doc_ids)
        n_clusters = len(centers)
        labels = np.empty(n, dtype=np.int64)
        if n == 0:
            return labels, np.zeros(n_clusters, dtype=np.float32)

        device = DEVICE if "DEVICE" in globals() else ("cuda" if torch.cuda.is_available() else "cpu")
        centers_t = torch.as_tensor(centers, dtype=torch.float32, device=device)
        sim_sum = torch.zeros(n_clusters, dtype=torch.float64, device=device)
        counts = torch.zeros(n_clusters, dtype=torch.int64, device=device)

        with tqdm(
            total=n,
            desc=desc,
            unit="doc",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                xb = torch.as_tensor(embs_memmap[doc_ids[start:end]], dtype=torch.float32, device=device)
                xb = torch.nn.functional.normalize(xb, p=2, dim=-1)
                sims = xb @ centers_t.T
                max_sim, lbl = torch.max(sims, dim=1)
                labels[start:end] = lbl.cpu().numpy()

                sim_01 = (0.5 * (max_sim + 1.0)).double()
                sim_sum.index_add_(0, lbl, sim_01)
                counts.index_add_(0, lbl, torch.ones_like(lbl, dtype=torch.int64))
                del xb, sims, max_sim, lbl, sim_01
                pbar.update(end - start)

        intra_ref_01 = (sim_sum / counts.clamp(min=1).double()).float().cpu().numpy()
        del centers_t, sim_sum, counts
        return labels, intra_ref_01


    def _fit_spherical_kmeans_from_memmap(
        embs_memmap: np.ndarray,
        doc_ids: np.ndarray,
        n_clusters: int,
        seed: int,
        n_init: int = 5,
        max_iter: int = 300,
        max_fit_samples: int = 150_000,
        show_progress: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit Spherical K-Means on up to `max_fit_samples` docs, then assign all docs in FP16->FP32 GPU chunks."""
        n = len(doc_ids)
        rng = np.random.default_rng(seed)
        if n > max_fit_samples:
            fit_ids = np.sort(doc_ids[rng.choice(n, size=max_fit_samples, replace=False)])
            eff_n_init = min(n_init, 3)
            eff_max_iter = min(max_iter, 150)
        else:
            fit_ids = doc_ids
            eff_n_init = n_init
            eff_max_iter = max_iter

        x_fit = np.ascontiguousarray(embs_memmap[fit_ids], dtype=np.float32)
        x_fit /= np.maximum(np.linalg.norm(x_fit, axis=1, keepdims=True), 1e-12)

        km = CumlKMeans(
            n_clusters=int(n_clusters),
            init="scalable-k-means++",
            n_init=int(eff_n_init),
            max_iter=int(eff_max_iter),
            tol=1e-4,
            random_state=int(seed),
            output_type="numpy",
        )
        km.fit(x_fit)
        centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        del km, x_fit
        if "cp" in globals():
            cp.get_default_memory_pool().free_all_blocks()
        gc.collect()

        labels, intra_ref_01 = _assign_spherical_labels_chunked(
            embs_memmap=embs_memmap,
            doc_ids=doc_ids,
            centers=centers,
            show_progress=show_progress,
            desc=f"[DATA] Assigning k={n_clusters} fine clusters",
        )
        return labels, centers, intra_ref_01


    def _fit_spherical_kmeans(
        embs: np.ndarray,
        n_clusters: int,
        seed: int,
        n_init: int = 5,
        max_iter: int = 300,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exact GPU K-Means on small L2-normalized arrays (e.g., fine -> coarse centroids)."""
        x = np.ascontiguousarray(embs, dtype=np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

        km = CumlKMeans(
            n_clusters=int(n_clusters),
            init="scalable-k-means++",
            n_init=int(n_init),
            max_iter=int(max_iter),
            tol=1e-4,
            random_state=int(seed),
            output_type="numpy",
        )
        labels = np.asarray(km.fit_predict(x), dtype=np.int64)
        centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        del km, x
        if "cp" in globals():
            cp.get_default_memory_pool().free_all_blocks()
        return labels, centers


    @torch.inference_mode()
    def _compute_student_centroids_chunked(
        student_embs_memmap: np.ndarray,
        doc_ids: np.ndarray,
        fine_labels: np.ndarray,
        coarse_labels: np.ndarray,
        k_fine: int,
        k_coarse: int,
        chunk_size: int = 32_768,
        show_progress: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute both fine and coarse L2-normalized student centroids in a single chunked GPU pass (0 RAM overhead)."""
        n = len(doc_ids)
        d_student = int(student_embs_memmap.shape[1])
        device = DEVICE if "DEVICE" in globals() else ("cuda" if torch.cuda.is_available() else "cpu")

        fine_acc = torch.zeros((k_fine, d_student), dtype=torch.float64, device=device)
        coarse_acc = torch.zeros((k_coarse, d_student), dtype=torch.float64, device=device)

        with tqdm(
            total=n,
            desc="[DATA] Computing student centroids",
            unit="doc",
            unit_scale=True,
            leave=False,
            disable=not show_progress,
        ) as pbar:
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                sb = torch.as_tensor(student_embs_memmap[doc_ids[start:end]], dtype=torch.float32, device=device)
                sb = torch.nn.functional.normalize(sb, p=2, dim=-1).double()

                fl = torch.as_tensor(fine_labels[start:end], dtype=torch.int64, device=device)
                cl = torch.as_tensor(coarse_labels[start:end], dtype=torch.int64, device=device)

                fine_acc.index_add_(0, fl, sb)
                coarse_acc.index_add_(0, cl, sb)
                del sb, fl, cl
                pbar.update(end - start)

        fine_centers = torch.nn.functional.normalize(fine_acc.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
        coarse_centers = torch.nn.functional.normalize(coarse_acc.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
        del fine_acc, coarse_acc
        return fine_centers, coarse_centers


    def _build_spherical_pseudo_clusters(
        doc_ids: np.ndarray,
        teacher_embs: np.ndarray,
        student_embs_all: np.ndarray,
        k_coarse: int,
        k_fine: int,
        seed: int,
        split_name: str = "split",
        show_progress: bool = True,
    ) -> dict:
        """Build two-granularity spherical pseudo-clusters, student prototypes, and NV-Retriever hard-safe neighbor pools."""
        doc_ids = np.asarray(doc_ids, dtype=np.int64)
        cache_file = TRAINING_DATA_CACHE_DIR / (
            f"clust_pseudo_{split_name}_n{len(doc_ids)}_kc{k_coarse}_kf{k_fine}_seed{seed}.pkl"
        )
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            log_data(f"Loaded cached {split_name} pseudo-clusters: {cache_file.name}")
            return cached

        with tqdm(
            total=4,
            desc=f"[DATA] Clustering ({split_name})",
            unit="stage",
            leave=True,
            disable=not show_progress,
        ) as stage_bar:
            # Stage 1: spherical K-Means on teacher embeddings (fine and coarse) without duplicating matrices in RAM.
            stage_bar.set_postfix_str(f"fine & coarse K-Means (k={k_fine}->{k_coarse})")
            fine_labels, teacher_fine_centers, intra_ref_01 = _fit_spherical_kmeans_from_memmap(
                teacher_embs,
                doc_ids=doc_ids,
                n_clusters=k_fine,
                seed=seed,
                n_init=5,
                max_iter=300,
                show_progress=show_progress,
            )
            fine_to_coarse, _ = _fit_spherical_kmeans(
                teacher_fine_centers, n_clusters=k_coarse, seed=seed + 17, n_init=10, max_iter=300
            )
            coarse_labels = fine_to_coarse[fine_labels]
            stage_bar.update(1)

            # Stage 2: compute student centroids on GPU in a single pass.
            stage_bar.set_postfix_str("student centroids")
            student_fine_centers, student_coarse_centers = _compute_student_centroids_chunked(
                student_embs_memmap=student_embs_all,
                doc_ids=doc_ids,
                fine_labels=fine_labels,
                coarse_labels=coarse_labels,
                k_fine=k_fine,
                k_coarse=k_coarse,
                show_progress=show_progress,
            )
            stage_bar.update(1)

            # Stage 3: group cluster positions in a single O(N log N) pass.
            stage_bar.set_postfix_str("grouping cluster positions")
            order = np.argsort(fine_labels, kind="mergesort")
            sorted_cids = fine_labels[order]
            unique_cids, group_starts = np.unique(sorted_cids, return_index=True)
            group_ends = np.append(group_starts[1:], len(sorted_cids))

            cluster_to_positions = {}
            eligible_list = []
            for cid, s, e in zip(unique_cids.tolist(), group_starts.tolist(), group_ends.tolist()):
                if (e - s) >= CLUST_DOCS_PER_CLUSTER:
                    cid_int = int(cid)
                    cluster_to_positions[cid_int] = np.ascontiguousarray(order[s:e], dtype=np.int64)
                    eligible_list.append(cid_int)
            del order, sorted_cids, unique_cids, group_starts, group_ends

            eligible_clusters = np.asarray(eligible_list, dtype=np.int64)
            if len(eligible_clusters) < CLUST_CLUSTERS_PER_BATCH:
                raise RuntimeError(
                    f"Only {len(eligible_clusters)} fine clusters have >= {CLUST_DOCS_PER_CLUSTER} docs; "
                    "reduce k_fine or CLUST_CLUSTERS_PER_BATCH."
                )
            stage_bar.update(1)

            # Stage 4: select NV-Retriever hard-safe neighboring clusters (TopK-PercPos).
            stage_bar.set_postfix_str("NV-Retriever hard-safe pools")
            centroid_sim_01 = 0.5 * ((teacher_fine_centers @ teacher_fine_centers.T) + 1.0)
            hard_neg_clusters = {}
            for cid in eligible_clusters.tolist():
                c_coarse = int(fine_to_coarse[cid])
                thresh = float(CLUST_POS_AWARE_PERC * intra_ref_01[cid])
                valid_other = eligible_clusters[
                    (fine_to_coarse[eligible_clusters] != c_coarse)
                    & (centroid_sim_01[cid, eligible_clusters] < thresh)
                ]
                if len(valid_other):
                    sim_vals = centroid_sim_01[cid, valid_other]
                    top_order = np.argsort(-sim_vals)[:CLUST_HARD_NEIGHBOR_POOL]
                    hard_neg_clusters[cid] = np.ascontiguousarray(valid_other[top_order], dtype=np.int64)
                else:
                    hard_neg_clusters[cid] = np.empty(0, dtype=np.int64)

            del teacher_fine_centers, centroid_sim_01, intra_ref_01
            if "free_gpu_pools" in globals():
                free_gpu_pools()
            gc.collect()

            payload = {
                "doc_ids": doc_ids,
                "fine_labels": fine_labels,
                "coarse_labels": coarse_labels,
                "fine_centers": student_fine_centers,
                "coarse_centers": student_coarse_centers,
                "cluster_to_positions": cluster_to_positions,
                "eligible_clusters": eligible_clusters,
                "hard_neg_clusters": hard_neg_clusters,
            }
            tmp_path = cache_file.with_name(cache_file.stem + ".tmp.pkl")
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_file)

            stage_bar.set_postfix_str(f"done ({len(eligible_clusters)} eligible clusters)")
            stage_bar.update(1)

        return payload


    # Build train and validation pseudo-clusters once, before adapter training.
    teacher_embs = _load_clustering_teacher_embs()
    graph_neighbor_map, graph_source = _load_mutual_knn_neighbor_map()
    n_graph_nodes = len(graph_neighbor_map)
    n_graph_edges = sum(len(neighbors) for neighbors in graph_neighbor_map.values()) // 2

    n_train = len(train_ids)
    k_coarse = int(np.clip(n_train // 45, 12, 128))
    k_fine = int(np.clip(n_train // 12, max(32, k_coarse * 3), 1024))
    train_cluster_data = _build_spherical_pseudo_clusters(
        train_ids, teacher_embs, raw_dapt_embeddings, k_coarse, k_fine, SEED + 71, split_name="train"
    )

    eval_ids = np.asarray(valid_ids[:CLUST_EVAL_MAX_DOCS], dtype=np.int64)
    val_k_coarse = int(np.clip(len(eval_ids) // 45, 8, 32))
    val_k_fine = int(np.clip(len(eval_ids) // 14, max(20, val_k_coarse * 2), 96))
    valid_cluster_data = _build_spherical_pseudo_clusters(
        eval_ids, teacher_embs, raw_dapt_embeddings, val_k_coarse, val_k_fine, SEED + 89, split_name="valid"
    )

    avg_hard_pool = float(
        np.mean([len(values) for values in train_cluster_data["hard_neg_clusters"].values()])
    )
    log_data(
        f"Clustering data ready | graph={graph_source} "
        f"(nodes={n_graph_nodes:,}, undirected_edges={n_graph_edges:,}) | "
        f"train docs={n_train:,} (k_coarse={k_coarse}, k_fine={k_fine}, "
        f"avg_hard_pool={avg_hard_pool:.1f}) | "
        f"validation docs={len(eval_ids):,} "
        f"(k_coarse={val_k_coarse}, k_fine={val_k_fine})"
    )

_FINTAGCL_DEFINED_NAMES = ['_assign_spherical_labels_chunked', '_build_neighbor_map_from_pairs', '_build_spherical_pseudo_clusters', '_compute_student_centroids_chunked', '_derive_mutual_pairs_from_knn', '_fit_spherical_kmeans', '_fit_spherical_kmeans_from_memmap', '_load_clustering_teacher_embs', '_load_mutual_knn_neighbor_map', 'avg_hard_pool', 'eval_ids', 'graph_neighbor_map', 'graph_source', 'k_coarse', 'k_fine', 'n_graph_edges', 'n_graph_nodes', 'n_train', 'teacher_embs', 'train_cluster_data', 'val_k_coarse', 'val_k_fine', 'valid_cluster_data']
