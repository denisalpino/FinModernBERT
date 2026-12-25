<a id="top"></a>

<div align="center">

<h1>FinModernBERT</h1>

<p><strong>Compact 149M-Parameter Financial Embedding Framework Trained on a Single 16 GB GPU</strong></p>

<p>
  <em>LoRA-DAPT · FinTAGCL (5 Decoupled Task Adapters) · AdaWhite Post-Hoc Calibration · Native 8,192-Token Context</em>
</p>

<p>
  <a href="paper/preprint/main.pdf"><img src="https://img.shields.io/badge/Paper-Preprint%20PDF-9E1F32?style=for-the-badge" alt="Paper Preprint PDF"></a>
  <a href="https://huggingface.co/denisalpino/FinModernBERT-embed"><img src="https://img.shields.io/badge/Hugging%20Face-FinModernBERT--embed-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face Model"></a>
  <a href="https://github.com/denisalpino/FinModernBERT"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1B4965?style=for-the-badge" alt="Apache 2.0 License"></a>
</p>

<p>
  <img src="https://img.shields.io/badge/FinMTEB%20Macro%20Avg-65.52%25%20(%232%20Overall)-9E1F32?style=flat-square" alt="FinMTEB Macro Avg">
  <img src="https://img.shields.io/badge/Cross--Category%20CV-22.62%25%20(%231%20Balance)-1B4965?style=flat-square" alt="FinMTEB Macro CV">
  <img src="https://img.shields.io/badge/Backbone-149M%20Params-475569?style=flat-square" alt="149M Params">
  <img src="https://img.shields.io/badge/Context-8%2C192%20Tokens-475569?style=flat-square" alt="8192 Context">
  <img src="https://img.shields.io/badge/Budget-1%C3%97%20RTX%205070%20Ti%20(16GB)-B45309?style=flat-square" alt="Single 16GB GPU">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<p>
  <a href="https://github.com/denisalpino/FinModernBERT/stargazers"><img src="https://img.shields.io/github/stars/denisalpino/FinModernBERT?style=flat-square&logo=github&label=Stars&color=1B4965" alt="GitHub Stars"></a>
  <a href="https://github.com/denisalpino/FinModernBERT/network/members"><img src="https://img.shields.io/github/forks/denisalpino/FinModernBERT?style=flat-square&logo=github&label=Forks&color=475569" alt="GitHub Forks"></a>
  <a href="https://github.com/denisalpino/FinModernBERT/commits"><img src="https://img.shields.io/github/last-commit/denisalpino/FinModernBERT?style=flat-square&label=Last%20Commit&color=475569" alt="Last Commit"></a>
  <a href="https://github.com/denisalpino/FinModernBERT"><img src="https://hits.sh/github.com/denisalpino/FinModernBERT.svg?style=flat-square&label=Views&color=3F3789&labelColor=555555" alt="Repository Views"></a>
  <a href="https://huggingface.co/denisalpino/FinModernBERT-embed"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fdenisalpino%2FFinModernBERT-embed&query=%24.downloads&label=HF%20Downloads%20%2830d%29&color=FFD21E&logo=huggingface&logoColor=000&style=flat-square" alt="Hugging Face 30d Downloads"></a>
  <a href="https://huggingface.co/denisalpino/FinModernBERT-embed"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fdenisalpino%2FFinModernBERT-embed&query=%24.likes&label=HF%20Likes&color=9E1F32&logo=huggingface&logoColor=white&style=flat-square" alt="Hugging Face Likes"></a>
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#adapter-geometry">Geometry</a> ·
  <a href="#reproducibility">Reproduce</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#activity">Stats</a> ·
  <a href="#citation">Citation</a>
</p>

<br/>

<img src="paper/preprint/figures/pareto_bubble.png" width="100%" alt="Efficiency-Quality-Balance Pareto Frontier on FinMTEB (35 Datasets)">
<sub><em><strong>Figure 1.</strong> FinMTEB efficiency–quality–balance frontier (35 datasets; excludes lexical BOW). Bubble diameter scales as <code>params<sup>1/3</sup></code> so volume is proportional to parameter count. <strong>149M FinModernBERT-embed + AdaWhite</strong> ranks #2 overall (65.52% Avg), #1 in balance (22.62% CV), and strictly dominates every open-weight 7B general-purpose embedder.</em></sub>

</div>

<br/>

> [!NOTE]
> **Project Disambiguation.** This repository releases the **149M-parameter** `FinModernBERT-base` / `FinModernBERT-embed` framework (`LoRA-DAPT` + `FinTAGCL` + `AdaWhite`) built on [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base). It is independent of the 395M full-DAPT `FinModernBERT-embed-large-v1` model (included below as an external benchmark baseline).

---

<a id="highlights"></a>
## Highlights

**FinModernBERT** shows that subspace-regularized adaptation, decoupled task manifolds, and adaptive post-hoc geometry calibration allow a **149M-parameter encoder** trained on a **single consumer 16 GB GPU** to outperform open-weight **7B universal embedders** (~47–53× larger) on English FinMTEB.

| Pillar | Design Choice | Measured Impact |
| :--- | :--- | :--- |
| **Single-GPU Pipeline** | All-linear `LoRA-DAPT` (<code>r = 32</code>) + 5-branch `FinTAGCL` on `ModernBERT-base` | Full 4-stage pipeline runs on **1× RTX 5070 Ti (16 GB)** |
| **Decoupled Task Manifolds** | Five `6.76M` LoRA adapters sharing one backbone (switched via `task=...`) | Near-orthogonal updates (`cos` avg **`+0.0984`**, sign **`51.62%`**); **zero weight duplication** |
| **Native 8K Long Context** | Alternating local/global attention with **FP32 mean pooling** | Prevents BF16 accumulation drift on 10-K/10-Q filings & earnings calls |
| **AdaWhite Calibration** | Adaptive centering + fractional power whitening <code>W(α) = V · diag(λ<sup>−α</sup>) · V<sup>⊤</sup></code> | **`+11.90` Macro Avg** on MLM DAPT · **`+2.36` Macro Avg** on contrastive embeddings |
| **Pareto Dominance** | Jointly optimizes Macro Avg and cross-category balance (Macro CV) | **`65.52%` Avg · `22.62%` CV** — **#2 overall**, **#1 CV**, dominates all 7B general models |

---

<a id="pipeline"></a>
## Architecture & Four-Stage Pipeline

Instead of forcing heterogeneous financial objectives into one monolithic 7B parameter block, FinModernBERT separates **domain knowledge**, **task geometry**, and **anisotropy correction** into four sequential stages:

```mermaid
flowchart LR
    S0["ModernBERT-base<br/>149M · 8K ctx<br/>37.02% Avg · 49.89% CV"]
    S1["Stage 1 · Corpus<br/>01_preparation.ipynb<br/>DOM Hygiene (No Tables)"]
    S2["Stage 2 · LoRA-DAPT<br/>02_dapt.ipynb · r=32<br/>38.41% Avg · 48.77% CV"]
    S3["AdaWhite on DAPT<br/>+11.90 Macro Avg<br/>50.31% Avg · 34.46% CV"]
    S4["Stage 3 · FinTAGCL<br/>03_fintagcl.ipynb · 5 LoRAs<br/>63.16% Avg · 24.91% CV"]
    S5["Stage 4 · AdaWhite<br/>04_finmteb.ipynb · FP32<br/>65.52% Avg · 22.62% CV"]

    S0 --> S1 --> S2 --> S4 --> S5
    S2 -.-> S3

    style S0 fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A
    style S1 fill:#F8FAFC,stroke:#475569,stroke-width:1.5px,color:#0F172A
    style S2 fill:#EBF3FA,stroke:#1B4965,stroke-width:1.5px,color:#0F172A
    style S3 fill:#FEF6EC,stroke:#B45309,stroke-width:1.5px,color:#0F172A
    style S4 fill:#FDF0EC,stroke:#D96B52,stroke-width:1.5px,color:#0F172A
    style S5 fill:#9E1F32,stroke:#0F172A,stroke-width:2px,color:#FFFFFF
```

- **End-to-end gain over `ModernBERT-base`:** **`+28.50` Macro Avg** (`37.02% → 65.52%`) and **`−27.27 pp` Macro CV** (`49.89% → 22.62%`).
- **Distillation efficiency:** Four `FinTAGCL` branches distill real-valued targets from frozen `Jasper-600M` (no generative LLM synthesis); **`lora_sts` is strictly teacher-free** yet ranks #1 overall in STS.
- **Declarative routing:** `routing_config.json` selects the adapter and applies `"query: "` / `"passage: "` prefixes automatically at inference time.

---

<a id="results"></a>
## FinMTEB Benchmark Results

Evaluated across **35 datasets and 7 task categories** on English FinMTEB (neural models only; excludes lexical `BOW`).

> [!IMPORTANT]
> **Raw vs. Calibrated Metrics.** Out of the box, `AutoModel.from_pretrained("denisalpino/FinModernBERT-embed")` outputs **raw contrastive** embeddings (**`63.16%` Macro Avg, `24.91%` Macro CV**). Headline **`65.52%` / `22.62%`** scores apply **AdaWhite** post-hoc calibration under the transductive `unlabeled_target` protocol (batch access to unlabeled task texts, zero test labels). For streaming single-query deployments, use the inductive `train_pool` protocol in `evaluation/adawhite.py`.

| Model | Group | Params | Scale | Macro Avg (%) ↑ | Macro CV (%) ↓ | Pareto Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `FinE5` | Financial | 7.0B | 47.0× | **67.70** | 26.86 | Frontier |
| **`FinModernBERT-embed + AdaWhite` (Ours)** | **Ours** | **149M** | **1.0×** | **65.52** | **22.62** | **Frontier (#1 CV)** |
| `e5-mistral-7b-instruct` | General | 7.0B | 47.0× | 64.80 | 27.13 | Dominated |
| `gte-Qwen1.5-7B-instruct` | General | 7.0B | 47.0× | 63.80 | 27.10 | Dominated |
| `bge-large-en-v1.5` | General | 335M | 2.2× | 63.40 | 29.60 | Dominated |
| `bge-m3` | General | 568M | 3.8× | 63.20 | 28.78 | Dominated |
| `NV-Embed v2` | General | 7.85B | 52.7× | 63.20 | 27.45 | Dominated |
| **`FinModernBERT-embed` (Ours, raw)** | **Ours** | **149M** | **1.0×** | **63.16** | **24.91** | — |
| `bge-en-icl` | General | 7.1B | 47.7× | 61.60 | 30.24 | Dominated |
| `FinModernBERT-embed-large-v1` | Financial | 395M | 2.7× | 60.70 | 25.86 | Dominated |
| `all-MiniLM-L12-v2` | General | 33.4M | 0.22× | 59.20 | 35.88 | — |
| `instructor-base` | General | 110M | 0.74× | 57.40 | 32.01 | — |
| `FinModernBERT-base + AdaWhite` (Ours) | Ours | 149M | 1.0× | 50.31 | 34.46 | — |
| `FinBERT` | Financial | 110M | 0.74× | 42.10 | 50.66 | — |
| `FinModernBERT-base` (Ours, raw DAPT) | Ours | 149M | 1.0× | 38.41 | 48.77 | — |
| `ModernBERT-base` | Base | 149M | 1.0× | 37.02 | 49.89 | — |
| `BERT (CLS)` | Base | 110M | 0.74× | 34.20 | 64.79 | — |

<details>
<summary><b>Expand Full 7-Category AdaWhite Calibration Ablation</b></summary>

<br/>

Static whitening (<code>α = 0.50</code>) lifts anisotropic MLM spaces overall (`+7.79` Avg) at the cost of Classification (`−2.13`), yet **hurts every single category** on contrastive embeddings (`−3.60` Avg). **AdaWhite** resolves both regimes via adaptive covariance anchoring and an isotropy gate:

| Model / Regime | Retr. | Class. | Clust. | Rerank. | STS | Summ. | Pair. | Macro Avg | Δ raw | Macro CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FinModernBERT-base` (`raw`) | 6.18 | 54.71 | 23.80 | 57.91 | 44.90 | 24.79 | 56.59 | 38.41 | — | 48.77 |
| &nbsp;&nbsp;`+Center` (<code>α = 0</code>) | 6.24 | 54.79 | 24.22 | 62.54 | 45.88 | 24.85 | 56.62 | 39.31 | `+0.90` | 49.52 |
| &nbsp;&nbsp;`+White` (static, <code>α = 0.50</code>) | 20.26 | 52.58 | **28.81** | 83.18 | 46.76 | 34.84 | 56.94 | 46.20 | `+7.79` | 41.95 |
| &nbsp;&nbsp;**`+AdaWhite` (Ours)** | **28.32** | **54.91** | **28.81** | **83.25** | **51.13** | **48.49** | **57.28** | **50.31** | **`+11.90`** | **34.46** |
| `FinModernBERT-embed` (`raw`) | 57.57 | 65.89 | 49.22 | **96.90** | 47.27 | 55.28 | 70.00 | 63.16 | — | 24.91 |
| &nbsp;&nbsp;`+Center` (<code>α = 0</code>) | 56.83 | **66.74** | 49.35 | **96.90** | 45.36 | 55.28 | 69.81 | 62.90 | `−0.26` | 25.53 |
| &nbsp;&nbsp;`+White` (static, <code>α = 0.50</code>) | 54.81 | 59.58 | 45.62 | 95.51 | 45.68 | 53.43 | 62.30 | 59.56 | `−3.60` | 26.52 |
| &nbsp;&nbsp;**`+AdaWhite` (Ours)** | **59.64** | 66.16 | **49.90** | **96.90** | **53.90** | **57.74** | **74.40** | **65.52** | **`+2.36`** | **22.62** |

</details>

---

<a id="quickstart"></a>
## Quickstart

### Minimal Inference Install

No CUDA 13 / `cuml` / `faiss-gpu-cuvs` stack is needed for inference:

```bash
pip install -U transformers peft torch safetensors huggingface_hub
```

> [!TIP]
> For long 8K filings on Ampere+ GPUs, install Flash Attention 2 (`pip install flash-attn --no-build-isolation`) and pass `attn_implementation="flash_attention_2"`. On `transformers >= 5.x`, you can pass `dtype=torch.bfloat16` if `torch_dtype` prints a deprecation warning.

### Python Usage

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "denisalpino/FinModernBERT-embed",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2",  # optional on Ampere+ GPUs
).to("cuda")

# 1. Asymmetric Retrieval (auto-applies "query: " / "passage: " prefixes)
queries = ["What drove Apple's services margin expansion in Q3?"]
passages = [
    "Services gross margin reached 74.0%, supported by higher cloud and licensing volume.",
    "The Federal Reserve maintained the target federal funds rate at 5.25%-5.50%.",
]
q_emb = model.encode(queries, task="retrieval.query")
p_emb = model.encode(passages, task="retrieval.passage")
print("Retrieval scores:", q_emb @ p_emb.T)

# 2. Semantic Textual Similarity (teacher-free lora_sts branch)
s_emb = model.encode(
    ["Revenue rose 8% YoY.", "Annual sales increased by eight percent."],
    task="sts",
)
print("STS cosine:", float(s_emb[0] @ s_emb[1]))

# 3. Other specialized branches
cls_emb  = model.encode(["Operating loss widened due to restructuring charges."], task="classification")
pair_emb = model.encode(["Fed signals rate cut in September."], task="pair_classification")
clu_emb  = model.encode(["Q2 semiconductor guidance beats consensus estimates."], task="clustering")
```

### Task Routing Table (`routing_config.json`)

| `task=...` Argument | Active LoRA Adapter | Query Prefix | Document Prefix | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `retrieval` (`retrieval.query` / `retrieval.passage`) | `lora_retrieval` | `"query: "` | `"passage: "` | Asymmetric search |
| `reranking` (`reranking.query` / `reranking.passage`) | `lora_retrieval` | `"query: "` | `"passage: "` | Candidate reranking |
| `summarization` | `lora_retrieval` | `"query: "` | `"passage: "` | Summary–document matching |
| `pair_classification` | `lora_pair` | — | — | Claim / headline pair tasks |
| `sts` | `lora_sts` | — | — | Teacher-free semantic similarity |
| `classification` | `lora_classification` | — | — | Sentiment & topic classification |
| `clustering` | `lora_clustering` | — | — | Document & topic clustering |
| `base` | *(disabled)* | — | — | Raw `ModernBERT-DAPT` backbone |

<details>
<summary><b>Two APIs: <code>FinModernBertModel</code> (HF) vs. Evaluation Harness (<code>evaluation/</code>)</b></summary>

<br/>

1. **Hugging Face Wrapper (`FinModernBertModel`)** — lightweight single-backbone encoder with `encode`, `encode_queries`, `encode_corpus`, `set_task`, `set_task_context`, and `attach_postprocessor(...)` for plugging in fitted `AdaWhite` statistics.
2. **Research Benchmark Harness (`evaluation/`)** — wraps `MultiAdapterSentenceTransformer` (`evaluation/modeling.py`) with `FP32Pooling`, per-profile `EmbeddingPostProcessing`, and `calibrate_for_task` (`evaluation/adawhite.py`), orchestrated by `run_evaluation` (`evaluation/evaluator.py`) for FinMTEB sweeps.

</details>

---

<a id="adapter-geometry"></a>
## Adapter Geometry & DAPT Insights

Exact **FP64** pairwise cosine similarity, sign agreement, and block-level Frobenius norms of the expanded updates <code>ΔW<sub>i</sub> = s<sub>i</sub> · (B<sub>i</sub>A<sub>i</sub>)</code> across all **88 shared backbone layers** (44 Attention + 44 MLP, **110.30M params**; dense head excluded):

<p align="center">
  <img src="paper/preprint/figures/matrix.png" width="100%" alt="LoRA Update Geometry: Cosine Similarity, Sign Agreement, and Block-Level Frobenius Norms">
</p>

- **Nearly orthogonal manifolds:** Off-diagonal cosine averages **`+0.0984`** (`[+0.0159, +0.2329]`) and sign agreement averages **`51.62%`** (`+1.62 pp` above chance). Nearly half of all coordinates carry opposing signs across task families, motivating decoupled adapters over monolithic training.
- **Hierarchy & MLP dominance:** Cosine clustering (<code>1 − cos</code>) pairs `STS ↔ Clustering` (`+0.233`) and `Pair Classif. ↔ Classification` (`+0.172`), weakly bridged by `Retrieval`. Total norms span **`3.7×`** (`5.52` → `20.58`), and the 44 MLP layers absorb **`64.5%–78.8%`** of squared Frobenius energy.

<details>
<summary><b>Expand Exact Norm & Pairwise Similarity Tables</b></summary>

<br/>

| Adapter Branch | Total ‖ΔW‖<sub>F</sub> | Attn (44L) | MLP (44L) | MLP Energy Share |
| :--- | ---: | ---: | ---: | ---: |
| `lora_retrieval` | 20.58 | 10.95 | 17.42 | 71.7% |
| `lora_clustering` | 17.45 | 8.03 | 15.49 | 78.8% |
| `lora_pair` | 12.54 | 7.44 | 10.10 | 64.8% |
| `lora_sts` | 7.41 | 3.83 | 6.35 | 73.3% |
| `lora_classification` | 5.52 | 3.29 | 4.43 | 64.5% |

| Adapter Pair | cos(ΔW<sub>i</sub>, ΔW<sub>j</sub>) | Sign Agreement | Δ vs. 50% |
| :--- | ---: | ---: | ---: |
| `STS` ↔ `Clustering` | `+0.233` | 53.7% | `+3.7 pp` |
| `Pair Classif.` ↔ `Classification` | `+0.172` | 53.2% | `+3.2 pp` |
| `Retrieval` ↔ `Clustering` | `+0.138` | 52.0% | `+2.0 pp` |
| `Retrieval` ↔ `Classification` | `+0.103` | 52.0% | `+2.0 pp` |
| `Retrieval` ↔ `Pair Classif.` | `+0.092` | 51.6% | `+1.6 pp` |
| `Classification` ↔ `Clustering` | `+0.073` | 51.3% | `+1.3 pp` |
| `Retrieval` ↔ `STS` | `+0.067` | 50.6% | `+0.6 pp` |
| `Classification` ↔ `STS` | `+0.052` | 50.7% | `+0.7 pp` |
| `Pair Classif.` ↔ `Clustering` | `+0.039` | 50.7% | `+0.7 pp` |
| `Pair Classif.` ↔ `STS` | `+0.016` | 50.3% | `+0.3 pp` |

</details>

<details>
<summary><b>Expand Pilot LoRA-DAPT Ablations (LR & Rank Sweeps)</b></summary>

<br/>

Pilot sweeps on a deterministic 5% chronological slice confirm **<code>η = 5 × 10<sup>−4</sup></code>** and **rank <code>r = 32</code>** as the accuracy–footprint sweet spot; rank-32 updates act as a structural regularizer against general-domain drift compared to full DAPT on 395M `FinModernBERT-large`.

<p align="center">
  <img src="paper/preprint/figures/learning_curves.jpg" width="48%" alt="LoRA-DAPT Learning Rate Sweep">
  &nbsp;
  <img src="paper/preprint/figures/r_comparison.jpg" width="48%" alt="LoRA-DAPT Rank Sweep">
</p>

</details>

---

<a id="reproducibility"></a>
## Reproducing the Pipeline

Run the four numbered notebooks sequentially to reproduce every stage from raw parsing to FinMTEB evaluation:

| Stage | Notebook | Core Modules | Key Output |
| :---: | :--- | :--- | :--- |
| **1** | [`01_preparation.ipynb`](01_preparation.ipynb) | `src/parsers/yahoo_parser.py`, `src/preprocessing/`, `src/utils/` | Cleaned, deduplicated news corpus *(HTML tables stripped)* |
| **2** | [`02_dapt.ipynb`](02_dapt.ipynb) | `src/dapt/{data,collator,training}.py` | Chronological split, fixed-mask val, `LoRA-DAPT` (`FinModernBERT-base`) |
| **3** | [`03_fintagcl.ipynb`](03_fintagcl.ipynb) | `src/fintagcl/{config,modeling,runtime}.py`, `src/fintagcl/training/` | Shared kNN graph + 5 LoRA adapters (`FinModernBERT-embed`) |
| **4** | [`04_finmteb.ipynb`](04_finmteb.ipynb) | `evaluation/{modeling,adawhite,evaluator}.py` | `AdaWhite` calibration + 35-dataset FinMTEB evaluation |

<details>
<summary><b>Full Training Environment (CUDA 13 Stack — <code>requirements.txt</code>)</b></summary>

<br/>

[`requirements.txt`](requirements.txt) pins the GPU training & evaluation stack for **CUDA 13.0** (`torch==2.14.1+cu130`, `cuml-cu13==26.10.0`, `cupy-cuda13x`, `faiss-gpu-cuvs==1.16.1`, `transformers>=5.0.0`, `peft==0.14.0`):

```bash
git clone https://github.com/denisalpino/FinModernBERT.git
cd FinModernBERT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> On CPU or CUDA 12.x, install matching PyTorch/FAISS builds instead of running `requirements.txt` verbatim—or use the minimal inference install in [Quickstart](#quickstart).

</details>

### Repository Structure

```text
FinModernBERT/
├── 01_preparation.ipynb          # Stage 1: URL scraping, parsing & DOM cleaning
├── 02_dapt.ipynb                 # Stage 2: Chronological splits, window cache & LoRA-DAPT
├── 03_fintagcl.ipynb             # Stage 3: kNN graph, pseudo-labels & 5 FinTAGCL loops
├── 04_finmteb.ipynb              # Stage 4: Calibration pool, AdaWhite & FinMTEB benchmark
├── src/
│   ├── dapt/                     # data.py, collator.py, training.py
│   ├── fintagcl/                 # config.py, modeling.py, runtime.py
│   │   └── training/             # common, retrieval, pair, sts, classification, clustering
│   ├── parsers/                  # yahoo_parser.py
│   ├── preprocessing/            # cleaning.py, filters.py
│   └── utils/                    # api_key_manager.py, proxy_manager.py, custom_tqdm.py
├── evaluation/
│   ├── modeling.py               # FP32Pooling & MultiAdapterSentenceTransformer
│   ├── adawhite.py               # AdaWhiteConfig, EmbeddingPostProcessing, calibrate_for_task
│   └── evaluator.py              # EvalConfig & FinMTEB runner
├── paper/preprint/               # Preprint LaTeX source, main.pdf & tracked figures/
├── scripts/
│   └── update_repo_stats.py      # Auto-generates themed telemetry SVGs
├── assets/                       # Auto-updated stats.json & light/dark telemetry SVGs
├── requirements.txt              # Full CUDA 13 training & evaluation stack
└── LICENSE                       # Apache License 2.0
```

*Raw scraped articles, intermediate caches, checkpoints, and the standalone Hugging Face export directory are excluded via `.gitignore`.*

---

<a id="limitations"></a>
## Limitations

1. **Tabular numerical QA in Retrieval:** Strong narrative news and filing retrieval (`TradeTheEventNews` `95.77`, `Apple10K` `87.38`, `FinanceBench` `73.04`) contrasts with weaker tabular numerical QA (`FinQARetrieval` `15.37`, `TATQARetrieval` `24.85`) because HTML tables were stripped during Stage 1 DOM cleaning.
2. **Academic & narrow-taxonomy Clustering:** Operational/entity clustering is strong (`PiiClustering` `83.95`, `MInDS14En` `74.40`), while academic preprints (`FinanceArxiv`) and fine-grained complaint taxonomies favor larger 7B models.
3. **Distillation & calibration scope:** Four of five `FinTAGCL` branches distill targets from frozen `Jasper-600M` (only `lora_sts` is teacher-free). Headline `65.52%` / `22.62%` figures use transductive `unlabeled_target` calibration; streaming single-query deployments should use the inductive `train_pool` protocol.

---

<a id="activity"></a>
## Community & Live Stats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/repo_stats_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/repo_stats_light.svg" />
  <img alt="Live repository and Hugging Face model statistics" src="assets/repo_stats_light.svg" width="100%" />
</picture>

<details>
<summary><b>Expand Star History</b></summary>

<br/>

<a href="https://www.star-history.com/#denisalpino/FinModernBERT&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=denisalpino/FinModernBERT&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=denisalpino/FinModernBERT&type=Date" />
    <img alt="FinModernBERT Star History Chart" src="https://api.star-history.com/svg?repos=denisalpino/FinModernBERT&type=Date" width="100%" />
  </picture>
</a>

</details>

---

<a id="citation"></a>
## Citation

```bibtex
[soon]
```

## License & Acknowledgements

- **License:** [Apache License 2.0](LICENSE).
- **Acknowledgements:** Built on [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base), Hugging Face `transformers` / `peft`, `Jasper-600M`, and the **FinMTEB** benchmark suite.

<div align="center">
  <br/>
  <sub>If this project helps your research, consider giving it a star ⭐ · <a href="#top">Back to top ↑</a></sub>
</div>