<div align="center">

<h1>FinModernBERT</h1>

<p><strong>Compact 149M-parameter financial embedding framework trained on a single 16GB GPU</strong><br />
Long-context (8,192 tokens) · 5 decoupled LoRA adapters · AdaWhite geometric calibration</p>

<p>
  <a href="https://huggingface.co/denisalpino/FinModernBERT-embed"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FinModernBERT--embed-FFD21E?style=for-the-badge" alt="Hugging Face Model" /></a>
  <a href="paper/preprint/main.pdf"><img src="https://img.shields.io/badge/Preprint-PDF-9E1F32?style=for-the-badge" alt="Preprint PDF" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1B4965?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <a href="#headline-results"><img src="https://img.shields.io/badge/FinMTEB-65.52%20Macro%20Avg-2E7D32?style=for-the-badge" alt="FinMTEB Score" /></a>
  <a href="#headline-results"><img src="https://img.shields.io/badge/Macro%20CV-22.62%25%20(%231)-3B82B6?style=for-the-badge" alt="Macro CV" /></a>
</p>

<p>
  <a href="#why-finmodernbert">Highlights</a> •
  <a href="#headline-results">Results</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#reproducing-the-pipeline">Pipeline</a> •
  <a href="#adapter-geometry--limitations">Analysis</a> •
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="paper/preprint/figures/pareto_bubble.png" width="100%" alt="Efficiency-Quality-Balance Pareto Frontier on FinMTEB" />
</p>

<p align="center">
  <em><strong>Figure 1.</strong> Efficiency–quality–balance Pareto frontier on English FinMTEB (35 datasets, excluding lexical BOW). Bubble diameter scales as <code>params<sup>1/3</sup></code>. At <strong>149M parameters</strong>, <strong>FinModernBERT-embed + AdaWhite</strong> dominates every open-weight 7B general-purpose embedder on both Macro Average and cross-category balance (CV), trailing only the 47× larger financial 7B <strong>FinE5</strong>.</em>
</p>

---

## Why FinModernBERT?

- **Single-GPU Reproducible:** The entire 4-stage pipeline — corpus preparation, rank-32 **LoRA-DAPT**, multi-adapter **FinTAGCL**, and post-hoc **AdaWhite** calibration — runs on a single **16GB GPU** (RTX 5070 Ti).
- **Decoupled Task Manifolds (No Gradient Interference):** Five specialized LoRA adapters share one frozen 149M ModernBERT-DAPT backbone (88 shared transformer linear layers, `110.30M` params excluding the dense head) and switch dynamically via `task=...` with zero weight duplication.
- **Native 8,192-Token Context:** Preserves ModernBERT's alternating local/global attention with **FP32 mean pooling** to prevent BF16 accumulation drift across long financial filings (10-K/10-Q, earnings calls, prospectuses).
- **AdaWhite Geometric Calibration:** A training-free, fractional-power whitening layer with an isotropy gate that rescues collapsed MLM spaces (**`+11.90`** Macro Avg on `FinModernBERT-base`) and harvests residual gains on contrastive spaces (**`+2.36`** Macro Avg on `FinModernBERT-embed`).

> **Note on naming:** This repository releases **FinModernBERT-embed (149M)** — built with **LoRA-DAPT + FinTAGCL + AdaWhite** on top of `answerdotai/ModernBERT-base`. It is distinct from the larger 395M full-DAPT `BatuhanECB/FinModernBERT-embed-large-v1`.

---

## Headline Results

Evaluated on English **FinMTEB** across all 7 categories (35 datasets):

| Model | Params | Macro Avg ↑ | Macro CV ↓ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **FinModernBERT-embed + AdaWhite (Ours)** | **149M** | **65.52** | **22.62%** | **#2 overall · #1 balance (CV)** |
| FinModernBERT-embed *(raw, no AdaWhite)* | 149M | 63.16 | 24.91% | Default `model.encode(...)` output |
| FinModernBERT-base + AdaWhite *(Ours)* | 149M | 50.31 | 34.46% | +11.90 over raw DAPT (`38.41`) |
| `e5-mistral-7b-instruct` *(best 7B general)* | 7.0B | 64.80 | 27.13% | 47× larger, dominated on Avg & CV |
| `FinE5` *(7B financial)* | 7.0B | 67.70 | 26.86% | 47× larger financial specialist |

> **Calibration note:** Out of the box, `denisalpino/FinModernBERT-embed` produces **raw contrastive** embeddings (`63.16` Macro Avg, `24.91%` CV). Headline `65.52` / `22.62%` scores use **AdaWhite** via the transductive `unlabeled_target` protocol (batch access to unlabeled task texts); for streaming single-query deployments, use the inductive `train_pool` protocol in `evaluation/adawhite.py`.

---

## Quickstart

### Minimal Inference Install

```bash
pip install -U transformers peft torch safetensors huggingface_hub
```

*(Optional, recommended for 8K context on Ampere+ GPUs: `pip install flash-attn --no-build-isolation`.)*

### Usage

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "denisalpino/FinModernBERT-embed",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    # attn_implementation="flash_attention_2",  # optional on supported GPUs
).to("cuda")

# 1. Asymmetric Retrieval (auto-routes to lora_retrieval + query/passage prefixes)
queries = ["What drove Apple's services margin expansion in Q3?"]
passages = [
    "Services gross margin reached 74.0%, supported by higher cloud and licensing volume.",
    "The Federal Reserve maintained the target federal funds rate at 5.25%-5.50%.",
]

q_emb = model.encode(queries, task="retrieval.query")
p_emb = model.encode(passages, task="retrieval.passage")
print("Retrieval scores:", q_emb @ p_emb.T)

# 2. Semantic Textual Similarity (auto-routes to lora_sts, no prefix)
s_emb = model.encode(
    ["Revenue rose 8% YoY.", "Annual sales increased by eight percent."],
    task="sts",
)
print("STS cosine:", float(s_emb[0] @ s_emb[1]))

# 3. Other specialized branches
cls_emb = model.encode(["Operating loss widened due to restructuring charges."], task="classification")
pair_emb = model.encode(["Fed signals rate cut in September."], task="pair_classification")
clu_emb = model.encode(["Q4 guidance beats consensus estimates."], task="clustering")
```

<details>
<summary><strong>Task Routing Table (<code>routing_config.json</code>)</strong></summary>

<br />

| Task (`task=...`) | Active Adapter | Query Prefix | Document Prefix | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `retrieval` (`retrieval.query` / `retrieval.passage`) | `lora_retrieval` | `"query: "` | `"passage: "` | Asymmetric search |
| `reranking` (`reranking.query` / `reranking.passage`) | `lora_retrieval` | `"query: "` | `"passage: "` | Candidate reranking |
| `summarization` | `lora_retrieval` | `"query: "` | `"passage: "` | Summary–document matching |
| `pair_classification` | `lora_pair` | — | — | Claim / headline pair classification |
| `sts` | `lora_sts` | — | — | Semantic textual similarity |
| `classification` | `lora_classification` | — | — | Sentiment & topic classification |
| `clustering` | `lora_clustering` | — | — | Document & topic clustering |
| `base` | *(disabled)* | — | — | Raw ModernBERT-DAPT backbone |

</details>

---

## Reproducing the Pipeline

The full training and evaluation workflow is organized into four sequential notebooks backed by modular Python packages:

| Stage | Notebook | Core Package | What It Does |
| :---: | :--- | :--- | :--- |
| **1** | `01_preparation.ipynb` | `src/parsers/`, `src/preprocessing/`, `src/utils/` | Collects, cleans, filters, and deduplicates financial news articles *(raw articles are not redistributed)*. |
| **2** | `02_dapt.ipynb` | `src/dapt/` | Chronological split, token-window caching, fixed-mask MLM validation, and rank-32 **LoRA-DAPT** training. |
| **3** | `03_fintagcl.ipynb` | `src/fintagcl/` | Builds the shared kNN graph and trains the 5 task-specialized LoRA adapters (`retrieval`, `pair`, `sts`, `classification`, `clustering`). |
| **4** | `04_finmteb.ipynb` | `evaluation/` | Runs FinMTEB evaluation with `MultiAdapterSentenceTransformer`, `FP32Pooling`, and **AdaWhite** calibration. |

### Repository Layout

```text
FinModernBERT/
├── 01_preparation.ipynb      # Stage 1: corpus collection & cleaning
├── 02_dapt.ipynb             # Stage 2: LoRA-DAPT pretraining
├── 03_fintagcl.ipynb         # Stage 3: 5-adapter FinTAGCL training
├── 04_finmteb.ipynb          # Stage 4: FinMTEB evaluation & AdaWhite
├── src/
│   ├── dapt/                 # Temporal split, collator, Trainer utilities
│   ├── fintagcl/             # ProjectConfig, runtime & 5 adapter loops
│   ├── parsers/              # Async Yahoo Finance news parser
│   ├── preprocessing/        # Cleaning & heuristic filtering
│   └── utils/                # Proxy/API rotation & tqdm helpers
├── evaluation/
│   ├── modeling.py           # MultiAdapterSentenceTransformer & FP32Pooling
│   ├── adawhite.py           # AdaWhite calibration & profiling layer
│   └── evaluator.py          # FinMTEB runner
├── paper/preprint/           # Preprint LaTeX sources, PDF & figures
└── requirements.txt          # Full CUDA 13 training/evaluation stack
```

### Training & Evaluation Environment

`requirements.txt` pins the full GPU training and evaluation stack (PyTorch `cu130`, `cuml-cu13`, `cupy-cuda13x`, `faiss-gpu-cuvs`). For inference only, use the minimal install command in [Quickstart](#quickstart) above.

```bash
pip install -r requirements.txt
```

---

## Adapter Geometry & Limitations

<details>
<summary><strong>Dive Deeper: Exact FP64 Adapter Orthogonality & Block Norms (Figure 2)</strong></summary>

<br />

<p align="center">
  <img src="paper/preprint/figures/matrix.png" width="100%" alt="Exact FP64 LoRA Update Geometry across 88 backbone layers" />
</p>

<p align="center">
  <em><strong>Figure 2.</strong> Exact <code>FP64</code> geometry of the five expanded FinTAGCL updates <code>ΔWᵢ = sᵢ(BᵢAᵢ)</code> across all <strong>88 shared backbone LoRA layers</strong> (44 Attention + 44 MLP, <code>110.30M</code> params; dense head excluded), ordered by hierarchical cosine clustering (<code>1 − cos</code>).</em>
</p>

- **Nearly orthogonal task manifolds:** Off-diagonal cosine similarity averages **`+0.0984`** (range `[+0.0159, +0.2329]`) and sign agreement averages **`51.62%`** (`+1.62 pp` above chance). Because nearly half of all coordinates carry opposing update signs across task families, keeping 5 decoupled adapters avoids destructive gradient interference.
- **Scale & block asymmetry:** Update norms span **`3.7×`** (`5.52` Classification → `20.58` Retrieval), and MLP projections absorb **64.5%–78.8%** of squared Frobenius energy across every branch.

</details>

### Known Limitations

1. **Tabular numerical QA in Retrieval:** Strong performance on narrative news and filings (`TradeTheEventNews` `95.77`, `Apple10K` `87.38`) contrasts with weaker scores on tabular numerical QA (`FinQARetrieval` `15.37`, `TATQARetrieval` `24.85`) due to stripping HTML tables during DOM cleaning.
2. **Academic & narrow-taxonomy Clustering:** Trails 7B models on academic preprints (`FinanceArxiv`) and fine-grained complaint taxonomies where broader pretraining and wider hidden dimensions help.
3. **Distillation & calibration scope:** Four of five branches distill real-valued targets from frozen `Jasper-600M` (only `lora_sts` is strictly teacher-free, yet ranks #1 overall in STS). Headline scores use transductive `AdaWhite` calibration (`unlabeled_target`); streaming single-query deployments should switch to inductive `train_pool` calibration.

---

## Citation

If you find this repository or the **FinModernBERT-embed** weights useful in your research, please cite our preprint:

```bibtex
@misc{finmodernbert2026,
  title  = {FinModernBERT: Compact Multi-Adapter Financial Embeddings on a Single GPU},
  author = {Denis Alpino},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/denisalpino/FinModernBERT}
}
```

## Acknowledgements & License

- Built on top of [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) and evaluated with [FinMTEB](https://github.com/yixuantt/FinMTEB).
- Code and model weights are released under the [Apache 2.0 License](LICENSE).