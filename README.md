<<<<<<< HEAD
# COS 760 Group 13 — Semantic Relatedness in African Languages

**Semantic Relatedness Using SemRel Datasets: Cross-Lingual Sentence Similarity in Low-Resource African Languages**

*Phethani Maanda (u21506622), Zandy Nghondzweni (u26628709), Kgabo Tovia Moloto (u13083865)*

---

## Overview

This project investigates semantic textual relatedness (STR) across three low-resource African languages — **Amharic**, **Hausa**, and **Kinyarwanda** — using the SemRel2024 benchmark dataset. We compare three conditions using LaBSE:

| Condition | Description |
|-----------|-------------|
| **Zero-shot** | Raw LaBSE cosine similarity, no fine-tuning |
| **Cross-lingual** | Fine-tuned on English SemRel only, tested on African languages |
| **Supervised** | Fine-tuned on each language's own SemRel training split |

---

## Project Structure

```
semrel_project/
├── main.py                 # End-to-end experiment runner
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # HuggingFace dataset loading + preprocessing
│   ├── model.py            # LaBSE fine-tuning (all 3 conditions) + FLORES alignment
│   ├── evaluate.py         # Spearman ρ, significance tests, error analysis
│   └── visualise.py        # All plots and figures
├── checkpoints/            # Saved fine-tuned models (auto-created)
├── outputs/                # Figures (auto-created)
└── results/                # CSV result tables (auto-created)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** GPU strongly recommended for fine-tuning. The pipeline runs on CPU but will be slow.

### 2. Run the full pipeline

```bash
python main.py
```

This will:
1. Download SemRel2024 (amh, hau, kin) from HuggingFace
2. Download FLORES-200 alignment data
3. Run zero-shot evaluation
4. Fine-tune and evaluate cross-lingual condition (English SemRel → African languages)
5. Fine-tune and evaluate supervised condition (per-language)
6. Compute Spearman ρ for all conditions
7. Run permutation significance tests
8. Perform error analysis (top-30 errors, category labels, linguistic correlations)
9. Save all plots to `outputs/` and tables to `results/`

### 3. Quick debugging run (skip supervised fine-tuning)

```bash
python main.py --skip-supervised
```

### 4. Run on specific languages only

```bash
python main.py --languages hau kin
```

---

## Key Outputs

| File | Description |
|------|-------------|
| `results/spearman_results.csv` | Main results table: Spearman ρ by language × condition |
| `results/dataset_statistics.csv` | Dataset sizes and label distributions |
| `results/error_summary.csv` | Error category counts per language |
| `results/top30_errors_{lang}.csv` | Detailed top-30 error pairs per language |
| `results/linguistic_correlations.csv` | TTR / word-length correlation with error |
| `results/significance_tests.csv` | Permutation test p-values |
| `outputs/spearman_comparison.png` | Main comparison figure |
| `outputs/flores_alignment.png` | Embedding space shift before/after fine-tuning |
| `outputs/error_categories.png` | Stacked bar chart of error types |
| `outputs/scatter_{lang}_{cond}.png` | Gold vs predicted scatter per language/condition |
| `outputs/label_distributions.png` | Label KDE plots per language |

---

## Reproducibility

- Random seed: `42` (default; change with `--seed`)
- Model: `sentence-transformers/LaBSE` from HuggingFace
- Dataset: `SemRel/SemRel2024` from HuggingFace
- All scripts are deterministic given the same seed

---

## References

- Ousidhoum et al. (2024). SemRel2024: A collection of semantic textual relatedness datasets for 13 languages. *Findings of ACL 2024*.
- Feng et al. (2020). Language-agnostic BERT sentence embedding. *arXiv:2007.01852*.
- Ogueji et al. (2021). Small data? No problem! *1st Workshop on Multilingual Representation Learning*.
=======
# COS-760-Project-Semantic-Relatedness-Using-SemRel-Datasets
>>>>>>> 9b34dbb36bb1de614767d694b1c98291ebe6ed5d
