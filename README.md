# Budget-Constrained Joint Rule Distillation (JRD) for Financial Risk Review

Official implementation of **Budget-Constrained Joint Rule Distillation (JRD)**, a budget-constrained rule distillation framework that extracts compact, overlap-immune additive audit rule cards from a frozen XGBoost teacher ensemble.

**Authors:** Wenhao Yan\*, Kun Zhu  
**Affiliation:** School of Computer Science, Nanjing Audit University, Nanjing 211815, China  
**Contact:** `MP2509037@stu.nau.edu.cn`

---

## Overview

Production gradient-boosted decision trees (GBDTs) achieve strong ranking performance on tabular financial risk tasks, yet ensembles spanning hundreds of trees cannot be manually verified case by case. JRD bridges deployed tree ensembles and audit workpaper review through four stages:

1. **Candidate Tree-Path Extraction & Interval Merging (`route/rules.py`)**: Harvests root-to-internal-node prefixes and root-to-leaf paths from a frozen XGBoost teacher and merges repeated splits per feature into canonical half-open intervals.
2. **Development-Space Deduplication (`route/budget_algorithms.py`)**: Removes constant and empirically duplicate training match columns, retaining the simpler representative.
3. **Triple-Budget Joint Selection (`route/budget_algorithms.py`, `route/budget_models.py`)**: Enforces global library size ($|S| \le K$), mean per-record hits ($\le B$), and worst-case per-record hits ($\le M$) via exact $O(p^2)$ cached Schur-complement rank-one updates with $O(np)$ cumulative row-cap tracking (`cost-gain` / `gain`), alongside a hard-budget Elastic-Net packing variant (`enet-pack`).
4. **Joint Weighted Ridge Refitting & Audit Rule Cards (`route/models.py`, `route/budget_models.py`)**: Jointly estimates rule weights against the teacher's clipped continuous logits under unit-mean sample weights, eliminating co-occurrence double counting and producing audit rule cards with exact linear score recomputation.

---

## Repository Structure

```text
.
├── configs/
│   ├── experiment.json          # Core JRD budgets (B10/B20), CV grid, and ablation settings
│   ├── polish_bankruptcy.json   # Polish Bankruptcy teacher & fold configuration
│   └── spain_insolvency.json    # Spain Insolvency teacher & fold configuration
├── examples/
│   └── quickstart_jrd.py        # Self-contained runnable demo (frozen XGBoost -> JRD -> rule card)
├── route/
│   ├── budget_algorithms.py     # Cached Schur-complement O(p^2) greedy selection & deduplication
│   ├── budget_models.py         # Triple-budget packing, Elastic-Net screening, and model fitting
│   ├── candidates.py            # Structured candidate configuration grid
│   ├── models.py                # Logit transform, joint ridge solver, and threshold tuning
│   ├── rules.py                 # Tree-path extraction, interval merging, and binary match matrix
│   ├── selection.py             # Inner-CV out-of-fold budget and fidelity screening
│   ├── development.py           # Leakage-free development-set distillation pipeline
│   ├── evaluation.py            # Held-out evaluation utilities
│   ├── metrics.py               # Fidelity and ranking metrics
│   ├── ranked_metrics.py        # Top-k review queue metrics (Hits@100, Prec@100, Lift@100)
│   └── ...
├── study/                       # Multi-split study orchestration, operating points (JRD-C / JRD-W)
├── tests/                       # Unit tests for greedy Schur updates, budgets, and data guards
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Quickstart Demo

Run the self-contained example to verify tree-path extraction, cached Schur-complement selection under triple hard budgets, joint ridge refitting, and exact linear rule-card recomputation on synthetic tabular data:

```bash
python examples/quickstart_jrd.py
```

Run the core algorithm unit test:

```bash
python -m unittest tests/test_greedy.py
```

---

## Public Datasets

All four datasets evaluated in the paper are publicly available from their original sources:

| Dataset | Variables | Source |
|---|---|---|
| **Financial Misstatement** (U.S. corporate filings) | 28 | https://github.com/JarFraud/FraudDetection |
| **FiGraph** (corporate financial anomalies) | 32 | https://github.com/XiaoguangWang23/FiGraph |
| **Polish Bankruptcy** (1-year horizon) | 64 | https://doi.org/10.24432/C5F600 |
| **Spain Insolvency** (SME reorganization) | 9 | https://zenodo.org/records/14496904 |

---

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{yan2026jrd,
  author  = {Yan, Wenhao and Zhu, Kun},
  title   = {Budget-Constrained Joint Rule Distillation for Financial Risk Review},
  journal = {Applied Intelligence},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
