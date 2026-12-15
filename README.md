# Contour-Fragment Interleaving for Budgeted Multi-Tree Depth-First Traversal

Official open-source reproducibility artifact for:

> **Bui Phi Hung and Nguyen Minh Tuan**, *Budgeted Multi-Tree Depth-First Traversal with Contour-Fragment Interleaving: Exact Formulations, Dual-Feasible Lower Bounds, and Local Search* (submitted to *Computers & Operations Research*, Elsevier).

## Contents

- `idfs_cor/model.py`: Weighted rooted forest model with nonnegative depot-to-root portal costs $\delta_i \ge 0$ and two-boundary fragment costs.
- `idfs_cor/lower_bounds.py`: Polynomial-time $O(\sum_i m_i^2)$ Dual-Feasible Function (DFF) shortest-path lower bounds ($U^{(1)}, \dots, U^{(4)}$) and single-component precedence lower bounds.
- `idfs_cor/mip_solver.py`: Exact two-pass lexicographic HiGHS MIP formulations (`IDFS-MIP` with contour precedence and `NoPrec-MIP` without precedence for Price of Precedence).
- `idfs_cor/algorithms.py`: Independent PDFS, Best-order CC-PDFS, Closed-block IDFS, generalized $(2,1)$-bicriteria `B-IDFS`, `SFM-IDFS`, controlled Split-OFF vs. Split-ON ablations (`CC-RePack-NoSplit`, `CC-SFM-SplitOn`), and Exact Product-DAG oracle.
- `idfs_cor/verify.py`: Independent Invariants I1--I5 schedule verifier and brute-force open-postman Dijkstra oracle.
- `idfs_cor/instances.py`: Analytical adversarial families (Factor-Two, Portal Split-Barrier, Price-of-Precedence Star), multi-topology generators, and 2D spatial municipal utility feeder networks.
- `run_all_experiments.py`, `extract_tables_ledger.py`, `plot_all_figures.py`: End-to-end 7-block benchmark runner (552 forest instances), statistical ledger extractor, and figure reproduction suite.
- `results/`: Verified CSV and JSON outputs from the manuscript.
- `figures/tikz_src/`: Standalone LaTeX/TikZ source files for Figures 1 and 2.
- `figures/compiled/`: Finalized publication-grade vector PDF, SVG, and 600 DPI PNG figures (`fig1`--`fig7`) with `provenance.json`.
- `q1_figure_kit.py` & `SHA256SUMS.txt`: Shared publication plotting kit and SHA-256 integrity manifest.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To run the lightweight CPU verification script — executing live $O(L^2)$ contour-fragment DFF dynamic programming, exact Factor-Two / Price-of-Precedence / Portal-Barrier formula parity checks, Wilcoxon ablation statistics, and `scikit-learn` structural feature diagnostics without needing PyTorch, NetworkX, Pandas, or HiGHS re-solves:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

Verified summary metrics and diagnostic figures are written to `outputs_cpu/`.

## Quick Reproduction

```bash
pip install -r requirements.txt
python run_all_experiments.py
python extract_tables_ledger.py
python plot_all_figures.py
```
