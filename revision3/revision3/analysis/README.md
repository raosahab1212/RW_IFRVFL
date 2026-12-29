# Tables and figures of the paper

    python make_all.py          # every table and figure of the paper, written to ../tables and ../figures
    python make_supplement.py   # every method on every dataset, written to ../supplement

Needs Python 3.13 with numpy, pandas, scipy, scikit-learn and matplotlib. Figure 1 and the supplement also need LaTeX with latexmk and TikZ.

| File | Content |
| --- | --- |
| `make_tables.py` | Tables with results, and the dataset table |
| `make_text_tables.py` | Tables 1, 2, 3 and A.1 (methods, complexity, grids) |
| `make_architecture.py` | Figure 1 |
| `make_figures.py` | Figures 2, 4, 6 and 7 |
| `make_figures_stats.py` | Figures 3, 5, 8, 9, C.1, E.1 and F.1 |
| `method.py` | The 24 methods of the paper and their names in the result files |
| `results/main_run_*` | GitHub run 51303650325: all methods, all noise levels, repeated noise draws. It also contains the folds of RW-IFRVFL-E and RW-IFRVFL-EC from run 50857734949 |
| `results/last_controls_*` | GitHub run 51511317651: repeated draws for the related networks, original penalty range |
| `results/original_range_folds.csv` | The RVFL networks with the original penalty range, taken from `r3-code-results.zip` |
| `results/all_draws_by_dataset.csv`, `recall_by_class.csv`, `trust_by_fold.csv`, `ensemble_corrections.csv`, `ensemble_recall.csv` | Output of `from_folds.py`, taken from the results of every fold |
| `results/reviewer_*.csv` | Output of `reviewer_checks.py`: label correction of the single network, map of penalty and trust, sensitivity to the other parameters, five draws of the random weights, ordinary fuzzy score |
| `results/ensemble_case.csv`, `ensemble_time.csv` | Output of `ensemble_checks.py`: the two ensembles on the halophilic protein dataset, and training times |
| `reviewer_checks.py`, `ensemble_checks.py` | Run in the experiment checkout, next to `all14.py` |
| `checks_edrvfl_fis/` | Comparison of `edrvfl.py` with the original authors' MATLAB code in GNU Octave |
