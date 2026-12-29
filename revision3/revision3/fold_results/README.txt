Results of every fold for "A Reliability-Weighted Intuitionistic Fuzzy Random Vector Functional-Link Classifier for Robust Binary Classification"

main_run_folds.csv       55,820 test folds of GitHub Actions run 51303650325 (repository khurshidKhan2111/r3)
last_controls_folds.csv  24,250 test folds of GitHub Actions run 51511317651
r3-code-results.zip      Earlier runs. RW-IFRVFL-E and RW-IFRVFL-EC (folder focus-14-results, GitHub Actions run 50857734949),
                         the general methods on clean data and on five noisy datasets, and the original penalty range

Output of analysis/reviewer_checks.py, with the settings of the main run:
reviewer_labels.csv      Right and wrong labels, and how many the single network reverses, by class and neighbourhood (Section 5.6, Appendix C)
reviewer_neighbours.csv  Non-membership from given and from true labels (Appendix C)
reviewer_grid.csv        Accuracy for fixed penalty and trust (Figure 6)
reviewer_ordinary.csv    Signed score of an ordinary fuzzy membership (Table 8)
reviewer_seeds.csv       Five draws of the random weights on clean data (Appendix D)
reviewer_vary.csv        Accuracy with one parameter of the single network changed at a time (Appendix E)
reviewer_ensemble.csv    Label counts of the ensemble with the wider penalty range. Folds with alpha <= 1/2 cannot reverse a label and were not refitted

Output of analysis/ensemble_checks.py:
ensemble_case.csv        RW-IFRVFL-E and RW-IFRVFL-EC on the halophilic protein dataset (Section 5.8)
ensemble_time.csv        Training times on one machine (Section 5.7)

Columns: dataset, model, label_noise and feat_noise (share or relative level of noise), draw (noise draw, 0 is the first),
fold (test fold, 0 to 9), params (chosen setting), inner_f1 (macro-F1 of that setting in the inner search), accuracy, f1_macro, auc,
tune_s, fit_s and predict_s (seconds). Accuracy, F1 and AUC are shares between 0 and 1. "minority" is the smaller class.
Model names: a name ending in -ext uses the wider penalty range. analysis/method.py in the repository links all names to those in the paper.
