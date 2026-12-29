"""Supplementary tables: every method on every dataset. python make_supplement.py"""
import subprocess
from method import *

OUT = HERE.parent/"supplement"
OUT.mkdir(exist_ok=True)
SHORT = {"adult": "Adult", "australian": "Austral.", "breast": "Breast", "diabetes": "Diabetes", "heart": "Heart", "horse-colic": "Horse-C.", "ionosphere": "Ionosph.", "magic": "Magic", "mammographic": "Mammogr.",
         "monk-2": "Monk-2", "mushroom": "Mushr.", "phoneme": "Phoneme", "pima": "Pima", "wisconsin": "Wiscons."}
PARTS = [("Accuracy on clean data", "clean", "accuracy"), ("Macro-F1 on clean data", "clean", "f1_macro"), ("AUC on clean data", "clean", "auc"),
         ("Accuracy under label noise, mean over the five levels", "label", "accuracy"), ("Accuracy at 30--40\\% label noise", "high", "accuracy"), ("Macro-F1 at 30--40\\% label noise", "high", "f1_macro"),
         ("AUC at 30--40\\% label noise", "high", "auc"), ("Accuracy under feature noise, mean over the five levels", "feature", "accuracy")]
text = [r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs}
\usepackage[a4paper,landscape,margin=0.6in]{geometry}
\usepackage[font=small,labelfont=bf]{caption}
\renewcommand{\thetable}{S.\arabic{table}}
\begin{document}
\begin{center}
{\Large Supplementary tables}\\[4pt]
A Reliability-Weighted Intuitionistic Fuzzy Random Vector Functional-Link Classifier for Robust Binary Classification
\end{center}
All values are in per cent and averaged over the ten test folds, for one noise draw. Best value per dataset in bold. The AUC of edRVFL-FIS and IF-edRVFL is computed from shares of votes, which makes it coarse.
"""]
for title, c, metric in PARTS:
    t = table(c, metric).loc[ORDER].T
    t["mean"] = t.mean(axis=1)
    rows = []
    for g, ms in GROUPS:
        rows.append(rf"\multicolumn{{16}}{{@{{}}l}}{{\emph{{{g}}}}} \\")
        for m, name in ms.items():
            rows.append(name+" & "+" & ".join(rf"\textbf{{{v:.2f}}}" if round(v, 2) == round(t[k].max(), 2) else f"{v:.2f}" for k, v in t.loc[m].items())+r" \\")
        rows.append(r"\midrule")
    text.append(r"\begin{table}[p]\centering\caption{"+title+r".}\footnotesize\setlength{\tabcolsep}{3.6pt}\begin{tabular}{@{}l"+"r"*15+r"@{}}\toprule"+"\nMethod & "+" & ".join(SHORT[d] for d in ORDER)+r" & Mean \\ \midrule"+"\n"+"\n".join(rows[:-1])+"\n"+r"\bottomrule\end{tabular}\end{table}")
# The dataset with 442 features. The two ensembles come from ensemble_checks.py.
q = S[S.experiment == "case_study"].set_index("model")[METRICS].copy()
own = 100*pd.read_csv(RES/"ensemble_case.csv").groupby("model")[METRICS].mean()
q.loc[E], q.loc[EC] = own.loc["Refined-alpha-Ensemble-RWIFRVFL"], own.loc["Consensus-Ensemble-RWIFRVFL"]
q = q.loc[ALL].round(2)
rows = []
for g, ms in GROUPS:
    rows += [rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{g}}}}} \\"]+[name+" & "+" & ".join(rf"\textbf{{{q.loc[m, k]:.2f}}}" if q.loc[m, k] == q[k].max() else f"{q.loc[m, k]:.2f}" for k in METRICS)+r" \\" for m, name in ms.items()]+[r"\midrule"]
text.append(r"\begin{table}[p]\centering\caption{The halophilic protein dataset (278 proteins, 442 features; Section 5.8 of the paper).}\footnotesize\begin{tabular}{@{}lccc@{}}\toprule"+"\nMethod & Accuracy & Macro-F1 & AUC \\\\ \\midrule\n"+"\n".join(rows[:-1])+"\n"+r"\bottomrule\end{tabular}\end{table}")
(OUT/"Supplementary_tables.tex").write_text("\n".join(text)+"\n\\end{document}\n")
r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "Supplementary_tables.tex"], cwd=OUT, capture_output=True, text=True)
log = (OUT/"Supplementary_tables.log").read_text(errors="replace")
print("supplement: exit", r.returncode, "pages", re.findall(r"\((\d+) page", log), "overfull", log.count("Overfull"))
