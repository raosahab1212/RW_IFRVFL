"""Writes the tables that describe methods and grids (Tables 1, 2, 3 and A.1). python make_text_tables.py OUTDIR"""
import sys
from math import prod
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent/"tables")
OUT.mkdir(parents=True, exist_ok=True)
MOST = 30  # Settings that a method may try.

# Table 1: fuzzy and intuitionistic fuzzy RVFL methods. The first row is the head.
RELATED = [['\\textbf{Method}', '\\textbf{Membership}', '\\textbf{Non-membership}', '\\textbf{Use of the evidence}', '\\textbf{Label correction}', '\\textbf{Trust learned from data}', '\\textbf{Closed form}'],
 ['IFRVFL~\\cite{Malik2022}', 'Distance to the class centre in kernel space', 'Heterogeneous neighbours', 'Non-negative score weight', 'No', 'No', 'Yes'],
 ['GE-IFRVFL-CIL~\\cite{ganaie2024}', 'IF membership', 'IF non-membership', 'Non-negative weight with class-imbalance weights and graph embedding', 'No', 'No', 'Yes'],
 ['IFK-RVFL~\\cite{hazarika2023}', 'IF membership in kernel space', 'IF non-membership', 'Non-negative weight in a kernel RVFL', 'No', 'No', 'Yes'],
 ['ACFRVFL~\\cite{sarkar2026}', 'SVDD-based affinity and $k$-NN class probability', '---', 'Non-negative fuzzy weight', 'No', 'No', 'Yes'],
 ['NF-RVFL~\\cite{Sajid2024}', 'TSK fuzzy rules', '---', 'Fuzzy rule layer, no sample weights', 'No', 'No', 'Yes'],
 ['IFRVFLC~\\cite{Mishra2023}',
  'Distance to the class centre in kernel space',
  '$(1-\\mu_i)\\times$ heterogeneous share within a radius',
  'Ha score weight, zero when $\\mu_i\\le\\nu_i$',
  'No',
  'No',
  'Yes'],
 ['WedRVFL~\\cite{shi2022}', '---', '---', 'Non-negative weight from the errors of the previous layer', 'No', 'Weight tuned', 'Yes, per layer'],
 ['IF-edRVFL~\\cite{sajid2026}',
  'Distance to the class centre in kernel space',
  '$(1-\\mu_i)\\times$ heterogeneous share within a radius',
  'Non-negative score weight in every layer',
  'No',
  'No',
  'Yes, per layer'],
 ['\\textbf{RW-IFRVFL (ours)}',
  '$(1-\\nu_i)\\times$ Gaussian centroid similarity',
  '$k$-NN label disagreement',
  'Signed fused score: weight $|S_i|$, label $\\operatorname{sign}(S_i)\\,y_i$',
  '\\textbf{Yes}',
  '\\textbf{Yes} ($\\alpha$)',
  'Yes']]

# Table 2: IFRVFLC and RW-IFRVFL. The first row is the head.
IFRVFLC = [['\\textbf{Component}', '\\textbf{IFRVFLC \\cite{Mishra2023}}', '\\textbf{RW-IFRVFL (proposed)}'],
 ['Membership $\\mu_i$',
  '$1-\\|\\phi(\\mathbf{x}_i)-C_{y_i}\\|/(r_{y_i}+\\delta)$ in kernel space',
  '$(1-\\nu_i)\\exp\\!\\left(-\\|\\mathbf{x}_i-\\mathbf{c}_{y_i}\\|^2/2\\sigma^2\\right)$ in input space'],
 ['Non-membership $\\nu_i$', '$(1-\\mu_i)\\rho_i$, with $\\rho_i$ the heterogeneous share within a radius', 'Share of the $k$ nearest neighbours with another label'],
 ['IFS validity $\\mu_i+\\nu_i\\le 1$', 'Guaranteed by the factor $(1-\\mu_i)$', 'Guaranteed by the factor $(1-\\nu_i)$'],
 ['Score', 'Ha et al.~\\cite{Ha2013}, non-negative', 'Chen--Tan score of the label fused with the evidence, signed'],
 ['Contradicted label', 'Down-weighted or removed', 'Corrected, weighted by the net evidence'],
 ['Undecided evidence', 'Weight from the Ha score', 'Weight zero'],
 ['Trust in the evidence', 'Fixed', '$\\alpha$ selected by cross-validation'],
 ['Special cases', '---', 'RVFL ($\\alpha=0$), score-weighted RVFL ($\\alpha=\\tfrac{1}{2}$)'],
 ['Closed-form output weights', 'Yes', 'Yes']]

# Table 3: training complexity.
COMPLEXITY = [['RVFL', '$\\mathcal{O}(N(d+L)^2+(d+L)^3)$'],
 ['edRVFL, WedRVFL', '$\\mathcal{O}(H[N(d+L)^2+(d+L)^3])$'],
 ['ANFIS', '$\\mathcal{O}(NRE)$'],
 ['NF-RVFL', '$\\mathcal{O}(NRd+N(d+L+R)^2+(d+L+R)^3)$'],
 ['IFRVFLC', '$\\mathcal{O}(N^2d+N(d+L)^2+(d+L)^3)$'],
 ['\\RW{} (proposed)', '$\\mathcal{O}(N^2d+N(d+L)^2+(d+L)^3)$'],
 ['\\RE{} (proposed)', 'ten times \\RW{}'],
 ['\\RC{} (proposed)', 'ten times \\RW{} and 25 small RVFL networks']]

# Table A.1: method, grid, and the number of values of every parameter. RW-IFRVFL-EC has two parts: the threshold only matters for alpha > 1/2.
GRIDS = [('RVFL', '$L\\in\\{50,100,150,200,300\\}$, $\\lambda\\in\\Lambda$', (5, 9)),
 ('RW-IFRVFL', 'as RVFL, $k\\in\\{3,9,25,50\\}$, $s\\in\\{0.5,1,1.5,2\\}$, $\\alpha\\in\\{0,0.5,0.75,1\\}$', (5, 9, 4, 4, 4)),
 ('\\RE{}',
  '$L\\in\\{50,100,150\\}$, $\\lambda\\in\\{10^{-3},\\dots,1\\}$, $\\alpha\\in\\{0,0.5,0.55,\\dots,0.9,1\\}$. Each member draws $k\\in\\{3,9,25,50\\}$ and $s\\in\\{0.5,1,2\\}$.',
  (3, 4, 11)),
 ('\\RC{}', 'the 30 settings of \\RE{}, each with a threshold $\\tau\\in\\{3,4,5\\}$ if $\\alpha>\\frac12$', ((3, 4, 2), (3, 4, 9, 3))),
 ('IFRVFLC', 'as RVFL, kernel width $\\gamma\\in\\{2^{-5},\\dots,2^{5}\\}$, radius $\\in\\{0.1,0.2,\\dots,1\\}$', (5, 9, 11, 10)),
 ('NF-RVFL', 'as RVFL, fuzzy rules $\\in\\{5,10,\\dots,50\\}$', (5, 9, 10)),
 ('edRVFL', '$L\\in\\{128,256,512\\}$, $H\\in\\{3,5,7\\}$, $1/\\lambda\\in\\Gamma$, activation $\\in\\{$SELU, ReLU, sigmoid$\\}$', (3, 3, 11, 3)),
 ('edRVFL-FIS-K and -C', '$L$, $H$, $\\lambda$ as edRVFL, sigmoid, fuzzy rules $\\in\\{5,10,15,20\\}$', (3, 3, 11, 4)),
 ('WedRVFL', 'as edRVFL, $\\omega_r\\in\\{0.2,0.4,0.6,0.8,1\\}$', (3, 3, 11, 3, 5)),
 ('IF-edRVFL', '$L$, $H$, $\\lambda$ as edRVFL, sigmoid, kernel width $\\in\\{0.25,0.5,1,2,4,8\\}$, radius $\\in\\{0.1,0.5,1\\}$', (3, 3, 11, 6, 3)),
 ('$k$NN-RVFL', 'as RVFL, $k\\in\\{3,9,25,49\\}$', (5, 9, 4)),
 ('TabM', 'width $\\in\\{64,128\\}$, blocks $\\in\\{2,3\\}$, dropout $\\in\\{0,0.1,0.25\\}$, learning rate $\\in\\{0.001,0.002,0.005\\}$, epochs $\\in\\{20,40\\}$, 8 heads', (2, 2, 3, 3, 2)),
 ('MLP-GCE', 'as TabM without heads, $q\\in\\{0.3,0.5,0.7,0.9\\}$', (2, 2, 3, 3, 2, 4)),
 ('SVM', '$C\\in\\{0.01,0.1,\\dots,1000\\}$, $\\gamma\\in\\{\\mathrm{scale},0.001,0.01,0.1,1,10\\}$', (6, 6)),
 ('Random forest', 'trees $\\in\\{100,200,500\\}$, depth $\\in\\{5,10,20,\\infty\\}$, samples per leaf $\\in\\{1,2,5\\}$, features $\\in\\{\\sqrt d,\\log_2 d,d/2\\}$', (3, 4, 3, 3)),
 ('XGBoost', 'trees $\\in\\{100,300,500\\}$, depth $\\in\\{3,5,7\\}$, learning rate $\\in\\{0.01,0.05,0.1,0.2\\}$, subsample and column sample $\\in\\{0.7,0.85,1\\}$', (3, 3, 4, 3, 3)),
 ('LightGBM', 'trees $\\in\\{100,300,500\\}$, leaves $\\in\\{15,31,63\\}$, learning rate $\\in\\{0.01,0.05,0.1,0.2\\}$, samples per leaf $\\in\\{10,20,50\\}$', (3, 3, 4, 3)),
 ('CatBoost', 'trees $\\in\\{200,500\\}$, depth $\\in\\{4,6,8\\}$, learning rate $\\in\\{0.03,0.1,0.2\\}$, L2 penalty $\\in\\{1,3,10\\}$', (2, 3, 3, 3)),
 ('KNN', '$k\\in\\{3,5,7,9,11,15,21\\}$, uniform or distance weights', (7, 2)),
 ('Naive Bayes', 'variance smoothing $\\in\\{10^{-9},\\dots,10^{-3}\\}$', (7,)),
 ('ANFIS', '$L\\in\\{2,3\\}$, learning rate $\\in\\{0.01,0.1\\}$, clusters $\\in\\{2,3,4\\}$', (2, 2, 3)),
 ('GBTSVM', '$d_1=d_2\\in\\{10^{-5},10^{-3},0.1,1,10\\}$, purity $\\in\\{0.85,0.9,0.925,0.95\\}$, smallest ball $\\in\\{1,2,4\\}$', (5, 4, 3)),
 ('TRKM', '$\\eta_1=\\eta_2\\in\\{0.01,0.1,1,10\\}$, $\\lambda_1=\\lambda_2\\in\\{0.001,0.1,1\\}$, $\\mu\\in\\{2^{-3},\\dots,2^{5}\\}$', (4, 3, 9))]
AFTER = ("\\RC{}", "$k$NN-RVFL")  # A rule follows these methods.

cell = lambda width, text: rf"\pcell{{{width}\textwidth}}{{{text}}}"
line = lambda widths, texts: " & ".join(cell(w, t) for w, t in zip(widths, texts))


def write(name, rows):
    (OUT/f"{name}.tex").write_text("\n".join(rows)+"\n")


W = (".13", ".16", ".16", ".20", ".08", ".08", ".07")
write("related", [r"\hline", line(W, RELATED[0])+r" \\", r"\hline"]+[line(W, r)+r" \\[2pt]" for r in RELATED[1:-1]]+[line(W, RELATED[-1])+r" \\", r"\hline"])
W = (".20", ".35", ".35")
write("ifrvflc", [r"\hline"]+[line(W, r)+r" \\ \hline" for r in IFRVFLC])
write("complexity", [" & ".join(r)+r" \\" for r in COMPLEXITY])
rows = []
for name, text, counts in GRIDS:
    size = sum(prod(c) for c in counts) if isinstance(counts[0], tuple) else prod(counts)
    rows.append(line((".19", ".62"), (name, text))+f" & {size:,} & {min(size, MOST)}"+r" \\")
    if name in AFTER:
        rows.append(r"\midrule")
write("grids", rows)
