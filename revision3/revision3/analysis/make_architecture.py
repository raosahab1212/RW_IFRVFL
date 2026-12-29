"""Draws Figure 1, the architecture of the proposed networks, with TikZ. python make_architecture.py OUTDIR"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent/"manuscript")
PICTURE = r"""
\begin{tikzpicture}[font=\footnotesize, >={Stealth[length=2mm]},
  box/.style={draw, rounded corners=2pt, align=center, inner sep=3.5pt, minimum height=9.5mm},
  net/.style={box, draw=blue!45!violet, fill=blue!45!violet!8, text width=46mm}, ev/.style={box, draw=teal!80!black, fill=teal!8, text width=52mm},
  wide/.style={box, draw=black!55, fill=black!4, text width=92mm}, opt/.style={box, draw=orange!85!black, fill=orange!8, dashed, text width=42mm}]
  \node[wide] (data) at (-31mm,0) {\textbf{Training samples} $(\mathbf{x}_i,y_i)$, features scaled to $[0,1]$};
  \node[net] (hid) at (-62mm,-17mm) {\textbf{Random hidden layer}\\ $\mathbf{h}_i=g(\mathbf{W}\mathbf{x}_i+\mathbf{b})$, \ $\mathbf{W},\mathbf{b}$ fixed};
  \node[net] (aug) at (-62mm,-31.5mm) {\textbf{Augmented vector}\\ $\mathbf{z}_i=[\mathbf{x}_i^\top,\mathbf{h}_i^\top]^\top$};
  \node[ev] (nu) at (0,-17mm) {\textbf{Non-membership} $\nu_i$\\ label disagreement of the neighbours};
  \node[ev] (mu) at (0,-31.5mm) {\textbf{Membership} $\mu_i$\\ $(1-\nu_i)\times$ similarity to the centroid};
  \node[ev] (score) at (0,-46mm) {\textbf{Evidence-fused score}\\ $S_i=(1-\alpha)+\alpha(\mu_i-\nu_i)$};
  \node[ev] (lab) at (0,-60.5mm) {\textbf{Weight and label}\\ $w_i=|S_i|$, \ $\tilde y_i=\operatorname{sign}(S_i)\,y_i$};
  \node[opt] (cons) at (61mm,-60.5mm) {\textbf{Consensus check}\\ (only in RW-IFRVFL-EC)\\ correct a label only if $\tau$ of five auxiliary networks also disagree with it};
  \node[wide] (beta) at (-31mm,-78mm) {\textbf{Closed-form output weights}\\ $\boldsymbol{\beta}=(\mathbf{Z}^\top\mathbf{D}\mathbf{Z}+\lambda\mathbf{I})^{-1}\mathbf{Z}^\top\mathbf{D}\tilde{\mathbf{y}}$, \ $\mathbf{D}=\mathrm{diag}(w_1,\dots,w_N)$};
  \node[wide] (pred) at (-31mm,-93mm) {\textbf{Prediction}\\ single network: $\operatorname{sign}(\boldsymbol{\beta}^\top\mathbf{z})$; \ ensembles: weighted mean of ten networks};
  \draw[->] (data.south) -- ++(0,-3.5mm) -| (hid.north);
  \draw[->] (data.south) -- ++(0,-3.5mm) -| (nu.north);
  \draw[->] (hid) -- (aug);
  \draw[->] (nu) -- (mu);
  \draw[->] (mu) -- (score);
  \draw[->] (score) -- (lab);
  \draw[->, dashed, orange!85!black] (cons) -- (lab);
  \draw (aug.south) |- ($(beta.north)+(0,3.5mm)$);
  \draw (lab.south) |- ($(beta.north)+(0,3.5mm)$);
  \draw[->] ($(beta.north)+(0,3.5mm)$) -- (beta.north);
  \draw[->] (beta) -- (pred);
\end{tikzpicture}
"""
HEAD = r"""\documentclass[12pt,border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\begin{document}"""

OUT.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as t:
    Path(t, "fig_architecture.tex").write_text(HEAD+PICTURE+r"\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_architecture.tex"], cwd=t, check=True, stdout=subprocess.DEVNULL)
    shutil.copy(Path(t, "fig_architecture.pdf"), OUT/"fig_architecture.pdf")
