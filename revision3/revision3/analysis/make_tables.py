"""Writes every table of the paper from the saved results. python make_tables.py OUTDIR"""
import sys
from method import *
from review_results import by_level, folds, neighbours, recalls, score_parts, seeds, trust, varied, load, DEFAULT, NOISE

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent/"tables")
OUT.mkdir(parents=True, exist_ok=True)
num = lambda v, n=2: "---" if pd.isna(v) else f"{v:.{n}f}"
sign = lambda v, n=2: ("$+$" if round(v, n) > 0 else "$-$" if round(v, n) < 0 else "")+f"{abs(v):.{n}f}"
pval = lambda p: "$<$0.001" if p < .0005 else f"{p:.3f}" if p < .01 or .045 <= p < .055 else f"{p:.2f}"
wtl = lambda q: f"{q['wins']}/{q['ties']}/{q['losses']}"
level = lambda v: "Clean" if v == 0 else rf"{100*v:.0f}\%"


def write(name, rows):
    (OUT/name).write_text("\n".join(rows)+"\n")


def grouped(name, t, best, extra=None, digits=None):
    """Rows of the 24 methods in groups. best: max or min of each column, printed in bold."""
    digits = digits or {}
    rows = []
    for title, g in GROUPS:
        rows.append(rf"\multicolumn{{{len(t.columns)+1+(extra.shape[1] if extra is not None else 0)}}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for m, n in g.items():
            cell = []
            for c in t:
                d = digits.get(c, 2)
                s = num(t.loc[m, c], d)
                cell.append(rf"\textbf{{{s}}}" if round(t.loc[m, c], d) == best[c](t[c].round(d)) else s)
            rows.append((rf"\textbf{{{n}}}" if title == "Proposed" else n)+" & "+" & ".join(cell+(list(extra.loc[m]) if extra is not None else []))+r" \\")
        rows.append(r"\midrule")
    write(name, rows[:-1])


if __name__ == "__main__":
    # Clean data, with the dataset of 442 features in the last column.
    case = S[S.experiment == "case_study"].set_index("model").accuracy.copy()
    own = pd.read_csv(RES/"ensemble_case.csv").groupby("model").accuracy.mean()*100
    case[E], case[EC] = own["Refined-alpha-Ensemble-RWIFRVFL"], own["Consensus-Ensemble-RWIFRVFL"]
    t = pd.DataFrame({"acc": table("clean").mean(), "f1": table("clean", "f1_macro").mean(), "auc": table("clean", "auc").mean(), "rank": ranks(table("clean")), "case": case.reindex(ALL)}).loc[ALL]
    assert not t.isna().any().any()
    grouped("clean.tex", t, dict(acc=max, f1=max, auc=max, rank=min, case=max))
    t.to_csv(OUT/"clean.csv")

    # Label noise, with the ensemble against every baseline at 30-40%.
    q = against(E, BASE, "high")
    extra = pd.DataFrame({m: ["---", "---", "---"] if m not in q else [sign(q[m]["diff"]), wtl(q[m]), pval(q[m]["holm"])+("*" if q[m]["holm"] < .05 else "")] for m in ALL}, index=["d", "w", "p"]).T
    t = pd.DataFrame({f"{v}": cells("label_noise", [v])[ALL].mean() for v in LEVELS} | {"mean": table("label").mean(), "high": table("high").mean(), "rank": ranks(table("high"))})
    grouped("label.tex", t, {c: min if c == "rank" else max for c in t}, extra, {c: 1 if c in map(str, LEVELS) else 2 for c in t})

    # Feature noise.
    t = pd.DataFrame({f"{v}": cells("feature_noise", [v])[ALL].mean() for v in LEVELS} | {"mean": table("feature").mean(), "rank": ranks(table("feature"))})
    grouped("feature.tex", t, {c: min if c == "rank" else max for c in t}, None, {c: 1 if c in map(str, LEVELS) else 2 for c in t})

    # The four fuzzy and neuro-fuzzy networks.
    v = {(c, k): table(c, k)[FUZZY] for c, k in (("clean", "accuracy"), ("clean", "f1_macro"), ("clean", "auc"), ("label", "accuracy"), ("feature", "accuracy"))}
    rows = []
    for m in FUZZY:
        cell = [rf"\textbf{{{num(x[m].mean())}}}" if round(x[m].mean(), 2) == round(x.mean().max(), 2) else num(x[m].mean()) for x in v.values()]
        test = ["---"]*3 if m == RW else [f"{wtl(k)} ({pval(k['p'])})" for k in (pair(table(c), RW, m) for c in ("clean", "label", "feature"))]
        rows.append((r"\textbf{RW-IFRVFL}" if m == RW else NAME[m])+" & "+" & ".join(cell+test)+r" \\")
    write("family.tex", rows)

    # Repeated noise draws.
    T, L = A["Ensemble test, 30-40% label noise, all draws"], B["Comparisons at 30-40% label noise, all draws, accuracy"]
    T = pd.concat([T[T.metric == "accuracy"], L])
    def line(title, a, b, one=False):
        r = next(x for x in T.itertuples() if (x.model, x.reference) == (a, b))
        k = pair(draws, a, b)
        assert abs(k["diff"]-r.difference_pp) < 2e-3 and abs(k["p"]-r.p) < 1e-3  # The stored report used rounded reference values.
        return rf"{title} & {num(draws[a].mean())} & {num(draws[b].mean())} & {sign(k['diff'])} & {sign(k['low'])} to {sign(k['high'])} & {k['wins']} & {pval(k['p'])} & {'---' if one else pval(r.holm_p)} \\"
    head = lambda s: rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{s}}}}} \\"
    write("repeated.tex", [head("Evidence on against off ($\\alpha=0$)"), line("Ensemble of ten", "Ens-RW", "Ens-RVFL", True), line("Single network", "RW-IFRVFL-ext", "RVFL-ext"), r"\midrule",
        head("Parts of the evidence in the ensemble"), line("Weights only against no evidence", "Ens-RW-keep", "Ens-RVFL"), line("Label correction added to the weights", "Ens-RW", "Ens-RW-keep"),
        line("Trust fixed at $\\alpha=0.75$ against no evidence", "Ens-RW-fixed", "Ens-RVFL"), r"\midrule", head("Averaging"), line("Ten RVFL networks against one", "Ens-RVFL", "RVFL-ext"), r"\midrule",
        head("RW-IFRVFL-E against related networks")]+[line(NAME[b], "Ens-RW", b) for b in ("RVFL-ext", "IFRVFLC-ext", "edRVFL-ext", "edRVFL-FIS-K-ext", "edRVFL-FIS-C-ext", "WedRVFL")])

    # Parts of the signed score.
    t, c = score_parts()
    rows = []
    for title, k in (("RW-IFRVFL (signed score)", RW), ("No label is corrected", "RW-keep-target-ext"), (r"Membership without the factor $1-\nu_i$", "RW-unscaled-ext"),
                     (r"Ordinary fuzzy score ($g_i=1$, no hesitation)", "ordinary"), ("$k$NN-RVFL (majority label, no weights)", "kNN-RVFL-ext"), ("RVFL ($\\alpha=0$)", "RVFL-ext")):
        k_ = None if k == RW else pair(t, RW, k)
        rows.append(f"{title} & {num(c[k].mean())} & {num(t[k].mean())} & "+("--- & --- & --- & ---" if k_ is None else f"{sign(k_['diff'])} & {sign(k_['low'])} to {sign(k_['high'])} & {wtl(k_)} & {pval(k_['p'])}")+r" \\")
    write("parts.tex", rows)

    # Label correction of the single network and of both ensembles.
    one = lambda v: "---" if pd.isna(v) else f"{v:.1f}"
    show = ["really_wrong", "repaired", "damaged", "after"]
    m, _ = corrections()
    both = pd.concat([by_level("tuned")[0][show], m.loc[E][show], m.loc[EC][show]], axis=1)
    write("correction.tex", [level(i)+" & "+" & ".join(map(one, r))+r" \\" for i, r in zip(both.index, both.to_numpy())])

    # Appendix: details of the correction.
    f = by_level("fixed")[0]
    g = ["", "_minority", "_majority", "_inside", "_near", "_among"]
    write("by_group.tex", [level(i)+" & "+" & ".join(map(one, r))+r" \\" for i, r in zip(f.index, f[["damaged"+c for c in g]+["repaired"+c for c in g]].to_numpy())])
    write("predicted.tex", [level(i)+" & "+" & ".join(map(one, r))+r" \\" for i, r in zip(f.index, f[["expected_repaired", "repaired", "expected_repaired_inside", "repaired_inside", "expected_damaged", "damaged", "expected_damaged_inside", "damaged_inside"]].to_numpy())])
    n = neighbours()
    k9, w = n.xs(9, level="k"), pd.concat([100*n.mostly_wrong.unstack("k"), 100*n.agree.unstack("k")], axis=1)
    write("neighbours.tex", [level(v)+" & "+" & ".join([one(x) for x in w.loc[v]]+[num(k9.loc[v, c]) for c in ("nu_wrong_given", "nu_right_given", "nu_wrong_true", "nu_right_true", "auc_given", "auc_true")])+r" \\" for v in LEVELS])
    u, r = by_level("tuned")[0], recalls().groupby(level=["model", "label_noise"]).mean()
    c = pd.concat([u[["damaged_minority", "damaged_majority"]], m.loc[E][["damaged_minority", "damaged_majority"]], m.loc[EC][["damaged_minority", "damaged_majority"]]], axis=1)
    for k in ("recall_smaller", "recall_larger"):
        for a in ("RVFL-ext", RW):
            c[k+a] = r.loc[a, k]
    fo = pd.read_csv(RES/"ensemble_recall.csv").set_index(["model", "label_noise"])
    for k in ("recall_smaller", "recall_larger"):
        for a in (E, EC):
            c[k+a] = fo.loc[a, k]
    write("classes.tex", [level(i)+" & "+" & ".join(map(one, x))+r" \\" for i, x in zip(c.index, c.to_numpy())])
    rows, form = [], lambda q: f"{q['folds']:.0f} & {q['datasets']} & {sign(q['diff'])} & {wtl(q)} & {pval(q['p'])}"
    for name, lv in [(level(v), [v]) for v in NOISE]+[(r"30--40\%", HIGH)]:
        rows += ([r"\midrule"] if lv == HIGH else [])+[f"{name} & {form(trust('RW-fine-ext', lv))} & {form(trust('Ens-RW', lv))}"+r" \\"]
    write("trust.tex", rows+[rf"30--40\%, all draws & --- & --- & --- & --- & --- & {form(trust('Ens-RW', HIGH, False))}"+r" \\"])
    mean, sd, inside, _ = seeds()
    write("seeds.tex", [NAME[k]+" & "+" & ".join(f"{num(mean.loc[k, v])} & {num(sd.loc[k, v])} & {num(inside.loc[k, v])}" for v in METRICS)+r" \\" for k in ALL if k in mean.index])

    v = varied()
    cells_ = []
    for name, t in v.items():
        best = t.round(2).max()
        cells_.append([[f"{i:g}"+(r"$^\circ$" if i == DEFAULT[name] else "")]+[rf"\textbf{{{num(r[c])}}}" if round(r[c], 2) == best[c] else num(r[c]) for c in ("clean", "high")] for i, r in t.iterrows()])
    write("sensitivity.tex", [" & ".join(sum(((c[i] if i < len(c) else ["", "", ""]) for c in cells_), []))+r" \\" for i in range(max(map(len, cells_)))])

    # The dataset table.
    sizes = pd.read_csv(RES/"datasets.csv").set_index("dataset")
    encoded = {"adult": 105, "australian": 22, "breast": 41, "diabetes": 21, "heart": 13, "horse-colic": 63, "ionosphere": 33, "magic": 10,
               "mammographic": 5, "monk-2": 6, "mushroom": 115, "phoneme": 5, "pima": 8, "wisconsin": 30, "halophilic": 442}
    big = lambda v: f"{int(v):,}".replace(",", "{,}") if v >= 1000 else str(int(v))
    rows = []
    for d in ORDER+["halophilic"]:
        r = sizes.loc[d]
        name = {"diabetes": r"Diabetes Health Indicators~\cite{xie2019}", "halophilic": r"Halophilic proteins (Section~\ref{sec:casestudy})"}.get(d, TITLE.get(d))
        rows += [r"\midrule"] if d == "halophilic" else []
        rows.append(f"{name} & {big(r.n)} & {int(r.d_raw)} & {encoded[d]} & {big(r.n_neg)}\\,/\\,{big(r.n_pos)} & {r.n_neg/r.n_pos:.2f}"+r" \\")
    write("datasets.tex", rows)

    # Appendix: further variants, and the accuracy on every dataset.
    F = {"Ens-RW": r"\RE{} with the wider penalty range", "RW-fine-ext": r"\RW{} with 11 values of $\alpha$", "Weighted-edRWIFRVFL (r3)": r"edRVFL with the weights and labels of \RW{}",
         "edRWIFRVFL-AE-ext": r"Autoencoder variant of \RW{}", "edRWIFRVFL-CNN1D-ext": r"CNN variant of \RW{}"}
    write("further.tex", [n+" & "+" & ".join(num(cells(*x)[k].mean()) for x in (("benchmark",), ("label_noise", LEVELS), ("label_noise", HIGH), ("feature_noise", LEVELS)))+r" \\" for k, n in F.items()])
    pick = [RW, E, EC, "RVFL-ext", "IFRVFLC-ext", "NF-RVFL-ext", "edRVFL-ext", "edRVFL-FIS-K-ext", "WedRVFL", "IF-edRVFL-repro-ext", "TabM", "RF", "CatBoost", "SVM"]
    t = table("high")[pick].loc[ORDER]
    bold = lambda x, row: rf"\textbf{{{num(x)}}}" if round(x, 2) == round(row.max(), 2) else num(x)
    write("by_dataset.tex", [TITLE[d]+" & "+" & ".join(bold(x, t.loc[d]) for x in t.loc[d])+r" \\" for d in ORDER]+[r"\midrule", "Mean & "+" & ".join(bold(x, t.mean()) for x in t.mean())+r" \\"])
    if (RES/"ensemble_time.csv").exists():
        s = pd.read_csv(RES/"ensemble_time.csv").pivot(index="model", columns="dataset", values="seconds").rename({"Refined-alpha-Ensemble-RWIFRVFL": E, "Consensus-Ensemble-RWIFRVFL": EC})
        big = ["adult", "diabetes", "magic", "mushroom", "phoneme"]
        short = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}" if v >= .1 else f"{v:.3f}"
        write("time.tex", [NAME[k]+" & "+" & ".join([short(x) for x in s.loc[k, big]]+[short(s.loc[k].drop(big).median())])+r" \\" for k in ALL if k in s.index])
    print("tables written:", len(list(OUT.glob("*.tex"))))
