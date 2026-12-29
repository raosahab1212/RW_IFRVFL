"""Models and numbers of the method paper. All values come from the saved results loaded by data.py."""
from data import *
from scipy.stats import friedmanchisquare

E, EC, RW = "Refined ensemble (r3)", "Consensus ensemble (r3)", "RW-IFRVFL-ext"
GROUPS = [
    ("Proposed", {RW: "RW-IFRVFL", E: "RW-IFRVFL-E", EC: "RW-IFRVFL-EC"}),
    ("Fuzzy and neuro-fuzzy models", {"IFRVFLC-ext": "IFRVFLC", "NF-RVFL-ext": "NF-RVFL", "ANFIS": "ANFIS"}),
    ("RVFL and ensemble deep RVFL networks", {"RVFL-ext": "RVFL", "edRVFL-ext": "edRVFL", "edRVFL-FIS-K-ext": "edRVFL-FIS-K", "edRVFL-FIS-C-ext": "edRVFL-FIS-C",
                                              "WedRVFL": "WedRVFL", "IF-edRVFL-repro-ext": "IF-edRVFL"}),
    ("Deep learning and label-noise methods", {"TabM": "TabM", "MLP-GCE": "MLP-GCE", "kNN-RVFL-ext": "$k$NN-RVFL"}),
    ("Tree ensembles", {"RF": "Random forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost"}),
    ("Kernel and classical methods", {"SVM": "SVM", "TRKM": "TRKM", "GBTSVM": "GBTSVM", "KNN": "KNN", "NB": "Naive Bayes"})]
NAME = {m: n for _, g in GROUPS for m, n in g.items()}
ALL = list(NAME)
BASE = [m for m in ALL if m not in (RW, E, EC)]
FUZZY = ["ANFIS", "NF-RVFL-ext", "IFRVFLC-ext", RW]
DEEP = ["edRVFL-ext", "edRVFL-FIS-K-ext", "edRVFL-FIS-C-ext", "WedRVFL", "IF-edRVFL-repro-ext"]
assert len(ALL) == 24 and len(BASE) == 21
COND = {"clean": ("benchmark", None), "label": ("label_noise", LEVELS), "high": ("label_noise", HIGH), "feature": ("feature_noise", LEVELS)}
table = lambda c, metric="accuracy", models=ALL: cells(COND[c][0], COND[c][1], metric)[models]
ranks = lambda t: t.rank(axis=1, ascending=False).mean()


def against(focal, others, c, metric="accuracy"):
    """Exact Wilcoxon over the 14 datasets, Holm over the given set of methods."""
    t = table(c, metric)
    q = {b: pair(t, focal, b) for b in others}
    for b, h in zip(q, holm([v["p"] for v in q.values()])):
        q[b]["holm"] = h
    return q


def corrections():
    """Label correction of the two ensembles by noise level and dataset, first noise draw, in per cent."""
    c = pd.read_csv(RES/"ensemble_corrections.csv")
    c = c[c.experiment.isin(["benchmark", "label_noise"]) & c.model.str.contains("Ensemble")]
    c = c.assign(model=c.model.map({"Refined-alpha-Ensemble-RWIFRVFL": E, "Consensus-Ensemble-RWIFRVFL": EC})).set_index(["model", "label_noise", "dataset"])
    assert not c.index.duplicated().any() and len(c) == 2*6*14
    r = pd.DataFrame({"reversed": 100*c.reversed_n/c.appearances, "gained": 100*c.restored/c.appearances, "repaired": 100*c.restored/c.injected.where(c.injected > 0),
                      "damaged": 100*c.wrongly_reversed/(c.appearances-c.injected), "after": 100*(c.injected-c.restored+c.wrongly_reversed)/c.appearances,
                      "precision": 100*c.restored/c.reversed_n.where(c.reversed_n > 0)})
    for k, s in ((1, "minority"), (0, "majority")):  # Class 1 is the smaller class.
        r["damaged_"+s] = 100*c[f"wrongly_reversed_{k}"]/(c[f"appearances_{k}"]-c[f"injected_{k}"])
        r["repaired_"+s] = 100*c[f"restored_{k}"]/c[f"injected_{k}"].where(c[f"injected_{k}"] > 0)
    m = r.groupby(level=[0, 1]).mean()
    m["really_wrong"] = 100*m.gained/m.reversed
    return m, r


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    s = pd.DataFrame({c: table(c).mean() for c in COND} | {c+" rank": ranks(table(c)) for c in COND}).round(2)
    s.index = [NAME[i] for i in s.index]; print(s.sort_values("high", ascending=False).to_string())
    for c in COND: print(c, "Friedman p", f"{friedmanchisquare(*[table(c)[m] for m in ALL]).pvalue:.1e}")
    for f in (E, EC, RW):
        for c in ("clean", "label", "high", "feature"):
            q = against(f, BASE, c); win = [NAME[b] for b in q if q[b]["holm"] < .05 and q[b]["diff"] > 0]; lose = [NAME[b] for b in q if q[b]["holm"] < .05 and q[b]["diff"] < 0]
            print(f"\n{NAME[f]:13}{c:8} significantly better than {win}; worse than {lose}")
            if c == "high": print("   ", {NAME[b]: (round(v["diff"], 2), v["wins"], round(v["p"], 3), round(v["holm"], 2)) for b, v in q.items()})
    m, r = corrections(); print(m.round(1).to_string())
    h = r.loc[(slice(None), HIGH), :].groupby(level=[0, 2]).mean()
    for k in ("precision", "repaired", "damaged", "after"):
        d = (h.loc[EC][k]-h.loc[E][k]).dropna(); print(k, "EC minus E at 30-40%:", round(d.mean(), 2), "lower/higher", (d < -1e-9).sum(), (d > 1e-9).sum(), "p", round(exact(d), 5), "means", round(h.loc[EC][k].mean(), 1), round(h.loc[E][k].mean(), 1))
    print("EC minus E accuracy 30-40:", {k: round(float(v), 3) for k, v in pair(table("high"), EC, E).items()})
    print("wrong labels after correction, EC, 30-40%: lower than before on", int((h.loc[EC].after < 35).sum()), "higher on", int((h.loc[EC].after > 35).sum()), h.loc[EC].after.round(1).to_dict())
