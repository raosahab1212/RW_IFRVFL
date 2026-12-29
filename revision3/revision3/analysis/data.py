"""Loads the saved results of the two GitHub runs once, for all tables, figures and checks of the paper."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
RES = HERE/"results"
ORDER = ["adult", "australian", "breast", "diabetes", "heart", "horse-colic", "ionosphere", "magic", "mammographic",
         "monk-2", "mushroom", "phoneme", "pima", "wisconsin"]
TITLE = {d: d.capitalize() for d in ORDER} | {"horse-colic": "Horse-Colic", "monk-2": "Monk-2"}
LEVELS = [.05, .1, .2, .3, .4]
EARLIER = ["australian", "heart", "ionosphere", "magic", "wisconsin"]  # The datasets of the noise experiments in Revision 2.
HIGH = [.3, .4]
METRICS = ["accuracy", "f1_macro", "auc"]


def tables(path):
    """All tables of a markdown report, keyed by the heading above them."""
    out, head, rows = {}, "", []
    for line in Path(path).read_text().splitlines()+[""]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        else:
            if len(rows) > 2:
                df = pd.DataFrame(rows[2:], columns=rows[0])
                out[head] = df.apply(lambda c: pd.to_numeric(c, errors="coerce") if pd.to_numeric(c, errors="coerce").notna().any() else c)
            rows = []
            if line.startswith("#"):
                head = line.lstrip("# ").strip()
    return out


A, B = tables(RES/"main_run_summary.md"), tables(RES/"last_controls_summary.md")
first, last = pd.read_csv(RES/"main_run_settings.csv"), pd.read_csv(RES/"last_controls_settings.csv")
new = last[~last.model.isin(first.model.unique())]
S = pd.concat([first, new], ignore_index=True).rename(columns={m+"_mean": m for m in METRICS})
assert not S.duplicated(["experiment", "dataset", "model", "label_noise", "feat_noise"]).any()


def cells(experiment, levels=None, metric="accuracy", models=None):
    """Dataset by model table of ten-fold means in per cent, averaged over the noise levels asked for. First draw."""
    s = S[S.experiment == experiment]
    if levels is not None:
        s = s[s["label_noise" if experiment == "label_noise" else "feat_noise"].isin(levels)]
    t = s.pivot_table(index="dataset", columns="model", values=metric, aggfunc="mean")
    return t if models is None else t[models]


def exact(d):
    """Exact two-sided Wilcoxon signed-rank test with mid-ranks for ties. Zero differences are dropped."""
    d = np.round(np.asarray(d, float), 10)
    d = d[d != 0]
    if not len(d):
        return 1.
    r = np.round(2*rankdata(abs(d))).astype(int)
    count = np.zeros(r.sum()+1)
    count[0] = 1
    for v in r:
        count[v:] += count[:-v].copy()
    w = r[d > 0].sum()
    p = count/count.sum()
    return float(min(1., 2*min(p[:w+1].sum(), p[w:].sum())))


def pair(t, a, b):
    d = (t[a]-t[b]).to_numpy()
    low, high = np.percentile(np.random.default_rng(42).choice(d.round(10), (10000, len(d))).mean(1), [2.5, 97.5])
    return dict(diff=d.mean(), low=low, high=high, wins=int((d.round(10) > 0).sum()), ties=int((d.round(10) == 0).sum()),
                losses=int((d.round(10) < 0).sum()), p=exact(d))


def holm(ps):
    ps, out, worst = np.asarray(ps, float), np.empty(len(ps)), 0.
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        worst = out[j] = max(worst, min(1., ps[j]*(len(ps)-i)))
    return out


# Mean by dataset over all noise draws, 30-40% label noise, from the per-fold files. draws holds the accuracy.
ALL_DRAWS = pd.read_csv(RES/"all_draws_by_dataset.csv").set_index(["dataset", "model"])
draws = ALL_DRAWS.accuracy.unstack().loc[ORDER]
assert list(draws.index) == ORDER
SWITCH = {"Single": ("RW-IFRVFL-ext", "RVFL-ext"), "Ensemble": ("Ens-RW", "Ens-RVFL"),
          "Autoencoder": ("edRWIFRVFL-AE-ext", "edRWIFRVFL-AE-off"), "CNN": ("edRWIFRVFL-CNN1D-ext", "edRWIFRVFL-CNN1D-off")}
