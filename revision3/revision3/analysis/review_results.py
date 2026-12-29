"""Summaries of reviewer_checks.py and of the fold archive, for tables, figures and the text check."""
from data import *

NOISE = [0.]+LEVELS
OF = ("minority", "majority", "inside", "near", "among")
load = lambda name: pd.read_csv(RES/f"reviewer_{name}.csv")


def folds(which):
    """Shares of labels in per cent, fold by fold. Networks with alpha <= 1/2 reverse no label."""
    d = load("ensemble" if which == "ensemble" else "labels")
    if which != "ensemble":
        d = d[d.rule == which]
    assert len(d) == 840 and not d.duplicated(["dataset", "label_noise", "fold"]).any()
    d = d.copy()
    right, wrong = d.right_minority+d.right_majority, d.wrong_minority+d.wrong_majority
    damaged, repaired = d.damaged_minority+d.damaged_majority, d.repaired_minority+d.repaired_majority
    none = d.alpha <= .5
    assert right[~none].notna().all() and (damaged[none].fillna(0) == 0).all() and (repaired[none].fillna(0) == 0).all()
    seen = right+wrong
    out = d[["dataset", "label_noise", "fold", "alpha"]].copy()
    out["reversed"] = (100*(damaged+repaired)/seen).where(~none, 0.)
    out["gained"] = (100*repaired/seen).where(~none, 0.)  # Repaired labels as a share of all labels.
    out["damaged"] = (100*damaged/right).where(~none, 0.)
    out["repaired"] = (100*repaired/wrong.where(wrong > 0)).where(~none, 0.).where(d.label_noise > 0)
    out["after"] = (100*(wrong-repaired+damaged)/seen).where(~none, 100*d.label_noise)
    if which != "ensemble":
        for c in OF:
            out["damaged_"+c] = 100*d["damaged_"+c]/d["right_"+c].where(d["right_"+c] > 0)
            out["repaired_"+c] = 100*d["repaired_"+c]/d["wrong_"+c].where(d["wrong_"+c] > 0)
            out["share_"+c] = 100*(d["right_"+c]+d["wrong_"+c])/seen
        for tag, r, w in (("", right, wrong), ("_inside", d.right_inside, d.wrong_inside)):
            if "damaged_count"+tag in d:
                out["expected_damaged"+tag] = 100*d["damaged_count"+tag]/r.where(r > 0)
                out["expected_repaired"+tag] = 100*d["repaired_count"+tag]/w.where(w > 0)
        for c in ("minority", "majority"):
            if "g_"+c in d:
                out["g_"+c], out["nu_"+c] = d["g_"+c]/d["right_"+c], d["nu_"+c]/d["right_"+c]
        out["accuracy"] = 100*d.accuracy
    return out


def by_level(which):
    """Average over folds, then over the 14 datasets, by noise level. really_wrong is the ratio of two of these averages."""
    t = folds(which).drop(columns="fold").groupby(["label_noise", "dataset"]).mean()
    assert t.groupby(level=0).size().eq(14).all()
    m = t.groupby(level=0).mean()
    m["really_wrong"] = 100*m.gained/m.reversed
    return m, t


def neighbours():
    n = load("neighbours")
    assert len(n) == 2800
    return n.drop(columns="fold").groupby(["label_noise", "k", "dataset"]).mean().groupby(level=[0, 1]).mean()


DEFAULT = dict(k=9, sigma_scale=1.5, n_hidden=100)  # With penalty 0.1 and alpha = 0.75.


def varied():
    """Accuracy by dataset with one parameter of the single network changed at a time. {parameter: table with value, clean, high}"""
    v = load("vary_by_dataset").set_index(["label_noise", *DEFAULT, "dataset"]).accuracy
    assert len(v) == 3*15*14
    m, out = v.groupby(level=[0, 1, 2, 3]).mean(), {}
    for name in DEFAULT:
        x = m.reset_index()
        for other in DEFAULT:
            if other != name:
                x = x[x[other] == DEFAULT[other]]
        x = x.set_index([name, "label_noise"]).accuracy.unstack()
        out[name] = pd.DataFrame({"clean": x[0.], "high": x[[.3, .4]].mean(axis=1)})
    return out


def penalty_map():
    """Mean accuracy for fixed alpha and penalty, by dataset. L = 100, k = 9, s = 1.5."""
    g = load("grid_by_dataset")
    assert len(g) == 6*14*11*10
    return g.set_index(["label_noise", "alpha", "exponent", "dataset"]).accuracy


def trust(model, levels, first_draw=True):
    """Gain over the network without weighting in the folds in which tuning chose alpha > 1/2."""
    t = pd.read_csv(RES/"trust_by_fold.csv")
    t = t[(t.model == model) & t.label_noise.isin(levels) & ((t.draw == 0) | (not first_draw))]
    d = t[t.alpha > .5].groupby("dataset").gain.mean()
    return dict(folds=100*(t.alpha > .5).mean(), datasets=len(d), diff=d.mean(), wins=int((d > 1e-9).sum()), ties=int((d.abs() <= 1e-9).sum()),
                losses=int((d < -1e-9).sum()), p=exact(d))


def recalls():
    r = pd.read_csv(RES/"recall_by_class.csv").set_index(["model", "label_noise", "dataset"])
    return r[["recall_smaller", "recall_larger"]]


def score_parts():
    """Versions of the signed score in the single network, 30-40% label noise, first draw, accuracy by dataset."""
    t = cells("label_noise", HIGH)[["RW-IFRVFL-ext", "RW-keep-target-ext", "RW-unscaled-ext", "kNN-RVFL-ext", "RVFL-ext"]]
    o = load("ordinary")
    assert len(o) == 420
    c = cells("benchmark")[t.columns]
    g = 100*o.groupby(["dataset", "label_noise"]).accuracy.mean().unstack()
    return t.assign(ordinary=g[HIGH].mean(axis=1)), c.assign(ordinary=g[0.])


def seeds():
    s = load("seeds")
    s = s[["dataset", "model", "fold", "seed"]+METRICS]
    assert s.groupby("model").size().eq(700).all()
    t = 100*s.groupby(["model", "seed", "dataset"])[METRICS].mean()
    over = t.groupby(level=["model", "seed"]).mean().groupby(level="model")
    inside = t.groupby(level=["model", "dataset"]).std().groupby(level="model").mean()
    return over.mean(), over.std(), inside, t


if __name__ == "__main__":
    for w in ("tuned", "fixed", "true evidence"):
        print(w), print(by_level(w)[0].round(1).T.to_string())
