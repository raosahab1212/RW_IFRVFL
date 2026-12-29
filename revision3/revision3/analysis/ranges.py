"""Accuracy at 30-40% label noise with the original and the wider penalty range, first draw."""
from data import *

FIVE = ["RVFL", "RW-IFRVFL", "edRVFL", "edRVFL-FIS-K", "edRVFL-FIS-C"]


def narrow(levels=HIGH, experiment="label_noise", models=FIVE):
    """The five methods with their original ranges: five datasets from the archive of r3, nine from the last run."""
    old = pd.read_csv(RES/"original_range_folds.csv")
    old = old[old.model.isin(models) & (old.experiment == experiment)]
    level = "label_noise" if experiment == "label_noise" else "feat_noise"
    keep = lambda d: d[d[level].isin(levels)] if experiment != "benchmark" else d
    a = 100*keep(old).groupby(["dataset", "model"]).accuracy.mean().unstack()
    b = last[last.model.isin(models) & (last.experiment == experiment)]
    b = keep(b).groupby(["dataset", "model"]).accuracy_mean.mean().unstack() if len(b) else None
    t = pd.concat([a, b]) if b is not None else a
    assert len(t) == 14 and not t.index.duplicated().any() and not t.isna().any().any()
    return t.loc[ORDER, models]


if __name__ == "__main__":
    n = narrow()
    w = cells("label_noise", HIGH)
    for m in FIVE:
        q = pair(pd.DataFrame({"wide": w[m+"-ext"], "narrow": n[m]}), "wide", "narrow")
        print(f"{m:14s} narrow {n[m].mean():.2f} wide {w[m+'-ext'].mean():.2f} gain {q['diff']:+.2f} [{q['low']:+.2f},{q['high']:+.2f}] {q['wins']}/{q['ties']}/{q['losses']} p={q['p']:.4f}")
    c, cw = narrow(experiment="benchmark"), cells("benchmark")
    for m in FIVE:
        q = pair(pd.DataFrame({"wide": cw[m+"-ext"], "narrow": c[m]}), "wide", "narrow")
        print(f"clean {m:14s} narrow {c[m].mean():.2f} wide {cw[m+'-ext'].mean():.2f} gain {q['diff']:+.2f} p={q['p']:.3f}")
    print(B["Folds at 30-40% noise that chose the strongest original penalty (%)"].to_string())
