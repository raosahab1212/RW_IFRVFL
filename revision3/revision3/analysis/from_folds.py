"""Small result files that come straight from the fold archive.

python from_folds.py main_run_folds.csv last_controls_folds.csv r3-code-results.zip [OUTDIR]

  all_draws_by_dataset.csv  Means over all noise draws at 30-40% label noise, 15 methods.
  recall_by_class.csv       Share of each class that is classified correctly, by dataset and noise level, first draw.
                            Follows from the accuracy and the F1 score of the smaller class in every fold.
  trust_by_fold.csv         Chosen trust alpha and gain over the network without weighting, fold by fold.
  ensemble_corrections.csv  RW-IFRVFL-E and RW-IFRVFL-EC: labels that were wrong, repaired and damaged, summed over the ten folds and the
                            ten members. Suffix _0: larger class, _1: smaller class.
  ensemble_recall.csv       The same two networks: share of each class that is classified correctly, mean over the 14 datasets.
"""
import ast
import io
import sys
import zipfile
from data import *

K = ["experiment", "dataset", "model", "label_noise", "feat_noise", "draw", "fold"]
LARGE = ["adult", "diabetes", "magic", "mushroom", "phoneme"]
ONE = ["RVFL-ext", "RW-IFRVFL-ext", "Ens-RVFL", "Ens-RW", "Ens-RW-keep", "Ens-RW-fixed"]
TWO = ["edRWIFRVFL-AE-off", "edRWIFRVFL-AE-ext", "edRWIFRVFL-CNN1D-off", "edRWIFRVFL-CNN1D-ext", "IFRVFLC-ext", "edRVFL-ext",
       "edRVFL-FIS-K-ext", "edRVFL-FIS-C-ext", "WedRVFL"]


COUNTS = [c+s for s in ("", "_0", "_1") for c in ("appearances", "injected", "proposed", "reversed_n", "restored", "wrongly_reversed")]


def ensembles(path):
    """Folds of the run with the two ensembles, first draw of the random weights."""
    z = zipfile.ZipFile(path)
    x = pd.read_csv(io.BytesIO(z.read("r3-code-results/results/focus-14-results/all_folds.csv")))
    x = x[(x.seed == 42) & x.model.isin(["Refined-alpha-Ensemble-RWIFRVFL", "Consensus-Ensemble-RWIFRVFL"])]
    assert len(x) == 2*14*11*10 and x.groupby(["dataset", "model", "label_noise", "feat_noise"]).size().eq(10).all()
    return x


def recall(x):
    """True positives follow from accuracy and F1 = 2 TP / (2 TP + errors). Positive is the smaller class."""
    size = pd.read_csv(RES/"test_fold_sizes.csv").set_index(["dataset", "fold"])
    x = x[x.dataset.isin(ORDER)].join(size, on=["dataset", "fold"])
    n = x.smaller+x.larger
    errors = ((1-x.accuracy)*n).round()
    assert ((1-x.accuracy)*n-errors).abs().max() < 1e-6
    tp = np.where(errors == 0, x.smaller, x.f1_minority*errors/(2*(1-x.f1_minority).where(errors > 0, 1)))
    assert np.abs(tp-np.round(tp)).max() < 1e-5
    tp = np.round(tp)
    x["recall_smaller"], x["recall_larger"] = 100*tp/x.smaller, 100*(x.larger-(errors-(x.smaller-tp)))/x.larger
    assert x[["recall_smaller", "recall_larger"]].stack().between(0, 100).all()
    return x


if __name__ == "__main__":
    a, b = (pd.read_csv(p) for p in sys.argv[1:3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else RES
    high = lambda f: f[(f.experiment == "label_noise") & f.label_noise.isin(HIGH)]
    x = pd.concat([high(a)[high(a).model.isin(ONE)], high(b)[high(b).model.isin(TWO)]])
    n = x.groupby(["dataset", "model"]).size().unstack()
    assert n.shape == (14, 15) and (n.loc[LARGE] == 60).all().all() and (n.drop(LARGE) == 200).all().all()
    (100*x.groupby(["dataset", "model"])[METRICS].mean()).round(6).to_csv(out/"all_draws_by_dataset.csv")

    x = pd.concat([a, b]).drop_duplicates(K)
    x = x[x.experiment.isin(["benchmark", "label_noise"])]
    r = recall(x[(x.draw == 0) & x.model.isin(ONE+TWO)])
    r.groupby(["dataset", "model", "label_noise"])[["recall_smaller", "recall_larger"]].mean().round(6).to_csv(out/"recall_by_class.csv")

    rows, k = [], ["dataset", "label_noise", "draw", "fold"]
    for on, off in (("RW-fine-ext", "RVFL-ext"), ("RW-IFRVFL-ext", "RVFL-ext"), ("Ens-RW", "Ens-RVFL")):
        t = x[(x.model == on) & x.dataset.isin(ORDER)].merge(x[x.model == off][k+["accuracy"]], on=k, suffixes=("", "_off"))
        rows.append(t[k].assign(model=on, alpha=t.params.map(lambda p: ast.literal_eval(p)["alpha"]), gain=(100*(t.accuracy-t.accuracy_off)).round(6)))
    pd.concat(rows).to_csv(out/"trust_by_fold.csv", index=False)

    e = ensembles(sys.argv[3])
    e.groupby(["experiment", "dataset", "model", "label_noise", "feat_noise"])[COUNTS].sum().to_csv(out/"ensemble_corrections.csv")
    e = e[e.experiment.isin(["benchmark", "label_noise"])].assign(model=e.model.map({"Refined-alpha-Ensemble-RWIFRVFL": "Refined ensemble (r3)", "Consensus-Ensemble-RWIFRVFL": "Consensus ensemble (r3)"}))
    e = 100*e.groupby(["model", "label_noise", "dataset"])[["recall1", "recall0"]].mean().groupby(level=[0, 1]).mean()
    e.rename(columns={"recall1": "recall_smaller", "recall0": "recall_larger"}).round(6).to_csv(out/"ensemble_recall.csv")
    print({p.name: p.stat().st_size for p in out.glob("*.csv") if p.name in ("all_draws_by_dataset.csv", "recall_by_class.csv", "trust_by_fold.csv", "ensemble_corrections.csv", "ensemble_recall.csv")})
