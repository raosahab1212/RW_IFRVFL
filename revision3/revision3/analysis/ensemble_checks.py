"""Two small runs for the ensembles RW-IFRVFL-E (refined trust) and RW-IFRVFL-EC (consensus check). Run in the experiment
checkout, next to all14.py. The settings and the search are those of the three-method run (GitHub run 50857734949).

  case   Nested cross-validation on the halophilic proteins, which that run did not contain.
  time   Final fit at 30% label noise, first fold, stored settings. One method after the other on the same machine, one thread.
  check  Refits stored folds and compares the accuracy.

python ensemble_checks.py case|time|check main_run_folds.csv focus_folds.csv
"""
import all14 as Z  # Sets the thread limits and registers the earlier methods first.
import ast
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import datasets as D
import evaluate as E
import focus_models as F
import models as M
import rvfl_variants
import rw_ifrvfl

OUT = Path("ensembles")
MINE = [F.FINE, F.CONS]
new = M.configs
M.configs = lambda name, n=30, seed=42: F.candidates(name) if name in MINE else new(name, n, seed)


def clear():
    rw_ifrvfl.clear_cache()
    rvfl_variants._D2_CACHE.clear()
    F._vote_cache.clear()


def case(t):
    name, f = t
    clear()
    X, y, _ = D.load("halophilic")
    row, = E.run_outer(name, X, y, "halophilic", folds=[f])
    return row


def refit(t):
    ds, name, ln, fn, f, params, stored = t
    clear()
    X, y, _ = D.load(ds)
    tr, te = E.outer_splits(ds, y)[f]
    r = E.fit_score(name, ast.literal_eval(params), X.iloc[tr], E.flip_labels(y[tr], ln, 42+f), X.iloc[te], y[te], fn, 42+f)
    return ds, name, ln, fn, f, r["accuracy"], stored


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main, mine = pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3])
    if sys.argv[1] == "case":
        with ProcessPoolExecutor(4) as pool:
            pd.DataFrame(list(pool.map(case, [(m, f) for m in MINE for f in range(10)]))).to_csv(OUT/"case.csv", index=False)
    elif sys.argv[1] == "check":
        s = mine[mine.model.isin(MINE) & ~mine.dataset.isin(D.LARGE)].sample(120, random_state=1)
        with ProcessPoolExecutor(4) as pool:
            r = pd.DataFrame(list(pool.map(refit, [(x.dataset, x.model, x.label_noise, x.feat_noise, x.fold, x.params, x.accuracy) for x in s.itertuples()])),
                             columns=["dataset", "model", "label_noise", "feat_noise", "fold", "accuracy", "stored"])
        print(len(r), "folds, largest gap", (r.accuracy-r.stored).abs().max())
    else:
        main = main[(main.draw == 0) & (main.label_noise == .3) & (main.fold == 0)].set_index(["dataset", "model"]).params
        mine = mine[(mine.label_noise == .3) & (mine.fold == 0)].set_index(["dataset", "model"]).params
        rows = []
        for ds in ["australian", "breast", "heart", "horse-colic", "ionosphere", "mammographic", "monk-2", "pima", "wisconsin", "phoneme", "mushroom", "magic", "adult", "diabetes"]:
            X, y, _ = D.load(ds)
            tr, te = E.outer_splits(ds, y)[0]
            pre = D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
            A, seen = pre.transform(X.iloc[tr]), E.flip_labels(y[tr], .3, 42)
            for name in ["RVFL-ext", "RW-IFRVFL-ext", "IFRVFLC-ext", "NF-RVFL-ext", "edRVFL-ext", "edRVFL-FIS-K-ext", "WedRVFL", "IF-edRVFL-repro-ext", *MINE, "TabM"]:
                if name in MINE:
                    p = ast.literal_eval(mine[ds, name])
                elif (ds, name) in main.index:
                    p = ast.literal_eval(main[ds, name])
                else:  # TabM on the five earlier noise datasets: settings from the archive.
                    old = Z.archive("revision-results/all_folds.csv")
                    p = ast.literal_eval(old[(old.dataset == ds) & (old.model == name) & (old.label_noise == .3) & (old.fold == 0)].params.iloc[0])
                if "alpha" in p:
                    p = dict(p, alpha=.75)  # A trust of zero would leave nothing to compute.
                spent = []
                while len(spent) < 3 and not (spent and spent[0] > 5):
                    clear()
                    start = time.perf_counter()
                    M.build(name, **p).fit(A, seen)
                    spent.append(time.perf_counter()-start)
                rows.append(dict(dataset=ds, model=name, train_n=len(seen), features=A.shape[1], seconds=float(np.median(spent)), params=repr(p)))
                print(ds, name, round(rows[-1]["seconds"], 3), flush=True)
                pd.DataFrame(rows).to_csv(OUT/"time.csv", index=False)
