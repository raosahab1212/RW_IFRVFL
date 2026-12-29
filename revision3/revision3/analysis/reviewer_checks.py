"""Analyses that the reviewers of Revision 2 asked for. Run in the experiment checkout, next to all14.py.

Every fold uses the settings that the main run chose for it (main_run_folds.csv), so nothing is tuned again,
except in "ordinary". Clean data and five levels of label noise, first noise draw, 14 benchmarks.

  labels    The single RW-IFRVFL. Which labels it reverses, by class and by neighbourhood. The shares that the
            calculation of Section 5.3 predicts. The non-membership from given and from true labels.
            Also a map of the accuracy for fixed alpha and penalty, with L = 100, k = 9 and s = 1.5.
  ensemble  The same counts for Ens-RW-IFRVFL.
  seeds     Clean data with five seeds of the random weights, for the single, fuzzy and deep RVFL networks.
  ordinary  The signed score with g = 1. The hesitation is then zero and (mu, nu) = (1-nu, nu) is an ordinary
            fuzzy membership. Same 30 settings and same tuning as RW-IFRVFL. Clean data and 30-40% label noise.
  vary      The single RW-IFRVFL with one parameter changed at a time: k, spread scale and hidden neurons. Nothing is tuned:
            L = 100, penalty 0.1, k = 9, s = 1.5 and alpha = 0.75. Clean data and 30-40% label noise.
  time      Training time of the final fit. All methods one after the other on the same machine, one thread.
            Without the ensembles: their code searches the neighbours even when the weighting is off.

python reviewer_checks.py labels|ensemble|seeds|ordinary|vary|time main_run_folds.csv [DATASETS]
"""
import final14 as L  # Sets the thread limits and registers the earlier methods first.
import all14 as Z
import ensemble14 as A
import ast
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
import datasets as D
import evaluate as E
import focus_models as F
import models as M
import nfrvfl
import revision_models as RM
import rvfl_variants as V
import rw_ifrvfl as core
from edrvfl import EnsembleDeepRVFL

LEVELS = [0., .05, .1, .2, .3, .4]
TRUST = [0., .5, .55, .6, .65, .7, .75, .8, .85, .9, 1.]
PENALTY = [10.**e for e in range(-4, 6)]
OUT = Path("reviewer")
RUN = pd.read_csv(sys.argv[2])
RUN = RUN[(RUN.draw == 0) & RUN.experiment.isin(["benchmark", "label_noise"])]
STORED = {(r.dataset, r.model, r.label_noise, r.fold): (ast.literal_eval(r.params), r.accuracy) for r in RUN.itertuples()}


def split(ds, f):
    X, y, _ = D.load(ds)
    tr, te = E.outer_splits(ds, y)[f]
    pre = D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
    return pre.transform(X.iloc[tr]), y[tr], pre.transform(X.iloc[te]), y[te]


def evidence(X, t, idx, k, s, source):
    """g and nu of Eq. 2 for the labels t. The labels of the neighbours and the class centres come from source."""
    nu = (source[idx[:, :k]] != t[:, None]).mean(axis=1)
    centre = {c: X[source == c].mean(axis=0) for c in (-1., 1.)}
    dist = np.linalg.norm(X-np.where(t[:, None] > 0, centre[1.], centre[-1.]), axis=1)
    return np.exp(-dist**2/(2*(s*dist.mean())**2)), nu


def score(g, nu, alpha):
    return (1-alpha)+alpha*((1-nu)*g-nu)


def counts(changed, wrong, truth, own):
    """Right and wrong labels, and how many of them are reversed: by true class and by true neighbourhood."""
    parts = {"minority": truth == 1, "majority": truth == 0, "inside": own == 0, "near": (own > 0) & (own < .5), "among": own > .5}
    out = {}
    for name, part in parts.items():
        out |= {f"right_{name}": (part & ~wrong).sum(), f"damaged_{name}": (part & ~wrong & changed).sum(),
                f"wrong_{name}": (part & wrong).sum(), f"repaired_{name}": (part & wrong & changed).sum()}
    return {k: int(v) for k, v in out.items()}


def predicted(g, wrong, k, alpha, eta, inside):
    """Labels reversed if every neighbour belonged to the true class of the sample and labels were wrong at rate eta.
    limit: nu replaced by its mean, as in the text. count: nu with the binomial spread of k neighbours.
    Summed over all samples and over those inside their class, for which the assumption holds in the data."""
    limit = count = np.zeros(len(g))
    if alpha > .5:
        m = (1-alpha)/alpha
        bar = (m+g)/(1+g)  # The label is reversed if and only if nu exceeds this value.
        q = np.floor(bar*k+1e-9)
        limit = np.where(wrong, 1-eta > bar, eta > bar)
        count = np.where(wrong, binom.cdf(k-q-1, k, eta), binom.sf(q, k, eta))
    return {f"{'repaired' if w else 'damaged'}_{name}{tag}": float(v[part & (wrong == w)].sum()) for w in (True, False)
            for name, v in (("limit", limit), ("count", count)) for tag, part in (("", True), ("_inside", inside))}


def labels(ds, f):
    A_, truth, B, yte = split(ds, f)
    rows, near, grid = [], [], []
    core.clear_cache()
    probe = core.RWIFRVFL(n_hidden=100, random_state=42)
    X, H, _ = probe._setup(A_, truth)
    Hte = probe._augment(probe.scaler_.transform(B))
    idx = core.neighbours(X, 50)
    own = (truth[idx[:, :9]] != truth[:, None]).mean(axis=1)
    for ln in LEVELS:
        seen = E.flip_labels(truth, ln, 42+f)
        wrong, t, true = seen != truth, 2.*seen-1, 2.*truth-1
        head = dict(dataset=ds, fold=f, label_noise=ln)
        p, stored = STORED[ds, "RW-IFRVFL-ext", ln, f]
        for rule, alpha, source in (("tuned", p["alpha"], t), ("fixed", .75, t), ("true evidence", .75, true), ("off", 0., t)):
            m = core.RWIFRVFL(random_state=42, **dict(p, alpha=alpha))
            g, nu = evidence(X, t, idx, p["k"], p["sigma_scale"], source)
            s = score(g, nu, alpha)
            m._setup(A_, seen)
            m._solve(m._augment(X), np.abs(s), np.where(s < 0, -t, t))
            pred = m.predict(B)
            if rule == "tuned":  # Must be the network of the main run.
                check = core.RWIFRVFL(random_state=42, **p).fit(A_, seen)
                assert np.allclose(check.weights_, m.weights_, atol=1e-12) and (check.targets_ == m.targets_).all()
            rows.append(dict(head, rule=rule, alpha=alpha, k=p["k"], n=len(t), accuracy=accuracy_score(yte, pred), stored=stored,
                             recall_minority=recall_score(yte, pred, pos_label=1), recall_majority=recall_score(yte, pred, pos_label=0),
                             **counts(s < 0, wrong, truth, own), **predicted(g, wrong, p["k"], alpha, wrong.mean(), own == 0),
                             **{f"{a}_{c}": float(v[~wrong & (truth == i)].sum()) for a, v in (("g", g), ("nu", nu)) for i, c in ((1, "minority"), (0, "majority"))}))
        for k in (3, 9, 25, 50) if ln else ():
            given, clean = ((v[idx[:, :k]] != t[:, None]).mean(axis=1) for v in (t, true))
            near.append(dict(head, k=k, mostly_wrong=(wrong[idx[:, :k]].mean(axis=1) > .5)[wrong].mean(), agree=(given < .5)[wrong].mean(),
                             agree_clean=(clean < .5)[wrong].mean(), nu_wrong_given=given[wrong].mean(), nu_wrong_true=clean[wrong].mean(),
                             nu_right_given=given[~wrong].mean(), nu_right_true=clean[~wrong].mean(),
                             auc_given=roc_auc_score(wrong, given), auc_true=roc_auc_score(wrong, clean)))
        g, nu = evidence(X, t, idx, 9, 1.5, t)
        for alpha in TRUST:
            s = score(g, nu, alpha)
            w = np.abs(s)
            e, Q = np.linalg.eigh(H.T@(H*w[:, None]))
            b = Q.T@(H.T@(w*np.where(s < 0, -t, t)))
            hit = ((Hte@(Q@(b[:, None]/(e[:, None]+np.array(PENALTY))))) >= 0) == (yte == 1)[:, None]
            grid += [dict(head, alpha=alpha, penalty=v, accuracy=a) for v, a in zip(PENALTY, hit.mean(axis=0))]
    return dict(labels=rows, neighbours=near, grid=grid)


VARY = dict(k=(3, 5, 9, 15, 25, 50), sigma_scale=(.25, .5, 1., 1.5, 2., 4.), n_hidden=(50, 100, 150, 200, 300))


def vary(ds, f):
    A_, truth, B, yte = split(ds, f)
    core.clear_cache()
    base = dict(k=9, sigma_scale=1.5, n_hidden=100)
    todo = [dict(base, **{name: v}) for name, values in VARY.items() for v in values if v != base[name]]+[base]
    rows, layers = [], {}
    for L_ in VARY["n_hidden"]:
        probe = core.RWIFRVFL(n_hidden=L_, random_state=42)
        X, H, _ = probe._setup(A_, truth)
        layers[L_] = H, probe._augment(probe.scaler_.transform(B))
    idx = core.neighbours(X, 50)
    for ln in (0., .3, .4):
        t = 2.*E.flip_labels(truth, ln, 42+f)-1
        for c in todo:
            g, nu = evidence(X, t, idx, c["k"], c["sigma_scale"], t)
            s, (H, Hte) = score(g, nu, .75), layers[c["n_hidden"]]
            w = np.abs(s)
            b = np.linalg.solve(H.T@(H*w[:, None])+.1*np.eye(H.shape[1]), H.T@(w*np.where(s < 0, -t, t)))
            rows.append(dict(dataset=ds, fold=f, label_noise=ln, **c, accuracy=float(((Hte@b >= 0) == (yte == 1)).mean())))
    return dict(vary=rows)


def ensemble(ds, f, ln):
    """Members reverse labels only for alpha > 1/2, so the other folds need no refit."""
    p, stored = STORED[ds, "Ens-RW", ln, f]
    out = dict(dataset=ds, fold=f, label_noise=ln, alpha=p["alpha"], stored=stored)
    if p["alpha"] <= .5:
        return dict(ensemble=[out])
    A_, truth, B, yte = split(ds, f)
    seen = E.flip_labels(truth, ln, 42+f)
    wrong = seen != truth
    m = F.GatedEnsemble(random_state=42, **p).fit(A_, seen)
    own = np.zeros(len(truth))
    total = pd.DataFrame([counts(c, wrong[r], truth[r], own[r]) for r, _, c in m.events_]).sum()
    return dict(ensemble=[dict(out, accuracy=accuracy_score(yte, m.predict(B)), **total.to_dict())])


FAMILY = {"RVFL-ext": lambda s, p: V.FuzzyRVFL(variant="rvfl", random_state=s, **p),
          "RW-IFRVFL-ext": lambda s, p: core.RWIFRVFL(random_state=s, **p),
          "IFRVFLC-ext": lambda s, p: V.FuzzyRVFL(variant="ifrvflc", random_state=s, **p),
          "NF-RVFL-ext": lambda s, p: nfrvfl.NeuroFuzzyRVFLClassifier(random_state=s, **p),
          "edRVFL-ext": lambda s, p: EnsembleDeepRVFL(random_state=s, **p),
          "edRVFL-FIS-K-ext": lambda s, p: EnsembleDeepRVFL(fis="K", random_state=s, **p),
          "edRVFL-FIS-C-ext": lambda s, p: EnsembleDeepRVFL(fis="C", random_state=s, **p),
          "WedRVFL": lambda s, p: A.WedRVFL(random_state=s, **p),
          "IF-edRVFL-repro-ext": lambda s, p: RM.IFDeep(random_state=s, **p)}


def once(f):
    """The kernel evidence does not depend on the random weights, so one calculation serves all seeds."""
    memory = {}
    def g(X, y, *args):
        key = (X.shape, float(X.sum()), args)
        if key not in memory:
            memory.clear()
            memory[key] = f(X, y, *args)
        return memory[key]
    return g


def seeds(ds, f, name):
    V._mishra_if, RM.kernel_score = once(V._mishra_if), once(RM.kernel_score)
    A_, y, B, yte = split(ds, f)
    p, stored = STORED[ds, name, 0., f]
    core.clear_cache()
    rows = []
    for r in range(5):
        m = FAMILY[name](42+1000*r, p).fit(A_, y)
        rows.append(dict(dataset=ds, model=name, fold=f, seed=42+1000*r, stored=stored, **E.metrics(yte, m.predict(B), E.scores_of(m, B))))
    return dict(seeds=rows)


KEPT = {}  # Neighbours of the last large training part. They do not depend on the labels.


class Ordinary(core.RWIFRVFL):
    def fit(self, X, y):
        X, H, t = self._setup(X, y)
        key = (X.shape, float(X.sum()))
        idx = KEPT[key] if key in KEPT else core.neighbours(X, 50)
        if len(t) > 5000 and key not in KEPT:
            KEPT.clear()
            KEPT[key] = idx
        nu = (t[idx[:, :self.k]] != t[:, None]).mean(axis=1)
        s = score(1., nu, self.alpha)
        self._solve(H, np.abs(s), np.where(s < 0, -t, t))
        return self


M.REGISTRY["ordinary"] = (lambda **p: Ordinary(random_state=42, **p), {})
M.PHASE1_MODELS.append("ordinary")
_configs = M.configs
M.configs = lambda name, n=30, seed=42: _configs("RW-IFRVFL-ext" if name == "ordinary" else name, n, seed)


def ordinary(ds, f):
    X, y, _ = D.load(ds)
    return dict(ordinary=sum([E.run_outer("ordinary", X, y, ds, label_noise=ln, folds=[f]) for ln in (0., .3, .4)], []))


def timing(data):
    """30% label noise, first fold, stored settings. Median of three fits, or one fit where it takes over ten seconds."""
    rows = []
    for ds in data:
        A_, truth, B, _ = split(ds, 0)
        seen = E.flip_labels(truth, .3, 42)
        for name, build in FAMILY.items():
            p, _ = STORED[ds, name, .3, 0]
            if name == "RW-IFRVFL-ext":
                p = dict(p, alpha=.75)  # Without a trust above zero there would be nothing to compute.
            spent = []
            while len(spent) < 3 and not (spent and spent[0] > 10):
                core.clear_cache()
                V._D2_CACHE.clear()
                start = time.perf_counter()
                build(42, p).fit(A_, seen)
                spent.append(time.perf_counter()-start)
            rows.append(dict(dataset=ds, model=name, train_n=len(seen), features=A_.shape[1], seconds=float(np.median(spent)), params=repr(p)))
            print(ds, name, round(rows[-1]["seconds"], 3), flush=True)
            pd.DataFrame(rows).to_csv(OUT/"time.csv", index=False)


JOBS = {"labels": (labels, lambda d: [(d, f) for f in range(10)]),
        "ensemble": (ensemble, lambda d: [(d, f, ln) for f in range(10) for ln in LEVELS]),
        "seeds": (seeds, lambda d: [(d, f, m) for f in range(10) for m in FAMILY]),
        "ordinary": (ordinary, lambda d: [(d, f) for f in range(10)]),
        "vary": (vary, lambda d: [(d, f) for f in range(10)])}
SIZE = ["diabetes", "adult", "magic", "mushroom", "phoneme"]


def work(job, t):
    start = time.perf_counter()
    out = JOBS[job][0](*t)
    print(*t, round(time.perf_counter()-start, 1), "s", flush=True)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    job, data = sys.argv[1], sys.argv[3].split(",") if len(sys.argv) > 3 else D.BENCHMARK
    if job == "time":
        sys.exit(timing(data))
    todo = sorted(sum(map(JOBS[job][1], data), []), key=lambda t: SIZE.index(t[0]) if t[0] in SIZE else 9)
    kept = {}
    with ProcessPoolExecutor(4) as pool:
        for n, j in enumerate(as_completed([pool.submit(work, job, t) for t in todo]), 1):
            if j.exception():
                pool.shutdown(cancel_futures=True)
                raise j.exception()
            for name, rows in j.result().items():
                kept.setdefault(name, []).extend(rows)
                if n % 10 == 0 or n == len(todo):  # Keep what is done.
                    pd.DataFrame(kept[name]).to_csv(OUT/f"{name}.csv", index=False)
    if "grid" in kept:  # The paper only needs the ten-fold means.
        g = pd.DataFrame(kept["grid"]).assign(exponent=lambda d: np.log10(d.penalty).round().astype(int))
        (100*g.groupby(["label_noise", "alpha", "exponent", "dataset"]).accuracy.mean()).round(6).to_csv(OUT/"grid_by_dataset.csv")
    if "vary" in kept:
        v = pd.DataFrame(kept["vary"]).groupby(["label_noise", *VARY, "dataset"]).accuracy
        assert (v.size() == 10).all()
        (100*v.mean()).round(6).to_csv(OUT/"vary_by_dataset.csv")
    print("finished", job, {k: len(v) for k, v in kept.items()})
