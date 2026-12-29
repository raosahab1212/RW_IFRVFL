"""Compares edrvfl.py with the authors' MATLAB code for edRVFL-FIS, run in GNU Octave.

Run in the experiment checkout, with this folder as CHECK:
    python CHECK/compare.py write; (cd CHECK && EDRVFL_FIS=... octave --no-gui run_case.m); python CHECK/compare.py compare
The files in shadow/ hand the random matrices and cluster centres of the Python version to the authors' code.
"""
import sys, os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np, scipy.io as io, datasets as D, evaluate as E, itertools
from edrvfl import EnsembleDeepRVFL
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "io", "")
os.makedirs(W, exist_ok=True)
def cases():
    for ds in ("heart", "ionosphere", "pima", "wisconsin", "monk-2"):
        X, y, _ = D.load(ds)
        for f in (0, 5):
            tr, te = E.outer_splits(ds, y)[f]; pre = D.make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
            P, T, t = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te]), E.flip_labels(y[tr], .3, 42+f)
            for fis, act, N, L, C, R in (("K","sigmoid",128,3,2.**-6,10), ("K","sigmoid",512,5,8.,20), ("C","sigmoid",256,7,2.**-12,5), ("C","sigmoid",128,3,2.**12,15),
                                         (None,"sigmoid",256,3,1.,0), (None,"relu",128,5,2.**-9,0), (None,"selu",512,3,2.**3,0)):
                yield ds, f, P, T, t, y[te], dict(fis=fis, activation=act, n_hidden=N, n_layers=L, C=C, n_rules=R or 15)
def model(P, t, p): return EnsembleDeepRVFL(random_state=42, **p).fit(P, t)
if __name__ == "__main__" and sys.argv[1] == "write":
    for i, (ds, f, P, T, t, yt, p) in enumerate(cases()):
        m = model(P, t, p); d = P.shape[1]; fis = p["fis"]
        out = dict(X=P, T=T, Y=np.eye(2)[t], YT=np.eye(2)[yt], N=float(p["n_hidden"]), L=float(p["n_layers"]), C=p["C"], act={"sigmoid":1.,"relu":2.,"selu":3.}[p["activation"]],
                   nt=0. if fis else 1., R=float(p["n_rules"] if fis else 0), clus={"K":1.,"C":2.,None:1.}[fis], Alpha=m.alpha_ if fis else np.zeros((d,0)), center=m.centers_ if fis else np.zeros((0,d)))
        for j, (w, b, _, _) in enumerate(m.layers_, 1): out[f"w{j}"], out[f"b{j}"] = w, b[None]
        io.savemat(W+f"in_{i:03d}.mat", out)
    print(i+1, "cases written")
elif __name__ == "__main__":
    nan, clean, worst, same, cells = [], 0, 0., 0, 0
    for i, (ds, f, P, T, t, yt, p) in enumerate(cases()):
        m = model(P, t, p); o = io.loadmat(W+f"out_{i:03d}.mat")
        dead = [int(((o[f"sigma{j}"] == 0)).sum()) for j in range(1, p["n_layers"]+1)]
        bad = sum(int(np.isnan(o[f"beta{j}"]).sum()) for j in range(1, p["n_layers"]+1))
        if bad or sum(dead):
            nan.append((i, ds, p["activation"], "dead units per layer", dead, "NaN weights", bad)); continue
        gap = max(float(np.abs(o[f"beta{j}"]-b).max()/np.abs(b).max()) for j, (_, _, _, b) in enumerate(m.layers_, 1)); assert np.isfinite(gap)
        v = m.layer_scores(T).argmax(2).T+1; same += int((v == o["test_votes"]).sum()); cells += v.size; worst = max(worst, gap); clean += 1
    print(clean, "cases without dead units: largest relative gap", worst, "| identical layer votes", same, "of", cells); [print(x) for x in nan]
