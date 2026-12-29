"""Draws the statistical figures of the paper. python make_figures_stats.py OUTDIR"""
from make_figures import *
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import studentized_range
from review_results import DEFAULT, score_parts, varied

plain = lambda m: NAME[m].replace("$k$", "k")


def rank_diagram():
    """Average ranks of the 24 methods with the critical difference of the Nemenyi test."""
    k, n = len(ALL), 14
    cd = studentized_range.ppf(.95, k, np.inf)/np.sqrt(2)*np.sqrt(k*(k+1)/(6*n))
    fig, axes = plt.subplots(2, 1, figsize=(7., 5.5))
    for ax, c, title in zip(axes, ("clean", "high"), ("Clean data", "30\u201340% label noise")):
        r = ranks(table(c)).sort_values()
        lo, hi = 4, 24
        ax.set_xlim(lo-6.4, hi+5.6)
        ax.set_ylim(-14.4, 3.9)
        ax.plot([lo, hi], [0, 0], color=SOFT, lw=1.)
        for v in range(lo, hi+1, 2):
            ax.plot([v, v], [0, .35], color=SOFT, lw=.8)
            ax.text(v, .6, str(v), ha="center", va="bottom", fontsize=8, color=SOFT)
        half = k//2
        for i, (m, v) in enumerate(r.items()):
            left = i < half
            y = -2.9-(i if left else k-1-i)*.95
            x = lo-.5 if left else hi+.5
            own = m in (E, EC, RW)
            ax.plot([v, v, x], [0, y, y], color=BLUE if own else GREY, lw=1.3 if own else .7, zorder=3 if own else 2)
            ax.text(x+(-.15 if left else .15), y, f"{plain(m)}  {v:.1f}" if left else f"{v:.1f}  {plain(m)}", ha="right" if left else "left", va="center", fontsize=8, weight="bold" if own else "normal")
        # Bars join methods whose ranks differ by less than the critical difference.
        v, groups = r.to_numpy(), []
        for i in range(k):
            j = max(q for q in range(i, k) if v[q]-v[i] < cd)
            if j > i and (not groups or j > groups[-1][1]):
                groups.append((i, j))
        for q, (i, j) in enumerate(groups):
            y = -.45-q*2./max(len(groups)-1, 1)
            ax.plot([v[i]-.08, v[j]+.08], [y, y], color=INK, lw=2.2, solid_capstyle="butt", zorder=5)
        ax.plot([lo, lo+cd], [2.9, 2.9], color=INK, lw=1.4)
        for q in (lo, lo+cd):
            ax.plot([q, q], [2.65, 3.15], color=INK, lw=1.4)
        ax.text(lo+cd+.3, 2.9, f"critical difference {cd:.1f}", va="center", fontsize=8)
        ax.text(lo-6.4, 2.9, title, fontsize=9, weight="bold", va="center")
        ax.axis("off")
    fig.tight_layout(pad=.3, h_pad=.6)
    fig.savefig(OUT/"fig_ranks.pdf")
    plt.close(fig)
    return cd


def heatmap():
    """RW-IFRVFL-E minus every baseline on every dataset at 30-40% label noise."""
    t = table("high")
    d = pd.DataFrame({m: t[E]-t[m] for m in BASE}).loc[ORDER]
    order = d.mean().sort_values().index
    d = d[order].T
    cmap = LinearSegmentedColormap.from_list("d", ["#c4470b", "#f7b08c", "#f1f1ee", "#93bff0", "#1257ab"])
    fig, ax = plt.subplots(figsize=(7., 5.))
    ax.imshow(d.clip(-10, 10), cmap=cmap, vmin=-10, vmax=10, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iat[i, j]
            ax.text(j, i, plus(v, 1) if abs(v) >= .05 else "0.0", ha="center", va="center", fontsize=6.8, color="white" if abs(v) > 7.5 else INK)
    ax.set_xticks(range(14), [TITLE[x] for x in d.columns], rotation=40, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(d)), [plain(m) for m in d.index], color=INK)
    ax.set_xticks(np.arange(-.5, 14), minor=True)
    ax.set_yticks(np.arange(-.5, len(d)), minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.tick_params(which="minor", length=0)
    bare(ax)
    fig.tight_layout(pad=.4)
    fig.savefig(OUT/"fig_heatmap.pdf")
    plt.close(fig)


def by_dataset():
    """Justified and damaged labels on every dataset, without and with the consensus check."""
    _, r = corrections()
    h = r.loc[(slice(None), HIGH), :].groupby(level=[0, 2]).mean()
    order = h.loc[EC].precision.sort_values(na_position="first").index
    fig, axes = plt.subplots(1, 2, figsize=(7., 3.3), sharey=True)
    for ax, col, title in zip(axes, ("precision", "damaged"), ("Justified corrections (%)", "Damaged right labels (%)")):
        for i, x in enumerate(order):
            a, b = h.loc[(E, x), col], h.loc[(EC, x), col]
            if pd.notna(a) and pd.notna(b):
                ax.plot([a, b], [i, i], color=GREY, lw=2., zorder=2, solid_capstyle="round")
            for v, color, mark, name in ((a, BLUE, "s", "RW-IFRVFL-E"), (b, AQUA, "o", "RW-IFRVFL-EC")):
                ax.plot(v, i, mark, color=color, ms=6, label=name if i == 5 else None, **ring)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_yticks(range(14), [TITLE[x] for x in order], color=INK)
    axes[0].set_xlim(0, 104)
    axes[1].set_xlim(left=-1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(pad=.4, rect=(0, 0, 1, .93), w_pad=1.6)
    fig.savefig(OUT/"fig_by_dataset.pdf")
    plt.close(fig)
    return h


def ablation():
    """Mean differences of Tables 8 and 9 with their bootstrap intervals."""
    t, _ = score_parts()
    single = [("Label correction", pair(t, RW, "RW-keep-target-ext")), ("Factor 1 \u2212 \u03bd in the membership", pair(t, RW, "RW-unscaled-ext")), ("Similarity to the centroid", pair(t, RW, "ordinary")), ("All evidence", pair(t, RW, "RVFL-ext"))]
    many = [("Averaging ten networks", pair(draws, "Ens-RVFL", "RVFL-ext")), ("Weights", pair(draws, "Ens-RW-keep", "Ens-RVFL")), ("Label correction", pair(draws, "Ens-RW", "Ens-RW-keep")), ("All evidence", pair(draws, "Ens-RW", "Ens-RVFL"))]
    fig, axes = plt.subplots(1, 2, figsize=(7., 1.95), sharex=True)
    for ax, rows, title in ((axes[0], single, "Single network"), (axes[1], many, "Ensemble")):
        for i, (name, q) in enumerate(rows[::-1]):
            clear = q["low"] > 0 or q["high"] < 0
            ax.plot([q["low"], q["high"]], [i, i], color=BLUE, lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot(q["diff"], i, "o", color=BLUE, markerfacecolor=BLUE if clear else "white", ms=6, markeredgewidth=1.4, zorder=4)
        ax.axvline(0, color=SOFT, lw=1.)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], color=INK)
        ax.set_ylim(-.6, len(rows)-.4)
        ax.set_xlim(-1.7, 1.9)
        ax.set_xticks([-1, 0, 1], [plus(-1, 0), "0", "+1"])
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xlabel("Change in accuracy (points)")
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    fig.tight_layout(pad=.4, w_pad=1.2)
    fig.savefig(OUT/"fig_ablation.pdf")
    plt.close(fig)


def sensitivity():
    """One parameter of the single network changed at a time."""
    names = {"k": "Neighbours k", "sigma_scale": "Spread scale s", "n_hidden": "Hidden neurons L"}
    fig, axes = plt.subplots(1, 3, figsize=(7., 2.4), sharey=True)
    for ax, (key, t) in zip(axes, varied().items()):
        x = range(len(t))
        for col, color, mark, name in (("clean", INK, "D", "Clean data"), ("high", BLUE, "o", "30\u201340% label noise")):
            ax.plot(x, t[col], color=color, lw=1.7, marker=mark, ms=5.5, label=name, markeredgecolor="white", markeredgewidth=.8, zorder=3)
            i = list(t.index).index(DEFAULT[key])
            ax.plot(i, t[col].iloc[i], "o", ms=11, markerfacecolor="none", markeredgecolor=color, markeredgewidth=1., zorder=4)
        ax.set_xticks(x, [f"{v:g}" for v in t.index])
        ax.set_xlabel(names[key])
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(pad=.4, rect=(0, 0, 1, .92), w_pad=1.2)
    fig.savefig(OUT/"fig_sensitivity.pdf")
    plt.close(fig)


def training_time():
    """Training time against the number of samples, both on a logarithmic scale."""
    s = pd.read_csv(RES/"ensemble_time.csv").pivot(index="model", columns="dataset", values="seconds").rename({"Refined-alpha-Ensemble-RWIFRVFL": E})
    size = pd.read_csv(RES/"datasets.csv").set_index("dataset").n
    order = [d for d in size.sort_values().index if d in s]
    look = [(E, BLUE, "s"), ("TabM", ORANGE, "^"), ("IFRVFLC-ext", AQUA, "v"), (RW, INK, "D"), ("RVFL-ext", "#8d8d84", "o")]
    fig, ax = plt.subplots(figsize=(5.4, 3.))
    ends = []
    for m, color, mark in look:
        ax.plot(size[order], s.loc[m, order], color=color, lw=1.4, marker=mark, ms=5.5, markeredgecolor="white", markeredgewidth=.8, zorder=3)
        ends.append((np.log10(s.loc[m, order[-1]]), plain(m)))
    ends.sort()
    for (v, name), p in zip(ends, spread([e[0] for e in ends], .34)):
        ax.annotate(name, (size[order[-1]], 10**v), (size[order[-1]]*1.35, 10**p), va="center", fontsize=8, annotation_clip=False, arrowprops=dict(arrowstyle="-", color=GREY, lw=.6, shrinkA=0, shrinkB=3))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([300, 1000, 3000, 10000, 30000], ["300", "1,000", "3,000", "10,000", "30,000"])
    ax.set_yticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Samples in the dataset")
    ax.set_ylabel("Training time (s)")
    ax.grid(color=GRID, lw=.6)
    ax.set_axisbelow(True)
    bare(ax)
    fig.tight_layout(pad=.4, rect=(0, 0, .84, 1))
    fig.savefig(OUT/"fig_time.pdf")
    plt.close(fig)


def predicted():
    """Calculated and observed effect of the correction for alpha = 0.75."""
    f = by_level("fixed")[0].loc[LEVELS]
    x = [100*v for v in LEVELS]
    fig, axes = plt.subplots(1, 2, figsize=(7., 2.6))
    for ax, k, title in zip(axes, ("repaired", "damaged"), ("Repaired wrong labels (%)", "Damaged right labels (%)")):
        for tag, color, mark, name in (("_inside", BLUE, "o", "Observed inside their class"), ("", ORANGE, "s", "Observed, all samples")):
            ax.plot(x, f[k+tag], color=color, lw=1.7, marker=mark, ms=5.5, markeredgecolor="white", markeredgewidth=.8, label=name, zorder=3)
        ax.plot(x, f["expected_"+k+"_inside"], color=INK, lw=1.2, dashes=(4, 2), label="Calculated", zorder=4)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xticks(x, [f"{v:.0f}%" for v in x])
        ax.set_xlabel("Label noise")
        ax.set_ylim(0, 105 if k == "repaired" else 26)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=8, columnspacing=1.2, handletextpad=.5)
    fig.tight_layout(pad=.4, rect=(0, 0, 1, .92), w_pad=1.6)
    fig.savefig(OUT/"fig_predicted.pdf")
    plt.close(fig)


if __name__ == "__main__":
    print("critical difference", round(rank_diagram(), 2))
    heatmap()
    h = by_dataset()
    ablation()
    sensitivity()
    training_time()
    predicted()
    if "-v" in sys.argv:
        print(h.unstack(0)[["precision", "damaged"]].round(1).to_string())
        for c in ("clean", "high"):
            print(c, ranks(table(c)).sort_values().round(2).to_dict())
