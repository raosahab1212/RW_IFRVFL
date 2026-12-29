"""Draws the figures of the paper. python make_figures.py OUTDIR"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from method import *
from review_results import NOISE, by_level, penalty_map

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent/"manuscript")
OUT.mkdir(parents=True, exist_ok=True)
INK, SOFT, GRID, GREY = "#191919", "#555555", "#dddddd", "#b9b9ae"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8.5,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.linewidth": .8, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "axes.unicode_minus": True})
ring = dict(markeredgecolor="white", markeredgewidth=1.2, zorder=4)
plus = lambda v, n=2: f"{v:+.{n}f}".replace("-", "\u2212")


def bare(ax, *keep):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def spread(place, gap):
    """Moves label positions apart until none overlap. Positions have to be sorted."""
    for _ in range(300):
        for i in range(len(place)-1):
            if place[i+1]-place[i] < gap:
                mid = (place[i]+place[i+1])/2
                place[i], place[i+1] = mid-gap/2, mid+gap/2
    return place


def penalty():
    """Accuracy of the single network for fixed penalty and trust. Nothing is tuned."""
    g = penalty_map()
    look = {0.: (INK, "D", "no weighting"), .5: ("#8cbcf2", "o", "\u03b1 = 0.5"), .75: (BLUE, "s", "\u03b1 = 0.75"), 1.: ("#123f73", "^", "\u03b1 = 1")}
    x = list(range(-4, 5))
    fig, axes = plt.subplots(1, 2, figsize=(7., 2.95), sharey=True)
    for ax, title, levels in zip(axes, ("Clean data", "30\u201340% label noise"), ([0.], HIGH)):
        ax.axvline(0, color=GREY, lw=1., dashes=(3, 2), zorder=1)
        ax.annotate("original range\nends here", (0, 64.6), (-4, 0), textcoords="offset points", ha="right", va="bottom", color=SOFT, fontsize=8)
        for a, (color, mark, name) in look.items():
            y = g.loc[levels, a].groupby("exponent").mean()[x]
            ax.plot(x, y, color=color, lw=1.7, marker=mark, ms=5, markeredgecolor="white", markeredgewidth=.7, zorder=4 if a == 0 else 3, label=name)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xticks(x, [f"$10^{{{e}}}$" if e else "1" for e in x])
        ax.set_xlabel("Ridge penalty \u03bb")
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_ylim(64., 86.)
    axes[0].set_yticks(range(65, 86, 5))
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, handletextpad=.5, columnspacing=1.8)
    fig.tight_layout(pad=.4, rect=(0, 0, 1, .93), w_pad=1.6)
    fig.savefig(OUT/"fig_penalty.pdf")
    plt.close(fig)


def noise():
    """Accuracy minus that of RVFL at every noise level."""
    show = [(E, "RW-IFRVFL-E", BLUE, "-", "o"), (EC, "RW-IFRVFL-EC", BLUE, "--", "o"), (RW, "RW-IFRVFL", INK, "-", "D"), ("TabM", "TabM", ORANGE, "-", "s"),
            ("RF", "Random forest", VIOLET, "-", "^"), ("edRVFL-ext", "edRVFL", AQUA, "-", "v"), ("CatBoost", "CatBoost", "#8d8d84", "-", "P")]
    fig, axes = plt.subplots(1, 2, figsize=(7., 3.05), sharey=True)
    x = np.array([0, 5, 10, 20, 30, 40])
    for ax, kind, title in zip(axes, ("label_noise", "feature_noise"), ("Label noise", "Feature noise")):
        means = pd.DataFrame({0: cells("benchmark").mean(), **{int(100*v): cells(kind, [v]).mean() for v in LEVELS}})
        ends = []
        for m, name, color, style, mark in show:
            y = (means.loc[m]-means.loc["RVFL-ext"])[x].to_numpy()
            hollow = style == "--"
            ax.plot(x, y, style, color=color, lw=1.6, marker=mark, ms=5, markeredgewidth=1. if hollow else .8, zorder=4 if m in (E, EC) else 3,
                    markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white", dashes=(4, 2) if hollow else (None, None))
            ends.append((y[-1], name))
        ends.sort()
        for (v, name), p in zip(ends, spread([e[0] for e in ends], .36)):
            ax.annotate(name, (40, v), (42.6, p), va="center", ha="left", fontsize=8, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=.6, shrinkA=0, shrinkB=3))
        ax.axhline(0, color=SOFT, lw=1.)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xticks(x, [f"{v}%" for v in x])
        ax.set_xlim(-1.5, 41)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_ylabel("Accuracy minus that of RVFL (points)")
    axes[0].set_ylim(-4.3, 2.35)
    axes[0].set_yticks(range(-4, 3), [plus(v, 0) if v else "0" for v in range(-4, 3)])
    fig.subplots_adjust(left=.068, right=.862, bottom=.085, top=.925, wspace=.42)
    fig.savefig(OUT/"fig_noise.pdf")
    plt.close(fig)


def forest():
    """RW-IFRVFL-E minus every baseline, with 95% bootstrap intervals over the datasets."""
    hi, cl = against(E, BASE, "high"), against(E, BASE, "clean")
    order = sorted(BASE, key=lambda m: hi[m]["diff"])
    fig, axes = plt.subplots(1, 2, figsize=(7., 4.3), sharey=True)
    for ax, q, title, lim in ((axes[0], hi, "30\u201340% label noise", (-3.4, 11.6)), (axes[1], cl, "Clean data", (-4.4, 9.4))):
        for i, m in enumerate(order):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#f6f6f3", zorder=0, lw=0)
            r = q[m]
            sure = r["holm"] < .05
            if r["diff"] > lim[1]:
                ax.annotate(f"{plus(r['diff'], 1)} \u2192", (lim[1]-.2, i), ha="right", va="center", fontsize=8, color=BLUE, weight="bold")
                continue
            ax.plot([max(r["low"], lim[0]), min(r["high"], lim[1])], [i, i], color=BLUE if r["diff"] > 0 else GREY, lw=1.5, solid_capstyle="round", zorder=3)
            ax.plot(r["diff"], i, "o", color=BLUE if r["diff"] > 0 else GREY, markerfacecolor=(BLUE if r["diff"] > 0 else GREY) if sure else "white", ms=5.5, markeredgewidth=1.3, zorder=4)
        ax.axvline(0, color=SOFT, lw=1., zorder=1)
        ax.set_xlim(*lim)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xticks([v for v in range(-4, 12, 2) if lim[0] <= v <= lim[1]], [plus(v, 0) if v else "0" for v in range(-4, 12, 2) if lim[0] <= v <= lim[1]])
        ax.set_xlabel("Accuracy of RW-IFRVFL-E minus baseline (points)")
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_yticks(range(len(order)), [NAME[m].replace("$k$", "k") for m in order], color=INK)
    axes[0].set_ylim(-.6, len(order)-.4)
    fig.tight_layout(pad=.4, w_pad=1.4)
    fig.savefig(OUT/"fig_forest.pdf")
    plt.close(fig)


def correction():
    """Share of wrong labels after correction, and share of justified corrections, by noise level."""
    m, _ = corrections()
    single = by_level("tuned")[0]
    x = [100*v for v in NOISE]
    fig, axes = plt.subplots(1, 2, figsize=(7., 2.95))
    look = [(single, "RW-IFRVFL", INK, "D"), (m.loc[E], "RW-IFRVFL-E", BLUE, "s"), (m.loc[EC], "RW-IFRVFL-EC", AQUA, "o")]
    for ax, col, title, gap in ((axes[0], "after", "Wrong labels after correction (%)", 3.2), (axes[1], "really_wrong", "Justified corrections (%)", 4.6)):
        ends = []
        if col == "after":
            ax.plot(x, x, color=GREY, lw=1.6, dashes=(4, 2), zorder=2)
            ends.append((40., "no correction"))
        for t, name, color, mark in look:
            u, y = (x, list(t[col])) if col == "after" else (x[1:], list(t[col])[1:])
            ax.plot(u, y, color=color, lw=1.7, marker=mark, ms=5, markeredgecolor="white", markeredgewidth=.7, zorder=3)
            ends.append((y[-1], name))
        ends.sort()
        for (v, name), q in zip(ends, spread([e[0] for e in ends], gap)):
            ax.annotate(name, (40, v), (42.2, q), va="center", ha="left", fontsize=8, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=.6, shrinkA=0, shrinkB=3))
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xticks(x, [f"{v:.0f}%" for v in x])
        ax.set_xlabel("Label noise")
        ax.set_xlim(-1.5, 41)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        bare(ax)
    axes[0].set_ylim(0, 42)
    axes[1].set_ylim(0, 84)
    fig.subplots_adjust(left=.045, right=.862, bottom=.145, top=.915, wspace=.52)
    fig.savefig(OUT/"fig_correction.pdf")
    plt.close(fig)


if __name__ == "__main__":
    noise()
    forest()
    correction()
    penalty()
