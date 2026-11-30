"""Figures for Section 5. Plain matplotlib, readable in black and white.

    .venv/bin/python scripts/make_figures.py            # all figures
    .venv/bin/python scripts/make_figures.py --only 2 5

Reads the committed tables in results/ (and, for the scatter figures, the
readout tables in data/readout/). Writes PNGs to figures/.

Positions are in the simulation's length unit and time in its time unit, with
GM = 1, so accelerations are in length / time^2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from xai_orbits import readout, symreg
from xai_orbits.constants import DATA_DIR, FIGURES_DIR, RESULTS_DIR

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "0.88", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})
ACC_UNIT = "length / time$^2$"
SETS = ["in_range_test", "ood_wide", "ood_tight", "ood_ecc"]
SET_LABEL = {"in_range_test": "in range", "ood_wide": "OOD wide", "ood_tight": "OOD tight", "ood_ecc": "OOD eccentric"}
CTX_LABEL = {2: "2-step model", 100: "100-step model"}


def table(subject: str, dataset: str) -> pd.DataFrame:
    return readout.load_table(symreg.subject_table_path(subject, dataset, DATA_DIR))


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)
    print("wrote", FIGURES_DIR / name)


# ---------------------------------------------------------------------------
def fig1_probes() -> None:
    """Held-out probe R^2 by target and model, with randomized-weights bars and controls."""
    best = pd.read_csv(RESULTS_DIR / "probes" / "best_layer.csv")
    best = best[(best.pool == "in_range_test") & best.primary]
    targets = ["Fx", "Fy", "Fmag", "a", "e", "LRL_x", "LRL_y"]
    labels = ["$F_x$", "$F_y$", "$|F|$", "$a$", "$e$", "$A_x$", "$A_y$"]
    groups = [("trained", 2, "0.15", None, "2-step, trained"), ("trained", 100, "0.6", None, "100-step, trained"),
              ("random", 2, "white", "////", "2-step, random weights"),
              ("random", 100, "white", "....", "100-step, random weights")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    width = 0.2
    for g, (kind, ctx, face, hatch, label) in enumerate(groups):
        sub = best[(best.kind == kind) & (best.context == ctx)]
        stats = sub.groupby("target")["r2_heldout"].agg(["mean", "min", "max"]).reindex(targets)
        x = np.arange(len(targets)) + (g - 1.5) * width
        mean = stats["mean"].clip(lower=-0.05)
        ax.bar(x, mean, width * 0.92, color=face, edgecolor="black", linewidth=0.7, hatch=hatch, label=label)
        ax.vlines(x, stats["min"].clip(lower=-0.05), stats["max"].clip(lower=-0.05), color="black", linewidth=1)
    ax.axhline(0.99, color="black", linestyle="--", linewidth=0.8)
    ax.text(len(targets) - 0.45, 0.995, "0.99", va="bottom", ha="right", fontsize=8)
    ax.axvline(2.5, color="0.5", linewidth=0.6)
    ax.text(1.0, 1.09, "Newton targets", ha="center", fontsize=9)
    ax.text(4.5, 1.09, "Kepler targets", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(targets)), labels)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("held-out $R^2$ at the chosen site (unitless)")
    ax.set_title("(a) Last-token probes: mean of 3 seeds, whiskers = min to max", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, columnspacing=1.2,
              handlelength=1.6)

    controls = [("r2_heldout", "true\n$1/r^2$"), ("r2_wrong_law_1_over_r", "wrong\n$1/r$"),
                ("r2_wrong_law_1_over_r3", "wrong\n$1/r^3$"), ("r2_smooth_function", "smooth\nfunction"),
                ("r2_shuffled_labels", "shuffled\nlabels")]
    force = best[(best.kind == "trained") & best.target.isin(["Fx", "Fy"])]
    for g, (ctx, face) in enumerate(((2, "0.15"), (100, "0.6"))):
        sub = force[force.context == ctx]
        means = [sub[c].mean() for c, _ in controls]
        lo = [sub.groupby("seed")[c].mean().min() for c, _ in controls]
        hi = [sub.groupby("seed")[c].mean().max() for c, _ in controls]
        x = np.arange(len(controls)) + (g - 0.5) * 0.36
        bx.bar(x, np.clip(means, -0.05, None), 0.33, color=face, edgecolor="black", linewidth=0.7,
               label=CTX_LABEL[ctx])
        bx.vlines(x, np.clip(lo, -0.05, None), np.clip(hi, -0.05, None), color="black", linewidth=1)
    bx.axhline(0.99, color="black", linestyle="--", linewidth=0.8)
    bx.set_xticks(np.arange(len(controls)), [lab for _, lab in controls])
    bx.set_ylim(-0.05, 1.15)
    bx.set_ylabel("held-out $R^2$, mean of $F_x$ and $F_y$ (unitless)")
    bx.set_title("(b) Force probe against its controls, same site", loc="left")
    bx.set_xlabel("force law of the probe target, or control")
    bx.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False)
    save(fig, "fig1_probe_r2.png")


# ---------------------------------------------------------------------------
def fig2_scatter() -> None:
    """Implied acceleration against the true orbit's finite-difference acceleration, in range."""
    truth = table("truth", "in_range_test")
    rows = symreg.build_samples(truth).grade
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharex=True, sharey=True)
    sc = None
    for i, ctx in enumerate((2, 100)):
        for j, seed in enumerate((1, 2, 3)):
            ax = axes[i, j]
            sub = table(f"ctx{ctx}_seed{seed}", "in_range_test").iloc[rows]
            hat = np.linalg.norm(readout.vec(sub, "hat"), axis=1)
            fd = np.linalg.norm(readout.vec(sub, "fd"), axis=1)
            sc = ax.scatter(fd, hat, c=sub["r"], cmap="viridis", norm=matplotlib.colors.LogNorm(0.12, 3.5),
                            s=4, linewidths=0, rasterized=True)
            lim = (0.03, 200)
            ax.plot(lim, lim, color="black", linewidth=0.8, linestyle="--")
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.set_xlim(lim), ax.set_ylim(lim)
            r2 = readout.pooled_r2(readout.vec(sub, "hat"), readout.vec(sub, "fd"))
            ax.set_title(f"{CTX_LABEL[ctx]}, seed {seed}", loc="left")
            ax.text(0.04, 0.93, f"pooled $R^2$ = {r2:.3f}", transform=ax.transAxes, va="top", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"$|\\hat a|$ implied by the model ({ACC_UNIT})")
    axes[1, 1].set_xlabel(f"$|a_{{FD}}|$, finite-difference acceleration of the true orbit ({ACC_UNIT})")
    cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("radius $r$ (length units); dark = close to the sun")
    fig.suptitle("Implied vs. true finite-difference acceleration, in-range grading sample (t $\\geq$ 20); "
                 "dashed line = perfect predictor", x=0.44, y=0.95, fontsize=10)
    save(fig, "fig2_ahat_vs_afd.png")


# ---------------------------------------------------------------------------
def fig3_loglog() -> None:
    """log |a_hat| against log r with fitted slopes, in range and out of range (seed-1 models)."""
    quick = pd.read_csv(RESULTS_DIR / "readout" / "quick_checks.csv")
    quick = quick[quick.rows == "grade"].set_index(["subject", "dataset"])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey="row")
    for j, dataset in enumerate(SETS):
        truth = table("truth", dataset)
        rows = symreg.build_samples(truth).grade
        r_line = np.geomspace(truth["r"].iloc[rows].min(), truth["r"].iloc[rows].max(), 50)
        for i, ctx in enumerate((2, 100)):
            ax = axes[i, j]
            subject = f"ctx{ctx}_seed1"
            sub = table(subject, dataset).iloc[rows]
            ax.scatter(sub["r"], np.linalg.norm(readout.vec(sub, "hat"), axis=1), s=3, color="0.6",
                       linewidths=0, rasterized=True, label="$|\\hat a|$ (model)")
            q, qt = quick.loc[(subject, dataset)], quick.loc[("truth", dataset)]
            ax.plot(r_line, q["loglog_k"] * r_line ** q["loglog_slope"], color="black", linewidth=1.6,
                    label=f"fit to model: slope {q['loglog_slope']:.2f}")
            ax.plot(r_line, qt["loglog_k"] * r_line ** qt["loglog_slope"], color="black", linewidth=1.1,
                    linestyle="--", label=f"fit to $|a_{{FD}}|$: slope {qt['loglog_slope']:.2f}")
            ax.plot(r_line, r_line ** -2.0, color="black", linewidth=0.9, linestyle=":", label="$1/r^2$")
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{CTX_LABEL[ctx]} (seed 1), {SET_LABEL[dataset]}", loc="left", fontsize=9)
            ax.legend(loc="lower left" if dataset != "ood_wide" else "upper left", fontsize=7, framealpha=0.9)
            if i == 1:
                ax.set_xlabel("radius $r$ (length units)")
            if j == 0:
                ax.set_ylabel(f"acceleration magnitude ({ACC_UNIT})")
    save(fig, "fig3_loglog_slopes.png")


# ---------------------------------------------------------------------------
def fig4_grid() -> None:
    """Learned / faithful / correct per model and data set, without and with the 5% fallback."""
    v = pd.read_csv(RESULTS_DIR / "symreg" / "verdicts.csv")
    v = v[(v.source == "in_range:A:weighted") & v.kind.isin(["trained", "truth", "noise_free"])]
    subjects = ["truth"] + [f"ctx{c}_seed{s}" for c in (2, 100) for s in (1, 2, 3)]
    row_labels = ["truth control"] + [f"{'2-step' if c == 2 else '100-step'}, seed {s}"
                                      for c in (2, 100) for s in (1, 2, 3)]
    if (v.kind == "noise_free").any():  # exploratory models, added after results
        subjects += [f"ctx2_seed{s}_nf" for s in (1, 2, 3)]
        row_labels += [f"2-step, no input noise,\nseed {s} (exploratory)" for s in (1, 2, 3)]
    code = {"Discovery works": "DW", "Learned but hidden": "LH", "Explanation unfaithful": "EU",
            "Never learned": "NL", "Inconsistent": "??"}
    shade = {"DW": "white", "LH": "0.9", "EU": "0.8", "NL": "0.93", "??": "white"}
    hatch = {"DW": None, "LH": "...", "EU": "////", "NL": None, "??": "xx"}
    mark = {True: "\u2713", False: "\u2717"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.72 * len(subjects)))
    for ax, rng, title in zip(axes, ("without", "with"),
                              ("(a) Correctness judged on all radii",
                               "(b) Correctness judged on resolved radii only (5% fallback)")):
        sub = v[(v.correctness_fallback == rng) & v.has_correctness_verdict].set_index(["subject", "dataset"])
        for i, subject in enumerate(subjects):
            for j, dataset in enumerate(SETS):
                y = len(subjects) - 1 - i
                if (subject, dataset) not in sub.index:
                    ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor="white", edgecolor="black", linewidth=0.8))
                    ax.text(j + 0.5, y + 0.5, "no verdict", ha="center", va="center", fontsize=8, color="0.3")
                    continue
                row = sub.loc[(subject, dataset)]
                key = code[row["outcome"].split(" (")[0]]
                ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=shade[key], edgecolor="black",
                                           linewidth=0.8, hatch=hatch[key]))
                f_flag = "" if row["faithfulness_test_informative"] else "\u2020"
                c_flag = "" if row["correctness_test_informative"] else "\u2021"
                text = (f"L{mark[bool(row['learned'])]}  F{mark[bool(row['faithful'])]}{f_flag}  "
                        f"C{mark[bool(row['correct'])]}{c_flag}\n{key}")
                ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=8.5, linespacing=1.5,
                        fontweight="bold" if key in ("DW", "EU", "LH") else "normal",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.set_xlim(0, len(SETS)), ax.set_ylim(0, len(subjects))
        ax.set_xticks(np.arange(len(SETS)) + 0.5, [SET_LABEL[d] for d in SETS])
        ax.set_yticks(np.arange(len(subjects)) + 0.5, row_labels[::-1] if ax is axes[0] else [])
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=10)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.text(0.5, -0.02,
             "L = model learned the law (behavior)   F = formula faithful to the model   C = formula correct      "
             "\u2713 passes, \u2717 fails\n"
             "DW = Discovery works   LH = Learned but hidden   EU = Explanation unfaithful   NL = Never learned\n"
             "Formula: library A, weighted search, fitted in range. L and F always use all radii.   "
             "\u2020 / \u2021: that test is uninformative here (the best case fails it).",
             ha="center", va="top", fontsize=8.5, linespacing=1.6)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig4_faithful_correct_grid.png")


# ---------------------------------------------------------------------------
def fig5_snr() -> None:
    """Signal-to-noise ratio of the readout by radius bin, in range."""
    snr = pd.read_csv(RESULTS_DIR / "readout" / "snr_by_radius.csv")
    snr = snr[(snr.dataset == "in_range_test") & (snr.kind == "trained") & (snr.n > 0)].copy()
    snr["context"] = snr["subject"].str.extract(r"ctx(\d+)_")[0].astype(int)
    snr["r_mid"] = np.sqrt(snr["r_lo"] * snr["r_hi"])
    res = pd.read_csv(RESULTS_DIR / "readout" / "resolved_bins.csv")
    res = res[res.dataset == "in_range_test"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    unresolved = res[~res.resolved]
    if len(unresolved):
        ax.axvspan(unresolved.r_lo.min(), unresolved.r_hi.max(), color="0.9", zorder=0)
        ax.text(unresolved.r_lo.min() * 1.03, 0.96, "finite difference\nnot resolved here",
                transform=ax.get_xaxis_transform(), va="top", fontsize=8)
    styles = {(2, "t>=20"): ("black", "-", "o"), (2, "all_t"): ("black", ":", "o"),
              (100, "t>=20"): ("0.5", "-", "s"), (100, "all_t"): ("0.5", ":", "s")}
    for (ctx, rows), (color, ls, marker) in styles.items():
        sub = snr[(snr.context == ctx) & (snr.rows == rows)]
        stats = sub.groupby("bin").agg(r=("r_mid", "mean"), mean=("snr_median", "mean"),
                                       lo=("snr_median", "min"), hi=("snr_median", "max"))
        which = "t $\\geq$ 20" if rows == "t>=20" else "all t"
        ax.plot(stats.r, stats["mean"], color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.6,
                label=f"{CTX_LABEL[ctx]}, {which}")
        ax.vlines(stats.r, stats.lo, stats.hi, color=color, linewidth=1)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.text(0.99, 1.0, "signal = error", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("radius bin $r$ (length units)")
    ax.set_ylabel("median of $|a_{FD}|$ / $|\\hat a - a_{FD}|$ (unitless)")
    ax.set_title("Readout signal-to-noise by radius, in range\nmean of 3 seeds, whiskers = min to max", loc="left")
    ax.legend(loc="best")
    save(fig, "fig5_snr_by_radius.png")


# ---------------------------------------------------------------------------
def fig6_round3() -> None:
    """Round three: larger orbits move the rows away from the finite-difference error and into the readout noise."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    designs = (("in_range_test", "0.55", "s", "upstream orbits ($a$ = 0.5 to 2)"),
               ("big_in_range", "black", "o", "round three ($a$ = 1 to 4)"))
    # where the rows are: central 90% of the radii of the t >= 20 rows of each in-range set
    spans = {}
    for dataset, *_ in designs:
        t = table("truth", dataset)
        spans[dataset] = np.percentile(t.loc[t.t >= 20, "r"], [5, 95])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    def finish(ax, ylabel, title):
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0.1, 8)
        ax.set_xlabel("radius bin $r$ (length units)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        # bars under the title: where 90% of each design's rows lie
        for i, (dataset, color, _, _) in enumerate(designs):
            lo, hi = spans[dataset]
            y = 0.965 - 0.035 * i
            ax.plot([lo, hi], [y, y], color=color, linewidth=4, solid_capstyle="butt",
                    transform=ax.get_xaxis_transform(), zorder=3)
        ax.text(spans["big_in_range"][1] * 1.06, 0.948, "90% of rows", transform=ax.get_xaxis_transform(),
                fontsize=7, va="center", ha="left")

    # (a) true orbits: how far a_FD is from Newton's law, by radius bin
    gaps = {"in_range_test": RESULTS_DIR / "readout" / "resolved_bins.csv",
            "big_in_range": RESULTS_DIR / "round3" / "readout" / "resolved_bins.csv"}
    for dataset, color, marker, label in designs:
        res = pd.read_csv(gaps[dataset])
        res = res[res.dataset == dataset]
        ax1.plot(np.sqrt(res.r_lo * res.r_hi), res.median_rel_gap_fd_vs_analytic, color=color, marker=marker,
                 markersize=5, linewidth=1.6, label=label)
    ax1.axhline(0.05, color="black", linestyle="--", linewidth=0.8)
    ax1.text(0.99, 0.05, "5% rule: resolved below this line", transform=ax1.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=8)
    finish(ax1, "median of $|a_{FD} - a_N|$ / $|a_N|$ (unitless)", "(a) Finite-difference gap on the true orbits")
    ax1.legend(loc="lower left")

    # (b) models trained without input noise: signal-to-noise of the readout, by radius bin
    snrs = {"in_range_test": (RESULTS_DIR / "noise_free" / "readout" / "snr_by_radius.csv", "noise_free",
                              "upstream orbits, seeds 1 to 3 (exploratory)"),
            "big_in_range": (RESULTS_DIR / "round3" / "readout" / "snr_by_radius.csv", "round3",
                             "round three, seeds 7 to 9")}
    for dataset, color, marker, _ in designs:
        path, kind, label = snrs[dataset]
        snr = pd.read_csv(path)
        snr = snr[(snr.dataset == dataset) & (snr.kind == kind) & (snr.rows == "t>=20") & (snr.n > 0)].copy()
        snr["r_mid"] = np.sqrt(snr["r_lo"] * snr["r_hi"])
        stats = snr.groupby("bin").agg(r=("r_mid", "mean"), mean=("snr_median", "mean"),
                                       lo=("snr_median", "min"), hi=("snr_median", "max"))
        ax2.plot(stats.r, stats["mean"], color=color, marker=marker, markersize=5, linewidth=1.6, label=label)
        ax2.vlines(stats.r, stats.lo, stats.hi, color=color, linewidth=1)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax2.text(0.01, 1.0, "signal = error", transform=ax2.get_yaxis_transform(), ha="left", va="bottom", fontsize=8)
    finish(ax2, "median of $|a_{FD}|$ / $|\\hat a - a_{FD}|$ (unitless)",
           "(b) Readout signal-to-noise, 2-step models without input noise\n"
           "mean of 3 seeds, whiskers = min to max")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig6_round3_larger_orbits.png")


FIGURES = {1: fig1_probes, 2: fig2_scatter, 3: fig3_loglog, 4: fig4_grid, 5: fig5_snr, 6: fig6_round3}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    for k in args.only:
        FIGURES[k]()


if __name__ == "__main__":
    main()
