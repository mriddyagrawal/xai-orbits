"""Turn the result CSV/JSON files into the markdown tables used in RESULTS.md.

    .venv/bin/python scripts/make_tables.py > results/tables.md

Nothing is computed here beyond averaging over seeds and formatting.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from xai_orbits.constants import RESULTS_DIR

SETS = ["in_range_test", "ood_wide", "ood_tight", "ood_ecc"]
TRAINED = [f"ctx{c}_seed{s}" for c in (2, 100) for s in (1, 2, 3)]


def fmt(v, digits=3):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "n/a" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        if v != 0 and (abs(v) >= 1e4 or abs(v) < 1e-3):
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return str(v)


def md(df: pd.DataFrame, digits=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c], digits) for c in cols) + " |")
    return "\n".join(lines)


def section(title: str, body: str) -> None:
    print(f"\n### {title}\n\n{body}\n")


def mean_range(series: pd.Series, digits=3) -> str:
    return f"{series.mean():.{digits}f} ({series.min():.{digits}f} to {series.max():.{digits}f})"


def training() -> None:
    rows = []
    for name in TRAINED:
        path = RESULTS_DIR / "training" / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        last = r["upstream_in_training_evals"][-1]
        f, g = last["force_probes_in_sample_best_layer"], last["geometry_probes_in_sample_best_layer"]
        rows.append({
            "model": name, "minutes": r["wall_time_seconds"] / 60,
            "clean train MSE": r["clean_train_mse"], "clean test MSE": r["clean_test_mse"],
            "rollout error (test)": last["rollout_mean_error_test"],
            "upstream R2 Fx": f["Fx"]["r2_last"], "upstream R2 Fy": f["Fy"]["r2_last"],
            "upstream R2 a": g["a"]["r2_last"], "upstream R2 LRL_x": g["LRL_x"]["r2_last"],
        })
    section("Training (upstream loop, 20,001 steps)", md(pd.DataFrame(rows), 4))


def probes() -> None:
    best = pd.read_csv(RESULTS_DIR / "probes" / "best_layer.csv")
    prim = best[(best.pool == "in_range_test") & best.primary]
    targets = ["Fx", "Fy", "Fmag", "a", "e", "LRL_x", "LRL_y", "b"]
    rows = []
    for kind in ("trained", "random"):
        for ctx in (2, 100):
            sub = prim[(prim.kind == kind) & (prim.context == ctx)]
            row = {"model": f"{ctx}-step, {kind}"}
            for t in targets:
                row[t] = mean_range(sub[sub.target == t]["r2_heldout"])
            rows.append(row)
    section("Probes: best-layer held-out R2, last token, mean of 3 seeds (min to max)", md(pd.DataFrame(rows)))

    rows = []
    for ctx in (2, 100):
        sub = prim[(prim.kind == "trained") & (prim.context == ctx)]
        for t in targets:
            s = sub[sub.target == t]
            rows.append({"model": f"{ctx}-step", "target": t, "held-out": s["r2_heldout"].mean(),
                         "max over sites (held-out)": s["r2_heldout_max_over_sites"].mean(),
                         "in-sample OLS (upstream method)": s["r2_insample_ols_best_site"].mean(),
                         "site (seed 1)": s.sort_values("seed")["site"].iloc[0]})
    up = pd.read_csv(RESULTS_DIR / "probes" / "upstream_in_training.csv")
    up["context"] = up["subject"].str.extract(r"ctx(\d+)_")[0].astype(int)
    upm = up.groupby(["context", "target"])["upstream_r2_last"].mean()
    for row in rows:
        ctx = int(row["model"].split("-")[0])
        row["upstream's own code, final step"] = upm.get((ctx, row["target"]), np.nan)
    section("Probes: held-out against in-sample, trained models, mean of 3 seeds", md(pd.DataFrame(rows), 4))

    rows = []
    for kind in ("trained", "random"):
        for ctx in (2, 100):
            sub = prim[(prim.kind == kind) & (prim.context == ctx)]
            for t in ("Fx", "Fy", "Fmag"):
                s = sub[sub.target == t]
                rows.append({"model": f"{ctx}-step, {kind}", "target": t, "R2 target": s["r2_heldout"].mean(),
                             "R2 wrong law 1/r": s["r2_wrong_law_1_over_r"].mean(),
                             "R2 wrong law 1/r^3": s["r2_wrong_law_1_over_r3"].mean(),
                             "R2 smooth fn": s["r2_smooth_function"].mean(),
                             "R2 shuffled": s["r2_shuffled_labels"].mean(),
                             "selectivity vs 1/r": s["selectivity_vs_wrong_law_1_over_r"].mean(),
                             "selectivity vs 1/r^3": s["selectivity_vs_wrong_law_1_over_r3"].mean(),
                             "selectivity vs shuffled": s["selectivity_vs_shuffled_labels"].mean()})
            for t in ("a", "e", "LRL_x", "LRL_y"):
                s = sub[sub.target == t]
                rows.append({"model": f"{ctx}-step, {kind}", "target": t, "R2 target": s["r2_heldout"].mean(),
                             "R2 wrong law 1/r": np.nan, "R2 wrong law 1/r^3": np.nan,
                             "R2 smooth fn": s["r2_smooth_function"].mean(),
                             "R2 shuffled": s["r2_shuffled_labels"].mean(),
                             "selectivity vs 1/r": np.nan, "selectivity vs 1/r^3": np.nan,
                             "selectivity vs shuffled": s["selectivity_vs_shuffled_labels"].mean()})
    section("Probes: controls and selectivity (mean of 3 seeds, controls scored at the target's site)",
            md(pd.DataFrame(rows)))

    other = best[(best.kind == "trained") & ~((best.pool == "in_range_test") & best.primary)]
    if len(other):
        tab = (other.groupby(["context", "pool", "mode", "target"])["r2_heldout"].mean().unstack("target")
               .reindex(columns=targets).reset_index())
        section("Probes: secondary variants, trained models, mean of 3 seeds", md(tab))
    check = json.loads((RESULTS_DIR / "probes" / "reproduction_check.json").read_text())
    section("Reproduction check", "```json\n" + json.dumps({k: v for k, v in check.items() if k != "per_seed"},
                                                            indent=2) + "\n```")


def readout_tables() -> None:
    acc = pd.read_csv(RESULTS_DIR / "readout" / "accuracy.csv")
    acc["group"] = acc["subject"].str.replace(r"_(seed|rand)\d+$", "", regex=True) + "/" + acc["kind"]
    cols = {"pos_err_median": "median position error", "r2_ahat_vs_afd": "R2(a_hat, a_FD)",
            "median_rel_err_ahat_vs_afd": "median rel. error", "snr_median": "median SNR"}
    for rows_name, title in (("grade", "grading sample (t >= 20, radius-stratified)"),
                             ("grade_resolved", "grading sample, resolved radii only"),
                             ("grade_all_t", "all t, radius-stratified")):
        sub = acc[(acc.rows == rows_name) & acc.kind.isin(["trained", "random", "noisy_truth"])]
        tab = sub.groupby(["dataset", "group"])[list(cols)].mean().rename(columns=cols).reset_index()
        tab["dataset"] = pd.Categorical(tab["dataset"], SETS, ordered=True)
        section(f"Readout accuracy, mean over seeds: {title}", md(tab.sort_values(["dataset", "group"])))
    per = acc[(acc.rows.isin(["grade", "grade_resolved"])) & (acc.kind == "trained")]
    tab = per.pivot_table(index=["subject", "rows"], columns="dataset", values="r2_ahat_vs_afd").reindex(columns=SETS)
    section("Readout accuracy per model: R2(a_hat, a_FD)", md(tab.reset_index()))

    res = pd.read_csv(RESULTS_DIR / "readout" / "resolved_bins.csv")
    section("Where the finite difference resolves the law (true orbits; no model involved)",
            md(res.rename(columns={"median_rel_gap_fd_vs_analytic": "median |a_FD - a_N| / |a_N|"})))

    snr = pd.read_csv(RESULTS_DIR / "readout" / "snr_by_radius.csv")
    snr = snr[(snr.kind == "trained") & (snr.dataset == "in_range_test") & (snr.n > 0)].copy()
    snr["context"] = snr["subject"].str.extract(r"ctx(\d+)_")[0].astype(int)
    tab = snr.groupby(["rows", "bin", "context"]).agg(r_lo=("r_lo", "first"), r_hi=("r_hi", "first"),
                                                      snr=("snr_median", "mean")).reset_index()
    wide = tab.pivot_table(index=["rows", "bin", "r_lo", "r_hi"], columns="context", values="snr").reset_index()
    wide.columns = [str(c) if not isinstance(c, str) else c for c in wide.columns]
    wide = wide.rename(columns={"2": "median SNR, 2-step", "100": "median SNR, 100-step"})
    section("Readout signal-to-noise by radius bin, in range, mean of 3 seeds", md(wide))

    quick = pd.read_csv(RESULTS_DIR / "readout" / "quick_checks.csv")
    q = quick[quick.rows.isin(["grade", "grade_resolved"])].copy()
    q["group"] = q["subject"].str.replace(r"_(seed|rand)\d+$", "", regex=True) + "/" + q["kind"]
    tab = q.groupby(["dataset", "rows", "group"])[["loglog_slope", "mean_cosine"]].mean().reset_index()
    tab["dataset"] = pd.Categorical(tab["dataset"], SETS, ordered=True)
    section("Quick checks without symbolic regression: slope of log|a_hat| vs log r, and mean cosine with -r_hat",
            md(tab.sort_values(["dataset", "rows", "group"])))

    an = pd.read_csv(RESULTS_DIR / "readout" / "error_anatomy.csv")
    an = an[an.kind == "trained"]
    cols = ["subject", "dataset", "coef_step", "coef_position", "explained_by_step_and_position",
            "explained_by_step_only", "explained_by_position_only", "rms_error", "rms_a_fd"]
    section("Exploratory: readout error a_hat - a_FD regressed on the last step (in units of dt^2) and on position",
            md(an[cols]))


def symreg_tables() -> None:
    d = RESULTS_DIR / "symreg"
    if not (d / "verdicts.csv").exists():
        return
    ceil = pd.read_csv(d / "ceilings.csv")
    section("Ceilings: what the best case achieves on each data set", md(ceil.set_index("dataset").T.reset_index()
                                                                         .rename(columns={"index": "quantity"})))
    f = pd.read_csv(d / "formulas.csv")
    cols = ["subject", "fit_dataset", "library", "protocol", "component", "selected_seed", "complexity", "loss",
            "simplified"]
    section("Chosen formulas (simplified by sympy, constants to 4 significant figures)",
            md(f.sort_values(["fit_dataset", "protocol", "subject", "component"])[cols], 4))

    v = pd.read_csv(d / "verdicts.csv")
    cols = ["subject", "correctness_fallback", "interpreted", "r2_ahat_vs_afd", "learned", "faith_r2",
            "faith_r2_relative", "faith_median_rel_err", "faithful", "world_r2", "mean_cosine", "p", "k",
            "p_ref", "k_ref", "correct", "outcome"]
    for source in sorted(v[v.dataset == "in_range_test"]["source"].unique()):
        sub = v[(v.dataset == "in_range_test") & (v.source == source)]
        section(f"In range: verdicts for formula source `{source}` (learned and faithful use all radii; "
                "correctness without / with the 5% fallback)", md(sub[cols]))

    rows = pd.read_csv(d / "grades_rows.csv")
    newton = rows[(rows.source == "newton") & (rows.rows.isin(["grade", "grade_resolved"]))]
    cols_n = ["subject", "dataset", "rows", "faith_r2", "faith_r2_relative", "faith_median_rel_err", "world_r2"]
    section("Reference: Newton's law itself against each subject (faith = against the subject's a_hat)",
            md(newton[cols_n].sort_values(["dataset", "rows", "subject"])))

    all_t = rows[(rows.rows.isin(["grade", "grade_all_t"])) & rows.subject.str.startswith("ctx2_seed")
                 & rows.source.isin(["in_range:A:weighted", "newton"])]
    if len(all_t):
        cols_a = ["subject", "dataset", "source", "rows", "faith_n_rows", "faith_r2", "faith_median_rel_err",
                  "world_r2"]
        section("Secondary (amendment A1): 2-step models graded on all t next to t >= 20",
                md(all_t[cols_a].sort_values(["dataset", "source", "subject", "rows"])))

    form = pd.read_csv(d / "grades_form.csv")
    seeds = form[form.source.str.contains(":seed") & (form.dataset == "in_range_test")]
    if len(seeds):
        cols_s = ["subject", "source", "grid", "mean_cosine", "p", "k", "correct"]
        section("Search-seed spread (weighted protocol, in range): the form test for each seed's formula",
                md(seeds[cols_s].sort_values(["subject", "grid", "source"])))

    ood = v[(v.dataset != "in_range_test") & (v.kind == "trained")]
    cols_o = ["subject", "dataset", "source", "correctness_fallback", "interpreted", "r2_ahat_vs_afd", "learned",
              "faith_r2", "faith_median_rel_err", "faithful", "world_r2", "correct", "correct_form", "outcome",
              "faithfulness_test_informative", "correctness_test_informative"]
    if len(ood):
        section("Out of range: verdicts per model, data set and formula source",
                md(ood.sort_values(["dataset", "source", "correctness_fallback", "subject"])[cols_o]))


def main() -> None:
    print("# Result tables\n\nGenerated by `scripts/make_tables.py` from the files in `results/`. "
          "Do not edit by hand.")
    for fn in (training, probes, readout_tables, symreg_tables):
        try:
            fn()
        except FileNotFoundError as exc:
            print(f"\n_(skipped {fn.__name__}: {exc.filename} not found)_\n", file=sys.stdout)


if __name__ == "__main__":
    main()
