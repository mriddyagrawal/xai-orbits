"""Inside view: held-out linear probes on every model, with controls.

    .venv/bin/python scripts/run_probes.py --workers 10

Probes the trained and the randomized-weights models on in_range_test
(700 fit orbits / 300 held-out orbits). As a sample-size check it also probes
the last token of the 100-step models on the 10,000 orbits of upstream's test
split (7,000 / 3,000).

Writes to results/probes/:
  per_site.csv            R^2 of every target at every hook site
  best_layer.csv          best-layer held-out R^2 and selectivity per target
  reproduction_check.json the pre-registered reproduction threshold
  upstream_in_training.csv  what upstream's own probe code reported at the last step
  config.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits.constants import CHECKPOINT_DIR, CONTEXTS, DATA_DIR, MODEL_SEEDS, NUM_POINTS, RESULTS_DIR, UPSTREAM_COMMIT
from xai_orbits.designs import DESIGNS


def probe_one(job: dict):
    """Probe one model on one pool of orbits. Runs in its own process."""
    import torch

    from xai_orbits import data, probes, readout, sampling, symreg
    from xai_orbits import train as T

    torch.set_num_threads(1)
    context, seed, trained, pool = job["context"], job["seed"], job["trained"], job["pool"]
    tag = job.get("tag", "") if trained else ""
    subject = T.model_id(context, seed, trained) + tag
    model, _ = T.load_model(Path(job["checkpoint_dir"]) / f"{subject}.pt")

    num_points = job.get("num_points", NUM_POINTS)
    if pool != "upstream_test_10k":  # the in-range test set of the design
        traj, params = data.load_test_set(pool, Path(job["data_dir"]))
        if traj.shape[1] != num_points:
            raise ValueError(f"{pool} has {traj.shape[1]} snapshots, expected {num_points}")
        masks = probes.t_masks(context, num_points)
        keep = None
    else:  # upstream's test split: second half of the training file, never trained on
        traj, params = data.load_train(Path(job["data_dir"]))
        traj, params = traj[10_000:], params.iloc[10_000:].reset_index(drop=True)
        primary = probes.primary_mode(context, num_points)
        keep = probes.t_masks(context, num_points)[primary]
        masks = {primary: np.ones(int(keep.sum()), dtype=bool)}

    t_index = readout.readout_t_index(context, num_points)
    if keep is not None:
        t_index = t_index[keep]
    acts = probes.collect_activations(model, traj, keep=keep)
    targets = probes.build_targets(traj, params, t_index)
    fit, held = sampling.orbit_split(traj.shape[0])
    sel_train, sel_val = sampling.probe_selection_split(fit)

    per_site, best = [], []
    for mode, mask in masks.items():
        tab = probes.probe_table(acts, targets, mask, fit, held, sel_train, sel_val)
        bl = probes.best_layer(tab)
        for frame in (tab, bl):
            frame.insert(0, "mode", mode)
            frame.insert(0, "primary", mode == probes.primary_mode(context, num_points))
            frame.insert(0, "pool", pool)
            frame.insert(0, "seed", seed)
            frame.insert(0, "context", context)
            frame.insert(0, "kind", symreg.kind_of(subject))
            frame.insert(0, "subject", subject)
        per_site.append(tab)
        best.append(bl)
    return pd.concat(per_site, ignore_index=True), pd.concat(best, ignore_index=True)


def upstream_numbers(training_dir: Path) -> pd.DataFrame:
    """In-sample, last-token, best-layer R^2 printed by upstream's own code on the final step."""
    rename = {"F_magnitude": "Fmag"}
    rows = []
    for path in sorted(training_dir.glob("ctx*_seed*.json")):
        rec = json.loads(path.read_text())
        evals = rec.get("upstream_in_training_evals") or []
        if not evals:
            continue
        last = evals[-1]
        for group in ("force_probes_in_sample_best_layer", "geometry_probes_in_sample_best_layer"):
            for target, v in last[group].items():
                rows.append({"subject": rec["model_id"], "step": last["step"],
                             "target": rename.get(target, target),
                             "upstream_r2_last": v["r2_last"], "upstream_r2_all_positions": v["r2"],
                             "layer_r2_last": v["layer_r2_last"]})
    return pd.DataFrame(rows)


def main() -> None:
    from xai_orbits import probes, sampling

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(MODEL_SEEDS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "probes")
    parser.add_argument("--skip-upstream-pool", action="store_true")
    parser.add_argument("--tag", default="", help="model variant suffix, e.g. _nf; probes only those trained models")
    parser.add_argument("--include-random", action="store_true",
                        help="with --tag, also probe the randomized-weights models of the same seeds")
    parser.add_argument("--design", default="base", choices=list(DESIGNS),
                        help="which in-range test set the probes are fitted and scored on")
    args = parser.parse_args()
    design = DESIGNS[args.design]
    in_range = design.in_range

    base = {"data_dir": str(args.data_dir), "checkpoint_dir": str(args.checkpoint_dir),
            "num_points": design.num_points}
    jobs = [{**base, "context": c, "seed": s, "trained": trained, "pool": in_range, "tag": args.tag}
            for trained in ((True, False) if (not args.tag or args.include_random) else (True,))
            for c in args.contexts for s in args.seeds]
    if not args.skip_upstream_pool and not args.tag:
        jobs += [{**base, "context": c, "seed": s, "trained": True, "pool": "upstream_test_10k"}
                 for c in args.contexts if c >= NUM_POINTS for s in args.seeds]

    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=get_context("spawn")) as ex:
        results = list(ex.map(probe_one, jobs))
    per_site = pd.concat([r[0] for r in results], ignore_index=True)
    best = pd.concat([r[1] for r in results], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    per_site.to_csv(args.out / "per_site.csv", index=False)
    best.to_csv(args.out / "best_layer.csv", index=False)
    upstream = upstream_numbers(RESULTS_DIR / "training")
    upstream.to_csv(args.out / "upstream_in_training.csv", index=False)

    primary_all = best[(best.pool == in_range) & best.primary]
    if (primary_all.kind == "random").any() and (primary_all.kind != "random").any():
        sel = probes.random_weights_selectivity(primary_all)
        sel.to_csv(args.out / "selectivity_vs_random_weights.csv", index=False)
        inside = probes.inside_view_verdict(primary_all)
        (args.out / "inside_view.json").write_text(json.dumps(inside, indent=2) + "\n")
        print(sel.round(4).to_string(index=False))
    primary = best[(best.kind != "random") & (best.pool == in_range) & best.primary]
    check = probes.reproduction_check(primary)
    check["per_seed"] = {
        f"ctx{c}": {t: [float(v) for v in primary[(primary.context == c) & (primary.target == t)]
                        .sort_values("seed")["r2_heldout"]]
                    for t in probes.REAL_TARGETS}
        for c in args.contexts
    }
    (args.out / "reproduction_check.json").write_text(json.dumps(check, indent=2) + "\n")
    (args.out / "config.json").write_text(json.dumps({
        "design": design.name, "in_range_pool": in_range,
        "probe": "RidgeCV on standardized activations, alpha per target",
        "alphas": [float(a) for a in probes.ALPHAS],
        "pools": {"in_range_test": "1,000 fresh orbits, 700 fit / 300 held out, split by orbit",
                  "upstream_test_10k": "upstream test split (orbits 10,000-19,999 of the training file), "
                                       "7,000 / 3,000, 100-step models, last token only"},
        "site_selection": "fit on 80% of the fit orbits, choose the site with the best R^2 on the other 20%",
        "split_seed": sampling.SPLIT_SEED, "control_seed": probes.CONTROL_SEED,
        "primary_mode": {"context<100": "last_token (every window, t = 1..98)",
                         "context>=100": "last_token_t98 (position 98 of the 99-point input)"},
        "sites": probes.site_names(2),
        "upstream_commit": UPSTREAM_COMMIT,
    }, indent=2) + "\n")

    show = primary.pivot_table(index=["context", "seed"], columns="target", values="r2_heldout")
    print(show.round(4).to_string())
    print(json.dumps({k: v for k, v in check.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
