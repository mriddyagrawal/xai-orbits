"""Run the symbolic-regression searches (the outside view) and collect them.

Each search is one (subject, data set, library, protocol, component, seed).
Every search runs in its own Python process, serial and deterministic, so a
crash of the Julia backend in one search cannot take the others down. A
search that crashes is retried once. Finished searches are skipped, so the
script can be stopped and restarted.

    # every in-range run
    .venv/bin/python scripts/run_symreg.py --dataset in_range_test --workers 8
    # out-of-range refits, library A only
    .venv/bin/python scripts/run_symreg.py --dataset ood_wide --subjects trained --libraries A --workers 8

Subjects: "trained" (the six models), "truth", "noisy" (one noisy-truth
control per trained model), "random" (untrained models, seed 1), or explicit
ids such as ctx2_seed1.

Per-search JSON goes to outputs/symreg_tasks/ (gitignored). The merged hall of
fame and the chosen formulas of every complete run are written to
results/symreg/<dataset>/<subject>/ (committed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from xai_orbits import symreg
from xai_orbits.constants import CONTEXTS, DATA_DIR, MODEL_SEEDS, REPO_ROOT, RESULTS_DIR

TASK_DIR = REPO_ROOT / "outputs" / "symreg_tasks"
SCRATCH_DIR = REPO_ROOT / "outputs" / "pysr"

GROUPS = {
    "trained": [f"ctx{c}_seed{s}" for c in CONTEXTS for s in MODEL_SEEDS],
    "truth": ["truth"],
    "noisy": [f"noisy_ctx{c}_seed{s}" for c in CONTEXTS for s in MODEL_SEEDS],
    "random": [f"ctx{c}_rand1" for c in CONTEXTS],
}


def expand(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        out += GROUPS.get(n, [n])
    return list(dict.fromkeys(out))


CHILD = ("import sys, json; from xai_orbits import symreg; "
         "symreg.run_task(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])")


def run_in_subprocess(task: dict, data_dir: str, task_dir: str, scratch_dir: str, retries: int = 1) -> dict:
    """Run one search in a fresh Python process; retry if the process dies."""
    out_path = symreg.task_path(task, Path(task_dir))
    last = ""
    for attempt in range(retries + 1):
        proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(task), data_dir, task_dir, scratch_dir],
                              capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists():
            rec = json.loads(out_path.read_text())
            rec["attempts"] = attempt + 1
            return rec
        last = f"exit code {proc.returncode}: {proc.stderr.strip()[-300:]}"
    raise RuntimeError(last)


def collect(subjects, dataset, libraries, protocols, results_dir: Path, task_dir: Path = TASK_DIR) -> int:
    done = 0
    for s in subjects:
        for lib in libraries:
            for p in protocols:
                run = symreg.collect_run(s, dataset, lib, p, task_dir)
                if run is None:
                    continue
                out = results_dir / dataset / s
                out.mkdir(parents=True, exist_ok=True)
                hof = run.pop("hall_of_fame")
                hof.to_csv(out / f"hall_of_fame_{lib}_{p}.csv", index=False)
                (out / f"run_{lib}_{p}.json").write_text(json.dumps(run, indent=2) + "\n")
                done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="in_range_test")
    parser.add_argument("--subjects", nargs="+", default=["trained", "truth", "noisy", "random"])
    parser.add_argument("--libraries", nargs="+", default=["A", "B"], choices=["A", "B"])
    parser.add_argument("--protocols", nargs="+", default=["weighted", "as_written"],
                        choices=list(symreg.PROTOCOLS))
    parser.add_argument("--task-dir", type=Path, default=TASK_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "symreg")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()

    subjects = expand(args.subjects)
    missing = [s for s in subjects
               if not symreg.subject_table_path(s, args.dataset, args.data_dir).exists()]
    if missing:
        raise SystemExit(f"No readout table for {missing} on {args.dataset}; run scripts/run_readout.py")

    tasks = symreg.make_tasks(subjects, args.dataset, args.libraries, args.protocols)
    todo = [t for t in tasks if not symreg.task_path(t, args.task_dir).exists()]
    # Longest first: library B and the 400-iteration protocol dominate the wall time.
    todo.sort(key=lambda t: (t["library"] != "B", t["protocol"] != "weighted"))
    print(f"{len(tasks)} searches, {len(tasks) - len(todo)} already done, {len(todo)} to run "
          f"on {args.workers} workers", flush=True)

    if todo and not args.collect_only:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_in_subprocess, t, str(args.data_dir), str(args.task_dir),
                                   str(SCRATCH_DIR)): t for t in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                t = futures[fut]
                try:
                    rec = fut.result()
                    retried = " (after a crash and retry)" if rec.get("attempts", 1) > 1 else ""
                    print(f"[{i}/{len(todo)} {time.time() - t0:6.0f}s] {t['subject']} {t['library']} "
                          f"{t['protocol']} {t['component']} seed{t['seed']}: loss {rec['chosen_loss']:.3g} "
                          f"| {rec['chosen_equation'][:90]}{retried}", flush=True)
                except Exception as exc:  # keep going; the failure is visible and the task stays undone
                    print(f"[{i}/{len(todo)}] FAILED {t}: {exc!r}", flush=True)

    n = collect(subjects, args.dataset, args.libraries, args.protocols, args.results_dir, args.task_dir)
    print(f"collected {n} complete runs into {args.results_dir / args.dataset}")


if __name__ == "__main__":
    main()
