"""Smoke test for PySR: recover y = x^2 from 100 points.

The first run downloads Julia and precompiles SymbolicRegression.jl, which can
take several minutes. Exits non-zero if the fit does not recover the law.

    .venv/bin/python scripts/smoke_pysr.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--niterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "smoke_pysr")
    args = parser.parse_args()

    t0 = time.time()
    import pysr
    from pysr import PySRRegressor

    import_seconds = time.time() - t0

    rng = np.random.default_rng(args.seed)
    X = rng.uniform(-3, 3, size=(100, 1))
    y = X[:, 0] ** 2

    model = PySRRegressor(
        niterations=args.niterations,
        binary_operators=["+", "-", "*", "/"],
        random_state=args.seed,
        deterministic=True,
        parallelism="serial",
        output_directory=str(args.output_dir),
        progress=False,
        verbosity=0,
    )
    t0 = time.time()
    model.fit(X, y)
    fit_seconds = time.time() - t0

    best = model.get_best()
    mse = float(np.mean((model.predict(X) - y) ** 2))
    report = {
        "pysr_version": pysr.__version__,
        "niterations": args.niterations,
        "seed": args.seed,
        "best_equation": str(best["equation"]),
        "best_sympy": str(model.sympy()),
        "mse": mse,
        "import_seconds": round(import_seconds, 1),
        "fit_seconds": round(fit_seconds, 1),
    }
    print(json.dumps(report, indent=2))
    ok = mse < 1e-10
    print("PySR smoke test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
