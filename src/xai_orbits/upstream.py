"""The only place that imports the upstream newton-kepler code.

The upstream repository has no license file, so nothing is copied from it. It
lives in a git submodule at ``third_party/newton-kepler`` and is imported from
there by putting that folder on ``sys.path``.

Things to know about importing it (all checked by reading the pinned commit):

* ``kepler_cv_blocksize`` and ``generate_kepler_cv`` call ``np.random.seed(1)``
  (and ``torch.manual_seed(1)``) at import time. Callers must set their own
  seeds *after* importing this module, never before.
* ``kepler_cv_blocksize`` picks ``device`` once at import: cuda if available,
  otherwise cpu. It never uses Apple MPS.
* The upstream repo tracks a few ``.pyc`` files. Importing under a different
  Python version would write new ones into the submodule and leave it dirty, so
  bytecode writing is switched off for the duration of the import.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys

from xai_orbits.constants import UPSTREAM_COMMIT, UPSTREAM_DIR


def upstream_commit() -> str:
    """Commit hash the submodule is currently checked out at."""
    out = subprocess.run(
        ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def _import_upstream():
    if not (UPSTREAM_DIR / "kepler_cv_blocksize.py").exists():
        raise ImportError(
            f"Upstream code not found at {UPSTREAM_DIR}. "
            "Run: git submodule update --init"
        )
    found = upstream_commit()
    if found != UPSTREAM_COMMIT:
        raise ImportError(
            f"Submodule is at {found}, expected the pinned commit {UPSTREAM_COMMIT}. "
            "Run: git submodule update --init"
        )

    path = str(UPSTREAM_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

    old_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        # kepler_cv_blocksize prints the device at import; keep stdout quiet.
        with contextlib.redirect_stdout(io.StringIO()):
            import generate_kepler_cv
            import kepler_cv_blocksize
            import model_cv
    finally:
        sys.dont_write_bytecode = old_flag
    return generate_kepler_cv, kepler_cv_blocksize, model_cv


gen, kcb, model_cv = _import_upstream()

__all__ = ["gen", "kcb", "model_cv", "upstream_commit"]
