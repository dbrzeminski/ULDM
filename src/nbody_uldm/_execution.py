"""Shared process and output handling for the numerical solvers."""
import json
import os
from pathlib import Path
import subprocess


def checkout_root(checkout):
    return None if checkout is None else Path(checkout).expanduser().resolve(strict=True)


def run_directory(work_dir, root, *, experimental=False):
    if root is None:
        from ._solvers.resources import validate_output
        return validate_output(work_dir)

    path = Path(work_dir).expanduser().resolve()
    relative = "screening/outputs/exploratory" if experimental else "screening/outputs"
    if (root / relative).resolve() not in path.parents or path.exists() or not path.parent.is_dir():
        raise ValueError(f"Use a fresh work_dir with an existing parent under {relative}")
    return path


def run_worker(payload, root, python, timeout):
    # An absolute launcher lets python= select an interpreter with the numerical
    # dependencies even when nbody_uldm is installed only in the caller.
    command = [str(python), "-B", str(Path(__file__).resolve().with_name("_worker.py"))]
    if root is not None:
        command.append(str(root))
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    execution = subprocess.run(command, input=json.dumps(payload), cwd=root, env=env,
                               timeout=timeout, text=True, capture_output=True)
    if execution.returncode:
        detail = execution.stderr.strip() or execution.stdout.strip()
        raise RuntimeError(f"{payload['backend']} failed (exit {execution.returncode}): {detail}")
    return execution.stdout
