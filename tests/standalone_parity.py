"""Compare installed solvers to frozen, same-solver project references.

Run explicitly with a reference JSON and a fresh output directory. The default
route uses the installed package from the current interpreter. Use --checkout
only to check the historical route and --python to select a solver interpreter.
"""

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import platform
import sys

import mpmath
import numpy as np
import scipy

import nbody_uldm
from nbody_uldm import ConcentricGeometry, PlaneWave, Problem, Sphere
from nbody_uldm import solve, solve_concentric, solve_four_layer


def _field(result, name):
    for key in name.split("."):
        result = result[key]
    return result


def _compare(result, spec):
    actual = _field(result, spec["field"])
    expected = spec["expected"]
    if spec.get("exact"):
        return {"passed": actual == expected, "tolerance": "exact"}

    atol, rtol = spec.get("atol", 0), spec.get("rtol", 0)
    if spec.get("decimal"):
        with localcontext() as ctx:
            ctx.prec = 80
            actual, expected = Decimal(actual), Decimal(expected)
            if not actual.is_finite() or not expected.is_finite():
                raise ValueError(f"Nonfinite decimal in {spec['field']}")
            delta = abs(actual - expected)
            limit = Decimal(str(atol))
            passed = delta <= limit
            difference = float(delta)
    else:
        actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if actual.shape != expected.shape:
            raise ValueError(f"Shape changed for {spec['field']}: {actual.shape} vs {expected.shape}")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"Nonfinite values in {spec['field']}")
        delta = abs(actual - expected)
        limit = atol + rtol * abs(expected)
        passed = bool(np.all(delta <= limit))
        difference = float(np.max(delta))
    if spec.get("signed"):
        passed = passed and bool(np.all(np.sign(actual) == np.sign(expected)))
    return {
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "max_absolute_difference": difference,
        **({"actual": float(actual), "expected": float(expected)} if spec.get("signed") else {}),
    }


def _run_case(case, output, compatibility):
    kwargs = {**case["options"], **compatibility}
    if case["writes"]:
        kwargs["work_dir"] = output
    if case["entry"] == "spheres":
        problem = Problem(
            tuple(Sphere(**sphere) for sphere in case["spheres"]),
            case["k"],
            tuple(PlaneWave(direction) for direction in case["directions"]),
        )
        result = solve(problem, case["backend"], **kwargs)
        return {"backend": result.backend, "forces": result.forces}
    if case["entry"] == "concentric":
        return solve_concentric(ConcentricGeometry(**case["geometry"]), **kwargs)
    if case["entry"] == "four_layer":
        return solve_four_layer(case["sensor"], **kwargs)
    raise ValueError(f"Unknown parity entry point {case['entry']!r}")


def _check_receipt(output):
    receipt = json.loads((output / "resource.json").read_text())
    source_snapshot = json.loads((output / "source_snapshot.json").read_text())
    source_integrity = json.loads((output / "source_integrity.json").read_text())
    if (
        not receipt["source_hashes_unchanged"]
        or receipt["exception"] is not None
        or not receipt["serial"]
        or receipt["numerical_threads"] != 1
        or receipt["memory_stop_GB"] != 4.3
        or receipt["user_ceiling_GB"] != 5.0
        or not source_snapshot
        or set(source_snapshot) != set(source_integrity)
        or not all(source_integrity.values())
    ):
        raise RuntimeError(f"Unexpected resource receipt for {output}")
    return {"elapsed_s": receipt["elapsed_s"], "peak_RSS_bytes": receipt["peak_RSS_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--python", type=Path)
    args = parser.parse_args()
    frozen = args.references.read_bytes()
    reference = json.loads(frozen)
    if reference["schema"] != 1:
        raise ValueError("Unsupported parity reference schema")
    args.output.mkdir()
    compatibility = {}
    if args.checkout is not None:
        compatibility["checkout"] = args.checkout
    if args.python is not None:
        compatibility["python"] = args.python
    reports, results = {}, {}
    for name, case in reference["cases"].items():
        output = args.output / name
        result = _run_case(case, output, compatibility)
        checks = {spec["field"]: _compare(result, spec) for spec in case["checks"]}
        reports[name] = {"checks": checks, "passed": all(check["passed"] for check in checks.values())}
        if case["writes"]:
            reports[name]["resources"] = _check_receipt(output)
        results[name] = result
        status = "PASS" if reports[name]["passed"] else "FAIL"
        print(f"{status} {name}", flush=True)

    a, b = (np.array(results[name]["forces"]) for name in ("local_pair", "global_pair"))
    relative_l2 = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    independent = {
        "relative_l2": relative_l2,
        "tolerance": reference["global_local_relative_l2_tolerance"],
        "passed": relative_l2 <= reference["global_local_relative_l2_tolerance"],
    }
    print(f"Local/global independent comparison {relative_l2:.6%}", flush=True)
    passed = all(case["passed"] for case in reports.values()) and independent["passed"]
    receipt = {
        "passed": passed,
        "reference_sha256": hashlib.sha256(frozen).hexdigest(),
        "package": str(Path(nbody_uldm.__file__).resolve()),
        "package_version": nbody_uldm.__version__,
        "route": "bundled" if args.checkout is None else "checkout",
        "runtime": {
            "python": sys.version,
            "caller": sys.executable,
            "worker_override": str(args.python) if args.python else None,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "cases": reports,
        "independent_global_local": independent,
    }
    (args.output / "parity.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
