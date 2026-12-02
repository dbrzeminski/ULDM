"""Fixed-speed wind observable for the two folded-volume MICROSCOPE profiles."""
import json
import math
import sys

from ._execution import checkout_root, run_directory, run_worker


def solve_four_layer(sensor, *, k, d, checkout=None, work_dir, python=sys.executable, lmax=10,
                     order=14, max_step=.11, angular_order=22, born_order=24,
                     mu=tuple(i/25 for i in range(-24,25)), precision_digits=None, timeout=300):
    """Return the guarded four-layer calculation. k is physical m^-1; d is dimensionless.

    The default computes local tensors, material and stress forces, and first Born
    references. Supplying precision_digits selects independent high-precision
    finite-wave and static matching for the cancellation in the differential.
    The eight saved vacuum contours come in cavity, test gap, outer gap and exterior pairs.
    """
    if sensor not in ("SUEP","SUREF"):
        raise ValueError("sensor must be SUEP or SUREF")
    if not (math.isfinite(k) and k>0 and math.isfinite(d) and d>=0):
        raise ValueError("finite k>0 and d>=0 required")
    for name, value, low in (("lmax",lmax,1),("order",order,6),("angular_order",angular_order,8),
                             ("born_order",born_order,8)):
        if type(value) is not int or value<low:
            raise ValueError(f"{name} must be an integer >= {low}")
    if lmax>16 or (precision_digits is not None and
                   (type(precision_digits) is not int or precision_digits<25)):
        raise ValueError("lmax <= 16 and at least 25 precision digits are required")
    mu = [float(x) for x in mu]
    if not mu or not all(math.isfinite(x) and abs(x)<=1 for x in mu):
        raise ValueError("mu must contain polar cosines in [-1,1]")
    if not math.isfinite(max_step) or max_step<=0 or not math.isfinite(timeout) or timeout<=0:
        raise ValueError("positive finite max_step and timeout required")
    root = checkout_root(checkout)
    work = run_directory(work_dir, root, experimental=True)
    problem = dict(sensor=sensor,k=float(k),coupling=float(d),lmax=lmax,order=order,max_step=max_step,
                   angular_order=angular_order,born_order=born_order,mu=mu,precision_digits=precision_digits)
    task = dict(backend="four_layer", work_dir=str(work), problem=problem)
    run_worker(task, root, python, timeout)
    receipt=json.loads((work/"resource.json").read_text())
    if not receipt["source_hashes_unchanged"] or receipt["exception"]:
        raise RuntimeError("Four-layer resource or integrity check failed")
    return json.loads((work/"result.json").read_text())
