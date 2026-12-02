"""Field moments and concentric forces in a boosted Maxwell–Boltzmann halo."""
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral

import numpy as np
from scipy.special import lpmv

from ._bmb.forces import average_force_response, concentric_force_response, four_layer_force_response
from ._bmb.quadrature import BMBQuadrature, bmb_quadrature


__all__ = [
    "BMBQuadrature", "FieldProfile", "MomentFamilies", "SphereMoments",
    "average_force_response", "bmb_quadrature", "concentric_force_response",
    "four_layer_force_response", "sphere_moments",
]


@dataclass
class FieldProfile:
    """Dimensionless field-square excess and its derivative with respect to xi."""
    scattered: np.ndarray
    da_dxi: np.ndarray

    @property
    def total(self):
        coefficients = self.scattered.copy()
        coefficients[0] += 1.
        return coefficients


@dataclass
class MomentFamilies:
    """Each mapping contains one coefficient array per named angular family."""
    vacuum: dict
    scattered: dict
    total: dict


def _series(coefficients, mu, order=0):
    # lpmv includes the Condon–Shortley phase. Terms below |m| are absent.
    return sum((c * lpmv(order, ell, mu)
                for ell, c in enumerate(coefficients) if ell >= order),
               start=np.zeros_like(mu))


@dataclass
class SphereMoments:
    """Requested coefficients, indexed from L=0; omitted observables are None."""
    field: FieldProfile | None
    gradient: dict | None
    wind: MomentFamilies | None
    tensor: MomentFamilies | None
    metadata: dict

    def at_mu(self, mu, *, part="total"):
        """Reconstruct the selected vacuum, scattered or total quantities at cos(theta)."""
        mu = np.asarray(mu, dtype=float)
        if not np.all(np.isfinite(mu) & (np.abs(mu) <= 1)):
            raise ValueError("mu must contain finite values between -1 and 1")
        if part not in ("total", "vacuum", "scattered"):
            raise ValueError("part must be total, vacuum or scattered")
        out = {}
        if self.field is not None:
            if part == "vacuum":
                out["field"] = np.ones_like(mu)
            else:
                out["field"] = _series(getattr(self.field, part), mu)
        if self.gradient is not None:
            if part == "vacuum":
                out["gradient"] = {"r": np.zeros_like(mu), "theta": np.zeros_like(mu)}
            else:
                out["gradient"] = {"r": _series(self.gradient["r"], mu),
                                   "theta": _series(self.gradient["theta"], mu, 1)}
        if self.wind is not None:
            wind = getattr(self.wind, part)
            out["wind"] = {"r": _series(wind["r"], mu), "theta": _series(wind["theta"], mu, 1)}
        if self.tensor is not None:
            tensor = getattr(self.tensor, part)
            plus = _series(tensor["plus"], mu)
            minus = _series(tensor["minus"], mu, 2)
            out["tensor"] = {"rr": _series(tensor["rr"], mu),
                             "rtheta": _series(tensor["rtheta"], mu, 1),
                             "thetatheta": 0.5 * (plus + minus), "phiphi": 0.5 * (plus - minus)}
        return out


def sphere_moments(K, xi, *, boundary, U=None, observables=("field", "gradient", "wind", "tensor"),
                   L_max=5, nk=128, ell_max=None, sigma_ratio=1/sqrt(2), y_max=4.,
                   buffer_scale=10., buffer_offset=3., method="matched", chunk_size=None):
    """Compute selected BMB field moments with a passive probe.

    K=k0*R, xi=r/R>1, U=V*R**2. Use boundary="finite" with U>=0 or
    boundary="dirichlet". L_max (0..5) is the highest output multipole.
    The matched method uses stable exterior functions for both boundaries.
    method="archive" reproduces the historical Dirichlet coefficients and
    their numerical limitations. ell_max defaults to the matched wide cutoff
    or the historical cutoff, respectively. An integer overrides the ceiling.
    nk is the number of
    momentum nodes, y_max the upper limit on k/k0, and sigma_ratio=sigma_k/k0.
    """
    if boundary not in ("dirichlet", "finite"):
        raise ValueError("boundary must be 'dirichlet' or 'finite'")
    if method not in ("matched", "archive") or (method == "archive" and boundary != "dirichlet"):
        raise ValueError("use method='matched', or method='archive' with the Dirichlet boundary")
    if boundary == "finite" and (U is None or not isfinite(U) or U < 0):
        raise ValueError("finite scattering requires a finite nonnegative U=V*R**2")
    if boundary == "dirichlet" and U is not None:
        raise ValueError("supply U only with boundary='finite'")
    if not isfinite(K) or K <= 0 or not isfinite(xi) or xi <= 1:
        raise ValueError("require finite K>0 and exterior xi>1")
    if not isfinite(sigma_ratio) or sigma_ratio <= 0 or not isfinite(y_max) or y_max <= 0:
        raise ValueError("require positive finite sigma_ratio and y_max")
    if not all(isfinite(x) and x >= 0 for x in (buffer_scale, buffer_offset)):
        raise ValueError("the partial-wave buffers must be finite and nonnegative")
    if isinstance(L_max, bool) or not isinstance(L_max, Integral) or not 0 <= L_max <= 5:
        raise ValueError("L_max must be an integer from 0 to 5")
    if isinstance(nk, bool) or not isinstance(nk, Integral) or nk < 4:
        raise ValueError("nk must be an integer >=4")
    L_max, nk = int(L_max), int(nk)
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        chunk_size = int(chunk_size)
    if ell_max is None:
        ell_max = "archive" if method == "archive" else "wide"
    if isinstance(ell_max, str):
        if ell_max not in ("wide", "archive") or (ell_max == "archive" and method != "archive"):
            raise ValueError("ell_max='archive' requires method='archive'; otherwise use 'wide' or an integer")
        ceiling = None
    else:
        if isinstance(ell_max, bool) or not isinstance(ell_max, Integral) or ell_max < L_max:
            raise ValueError("explicit ell_max must be an integer >= L_max")
        ceiling = int(ell_max)
    requested = {observables} if isinstance(observables, str) else set(observables)
    if not requested or requested - {"field", "gradient", "wind", "tensor"}:
        raise ValueError("select one or more of field, gradient, wind and tensor")

    if method == "matched":
        from ._bmb.finite import evaluate
        options = {"U": float(U) if boundary == "finite" else np.inf}
    else:
        from ._bmb import evaluate
        options = {"wide": ell_max == "wide"}
    if chunk_size is not None:
        options["chunk_size"] = chunk_size
    options.update(buffer_scale=buffer_scale, buffer_offset=buffer_offset)
    metadata = dict(K=K, xi=xi, boundary=boundary, U=U, method=method, L_max=L_max, nk=nk,
                    ell_max=ell_max, sigma_ratio=sigma_ratio, y_max=y_max, calculations={})
    result = SphereMoments(None, None, None, None, metadata)
    for kind in ("gradient", "wind", "tensor"):
        selected = bool(requested & {"field", "gradient"}) if kind == "gradient" else kind in requested
        if selected:
            raw, info = evaluate(kind, K, xi, L_max, nk, ceiling, sigma_ratio, y_max, **options)
            metadata["calculations"][kind] = info
            if kind == "gradient":
                if "field" in requested:
                    result.field = FieldProfile(raw["a"], raw["da_dxi"])
                if "gradient" in requested:
                    result.gradient = {"r": raw["b"], "theta": raw["t"]}
            else:
                setattr(result, kind, MomentFamilies(**raw))
    return result
