"""Numerical adapters for the archived Dirichlet sphere field moments."""

from math import ceil

import numpy as np


def evaluate(
    kind, K, xi, L, nk, ell_max, sigma_ratio, y_max, *, wide=False,
    quadrature_backend=None, panel_order=64, chunk_size=8192,
    buffer_scale=10.0, buffer_offset=3.0, memory_cap_mb=512.0,
):
    """Return dimensionless archived coefficients and effective settings.

    The gradient path also returns the scalar field-square excess and its
    radial derivative. Wind and tensor paths each return vacuum, scattered
    correction, and total arrays indexed by output multipole order.
    """
    if wide and ell_max is not None:
        raise ValueError("Choose the wider cutoff policy or an explicit ell_max")
    if wide:
        edge = y_max * K
        ell_max = ceil(edge + buffer_scale * edge ** (1.0 / 3.0) + buffer_offset) + L
    if ell_max is not None and ell_max < L:
        raise ValueError("ell_max must be at least the maximum output multipole L")

    if kind == "gradient":
        from . import high_k_phase_shift_riccati_v3b as gradient

        if quadrature_backend is None:
            quadrature_backend = "composite" if nk % panel_order == 0 else "numpy"
        config = gradient.PhaseShiftRiccatiV3bConfig(
            radius_ratio=xi, sigma_ratio=sigma_ratio, y_max=y_max, panel_order=panel_order,
            quadrature_backend=quadrature_backend, chunk_size=chunk_size,
            buffer_scale=buffer_scale, buffer_offset=buffer_offset,
        )
        # The archive's gradient entry point requires at least one L >= 1.
        requested = tuple(range(1, max(L, 1) + 1))
        archive_default = gradient.default_l_sum_max(K)
        if ell_max == 0:
            raise ValueError("The archived gradient path requires ell_max >= 1")
        upper = max(archive_default, max(requested)) if ell_max is None else ell_max
        nodes_per_chunk = nk if chunk_size is None else min(nk, chunk_size)
        estimate = gradient.estimate_chunked_table_memory_bytes(K, nodes_per_chunk, l_sum_max=upper)
        if estimate > memory_cap_mb * 1024**2:
            raise MemoryError("Dirichlet gradient table exceeds the memory limit; reduce chunk_size")
        row = gradient.partial_wave_multipoles_v3b(
            K, nk=nk, l_sum_max=ell_max, config=config, multipoles=requested,
        )
        raw = {
            "a": np.asarray([row["a0_scattered"], *(row[f"a{n}"] for n in range(1, L + 1))]),
            "da_dxi": np.asarray([row[f"da{n}_dx"] for n in range(L + 1)]),
            "b": np.asarray([row[f"b{n}"] for n in range(L + 1)]),
            "t": np.asarray([0.0, *(row[f"t{n}"] for n in range(1, L + 1))]),
        }
        if row["status"] != "ok":
            raise ArithmeticError("Archived Dirichlet gradient evaluator returned nonfinite coefficients")
        coefficient_keys = {"a0_scattered", "da0_dx", "b0"}
        for order in requested:
            coefficient_keys.update((f"a{order}", f"da{order}_dx", f"b{order}", f"t{order}"))
        metadata = {key: value for key, value in row.items() if key not in coefficient_keys}
        metadata.update(
            monopole_l_sum_max=archive_default if ell_max is None else ell_max,
            active_order_rule="ell - 1 <= Ky + buffer_scale * (Ky) ** (1/3) + buffer_offset",
            normalization="field square relative to homogeneous BMB field square",
        )
    elif kind in ("wind", "tensor"):
        if quadrature_backend not in (None, "legendre", "numpy"):
            raise ValueError(f"The archived {kind} evaluator uses NumPy Gauss-Legendre quadrature")
        if ell_max is None:
            ell_max = max(int(4.0 * K + 3.0), L)
        kwargs = dict(
            xi=xi, sigma_ratio=sigma_ratio, y_max=y_max, L_max=L, nk=nk, l_sum_max=ell_max,
            buffer_scale=buffer_scale, buffer_offset=buffer_offset,
        )
        if kind == "wind":
            from . import dm_wind_thin_born_force as wind

            # The current code keeps six complex-valued radial arrays in memory.
            if 6 * 16 * (ell_max + 1) * nk > memory_cap_mb * 1024**2:
                raise MemoryError("Dirichlet wind table exceeds the memory limit; reduce nk or ell_max")
            result = wind.evaluate_thin_born_force_multipoles(K, wind.MomentumCurrentConfig(**kwargs))
            families = ("r", "theta")
        else:
            from . import dm_wind_pressure_tensor_v3 as tensor

            result = tensor.evaluate_pressure_tensor_multipoles_v3(
                K, tensor.PressureTensorV3Config(
                    **kwargs, chunk_size=chunk_size, memory_cap_mb=memory_cap_mb,
                ),
            )
            families = tensor.PRESSURE_FAMILIES
            skipped = result.metadata["skipped_families"]
            if skipped:
                safety = {family: result.metadata["family_safety"][family] for family in skipped}
                raise ArithmeticError(f"Archived Dirichlet tensor skipped these families: {safety}")

        raw = {
            part: {family: getattr(result, f"{part}_{family}") for family in families}
            for part in ("vacuum", "scattered", "total")
        }
        if any(not np.isfinite(arr).all() for group in raw.values() for arr in group.values()):
            raise ArithmeticError(f"Archived Dirichlet {kind} evaluator returned nonfinite coefficients")
        metadata = dict(result.metadata, quadrature_backend="numpy_legendre")
        if kind == "wind":
            metadata.pop("response_weight", None)
            metadata.pop("force_reweighting", None)
            if L == 0:
                metadata.pop("Q_vac", None)
            metadata.update(normalization="rho_DM * v0^2", current_momentum_weight="y")
            metadata["incident_sector"] = "vacuum addback on the same momentum grid"
        metadata.pop("k0R_earth", None)
        metadata.pop("R_convention", None)
        metadata["active_order_rule"] = "ell <= Ky + buffer_scale * (Ky) ** (1/3) + buffer_offset"
    else:
        raise ValueError(f"Unknown field moment kind: {kind}")

    metadata.update(
        K=K, xi=xi, L_max=L, sigma_ratio=sigma_ratio, y_max=y_max,
        buffer_scale=buffer_scale, buffer_offset=buffer_offset,
    )
    return raw, metadata
