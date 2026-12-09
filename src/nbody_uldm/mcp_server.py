"""Local stdio interface for the ULDM catalog and force presets."""

import asyncio
from threading import Lock
from typing import Annotated, Any, Literal

from . import __version__


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        if exc.name == "mcp":
            raise SystemExit("Install nbody-uldm with its [mcp] extra to run uldm-mcp.") from None
        raise
    from pydantic import Field

    from .mcp_catalog import TORSION_PRESET, describe_torsion_preset, terrestrial_recasts
    from .mcp_forces import FORCE_PRESETS, body_born, describe_force_preset

    server = FastMCP("ULDM", instructions=(
        f"ULDM package {__version__}. Inspect a preset with describe_preset. "
        "Read uldm://guide for force and catalog conventions."
    ))
    solver_lock = Lock()

    @server.resource("uldm://guide", name="ULDM conventions", mime_type="text/plain")
    def conventions() -> str:
        return (
            f"ULDM {__version__}\n"
            "Mass inputs for the catalog are in eV. Native cross sections are in cm². "
            "The universal dilatonic magnitude assumes equal proton and neutron contact "
            "amplitudes. Read each curve's review and Earth-response fields.\n"
            "Solver lengths are in metres and wave numbers in inverse metres. The "
            "signed plane-wave area is <F_z> / (k² <phi²>_infinity). The BMB area "
            "multiplies the reference incident momentum flux along the boost. "
            "Multiplication by a pressure in pascals gives a force in newtons. "
            "Four-layer differential coefficients use inner minus outer acceleration "
            "and have units m²/kg. Read numerical diagnostics alongside the Born ratios."
        )

    @server.tool()
    def describe_preset(
        preset: Literal["torsion_balance", "core_shell", "SUEP", "SUREF"] | None = None,
    ) -> dict[str, Any]:
        """List the presets or inspect one preset's inputs, conventions and defaults."""
        if preset is None:
            descriptions = [describe_torsion_preset(), *(describe_force_preset(p) for p in FORCE_PRESETS)]
            return {"package_version": __version__, "presets": descriptions}
        description = describe_torsion_preset() if preset == TORSION_PRESET else describe_force_preset(preset)
        return {"package_version": __version__, **description}

    @server.tool()
    def compare_terrestrial_recasts(
        mass_eV: Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)],
    ) -> dict[str, Any]:
        """Compare four published torsion-balance recasts with nucleon cooling at one mass in eV."""
        return {"package_version": __version__, **terrestrial_recasts(mass_eV)}

    def solve_one(preset, coupling, k_m_inv):
        if not solver_lock.acquire(blocking=False):
            raise RuntimeError("Solver busy. Retry after the current force check finishes.")
        try:
            return body_born(preset, coupling=coupling, k_m_inv=k_m_inv)
        except RuntimeError as exc:
            if "Another guarded nbody_uldm calculation is already running" in str(exc):
                raise RuntimeError("Solver busy. Retry after the active package calculation finishes.") from None
            raise
        finally:
            solver_lock.release()

    @server.tool()
    async def check_body_born(
        preset: Literal["core_shell", "SUEP", "SUREF"] = "core_shell",
        coupling: Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)] | None = None,
        k_m_inv: Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)] | None = None,
    ) -> dict[str, Any]:
        """Return signed per-body plane-wave and BMB response areas, Born comparisons and diagnostics."""
        result = await asyncio.to_thread(solve_one, preset, coupling, k_m_inv)
        return {"package_version": __version__, **result}

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
