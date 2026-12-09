"""Compare terrestrial constraints and per-body Born responses using local MCP tools."""

import argparse
import asyncio
from datetime import timedelta
from pathlib import Path
import sysconfig

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(server):
    async with stdio_client(StdioServerParameters(command=server)) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(minutes=5)) as client:
            await client.initialize()

            async def call(name, arguments):
                result = await client.call_tool(name, arguments)
                if result.isError:
                    raise RuntimeError(result.content)
                return result.structuredContent

            bounds = await call("compare_terrestrial_recasts", {"mass_eV": 1.0})
            print(f"At {bounds['mass_eV']:g} eV, the recasts below the cooling edge are")
            for row in bounds["rows"]:
                if row["below_cooling"]:
                    print(f"  {row['label']}  {row['sigma_n_cm2']:.3g} cm²  "
                          f"({row['review_status']}, {row['earth_response_validity']})")
            print(bounds["interpretation"])

            forces = await call("check_body_born", {"preset": "core_shell", "coupling": 0.02})
            for incident in ("plane_wave", "bmb"):
                print(f"\n{incident} longitudinal response areas")
                for row in forces[incident]["bodies"]:
                    print(f"  {row['body']}  full {float(row['full_m2']):.4g} m², "
                          f"Born {float(row['born_m2']):.4g} m², "
                          f"full/Born {float(row['full_over_born']):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=str(Path(sysconfig.get_path("scripts")) / "uldm-mcp"))
    asyncio.run(main(parser.parse_args().server))
