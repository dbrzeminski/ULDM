# ULDM MCP candidate verification

On December 9, 2026, an MCP SDK client started the installed `uldm-mcp`
executable over stdio, with its working directory outside the checkout.
The wheel was `nbody_uldm-0.11.0rc1-py3-none-any.whl`. Its SHA-256 was
`35de9e2d7f502580517c4bf018a56ada7aa9be427d95436aaa9b356771fc1e6f`.

## Installation and protocol

The test used macOS 27.2.1 on arm64 and CPython 3.13.9. Two new virtual
environments had system site-packages disabled. Both installed the wheel
from disk with a local dependency wheelhouse. The base installation imported
the package without the MCP SDK. The MCP installation negotiated a session,
listed all three tools and four presets, and read the `uldm://guide`
resource without Matplotlib installed. Both environments passed `pip check`.

The client used MCP SDK 1.30.0, Pydantic 2.14.4, NumPy 2.5.5, SciPy 1.18.1,
mpmath 1.4.1 and psutil 7.2.2. Invalid inputs and an occupied numerical
worker produced MCP tool errors. The same session served a subsequent valid
request. With zero core and shell coupling, the two force channels returned
zero within numerical tolerance and flagged the full/Born ratio as undefined.

All 59 tests passed against the installed base wheel after adding Matplotlib
3.11.2 to that environment. The installed client example also ran from outside
the checkout. All 258 package files and all three installed example scripts
matched the source files byte for byte.

## Torsion-balance comparison

The client retrieved the four Matsumoto et al. recasts and the Olive–Pospelov
free-streaming cooling edge reproduced in the same figure. Native ordinates
below are nucleon cross sections in cm², rounded to three significant figures.
At each mass the client also checked the universal coupling magnitude against
the package conversion for equal proton and neutron contact amplitudes.

| Published curve | 0.5 eV | 1 eV | Setting | Review | Earth response |
|---|---:|---:|---|---|---|
| Roll (1964) | 2.18 × 10⁻⁴⁶ | 4.70 × 10⁻⁴⁵ | Earth-based | Conditional | Incident field assumed |
| Braginskii (1972) | 3.83 × 10⁻⁴⁸ | 5.77 × 10⁻⁴⁷ | Earth-based | Conditional | Incident field assumed |
| Eöt-Wash (1994) | 1.37 × 10⁻⁴⁶ | 1.91 × 10⁻⁴⁵ | Earth-based | Conditional | Incident field assumed |
| Eöt-Wash (2008/2012) | 1.19 × 10⁻⁴⁷ | 1.84 × 10⁻⁴⁶ | Earth-based | Conditional | Incident field assumed |
| Supernova cooling | 6.12 × 10⁻⁴⁶ | 6.12 × 10⁻⁴⁶ | Astro | Estimate | Not applicable |

All four recasts lie below the cooling edge at 0.5 eV. At 1 eV only
Braginskii and Eöt-Wash 2008/2012 do. All five rows retain their source
figure, dataset lineage and pending owner decision from the
[dated review](review/bounds_review_2026-12-01.csv). Its SHA-256 is
`bb515aeae5fdeed391ee2d8c9784612e5924282bf4e3d6ff2ec11fae6e7b9b16`.
At 0.01 eV only Roll and cooling have data. At 1.1 eV all five rows retain
their status and return null ordinates. The comparison assumes the incident
halo at the apparatus. Earth and atmospheric propagation and the measured
harmonic response remain unverified for these recasts.

## Per-body Born comparison

For a plane wave the signed longitudinal area is
`〈F_z〉 / (k² 〈φ²〉∞)`. The boosted Maxwell–Boltzmann (BMB) calculation sums
the node areas with the dipole weights `W[1,j] (k_j/k₀)²` and reports the
area per reference momentum flux. The BMB ratio divides the averaged full
force by the averaged Born force. Each ratio below agrees
with the displayed precision of the [released notebook](../examples/getting_started.ipynb).

| Core–shell coupling | Illumination | Core full/Born | Shell full/Born | Assembly full/Born |
|---:|---|---:|---:|---:|
| 0.02 | Plane wave | 0.9611 | 0.9702 | 0.9691 |
| 0.02 | BMB | 0.969 | 0.978 | 0.977 |
| 0.2 | Plane wave | 0.6846 | 0.7505 | 0.7431 |
| 0.2 | BMB | 0.734 | 0.806 | 0.797 |

The client separately called the installed Python solvers and compared the
individual full and Born areas, differences, ratios and assembly totals
with the MCP responses. It also checked the material and far-field transport
channels. The core–shell preset used `k₀ = 0.25 m⁻¹` and 24 BMB nodes up to
`k/k₀ = 4`.

## Compact SUEP and SUREF

Both four-layer presets used the packaged spherical geometries, universal
coupling `d = 10²¹` and `k₀ R_out = 0.0025`. The full solution used 60
decimal digits, partial waves through `ℓ = 8`, and angular order 16. The
Born reference used the package's coherent, cancellation-safe form factor.
The BMB quadrature had 16 nodes up to `k/k₀ = 6`.

For each sensor and illumination, the client compared all four signed body
areas and their Born counterparts with direct solver calls. The differential
is the inner-minus-outer acceleration divided by the reference momentum
flux, in m²/kg. It comes from the solver's precision-preserving differential
channels. Multiplying by the reference pressure in Pa gives m/s². The
vacuum contours independently resolve both test masses and the combined
payload and bus. The last two components share a material interface.

| Sensor | Illumination | Material differential (m²/kg) | Contour differential (m²/kg) | Born differential (m²/kg) |
|---|---|---:|---:|---:|
| SUEP | Plane wave | −1.669613 × 10⁻¹⁴ | −1.669613 × 10⁻¹⁴ | +1.644322 × 10⁻¹⁷ |
| SUEP | BMB | −2.972774 × 10⁻¹⁴ | −2.972774 × 10⁻¹⁴ | +1.218162 × 10⁻¹⁶ |
| SUREF | Plane wave | −2.747387 × 10⁻¹⁴ | −2.747387 × 10⁻¹⁴ | +1.649708 × 10⁻¹⁷ |
| SUREF | BMB | −4.897701 × 10⁻¹⁴ | −4.897701 × 10⁻¹⁴ | +1.222153 × 10⁻¹⁶ |

The material and contour differentials agreed within the preset tolerance
of 10⁻³⁵ m²/kg plus 10⁻⁸ times the larger magnitude. All per-body and assembly
consistency diagnostics passed at the tabulated benchmarks. Born gives the
opposite sign for the differential in both geometries at this coupling.
These coefficients describe a prescribed incident field and a spherical
spacecraft model.

## Repeating the wheel check

Save the absolute checkout path, then run in a fresh temporary directory.
Set `asset_dir` to the absolute directory containing the wheel and its
`SHA256SUMS` file. These commands require Python 3 and a POSIX shell.

```sh
repo_dir="$(pwd -P)"    # run from the candidate checkout
asset_dir=/absolute/path/to/v0.11.0rc1
(cd "$asset_dir" && shasum -a 256 -c SHA256SUMS)
qa_dir="$(mktemp -d)"
cd "$qa_dir"
python3 -m venv client
client/bin/python -m pip install "$asset_dir/nbody_uldm-0.11.0rc1-py3-none-any.whl[mcp]"
client/bin/python -m pip check
client/bin/python -I "$repo_dir/tests/check_mcp_wheel.py" --server "$qa_dir/client/bin/uldm-mcp"
client/bin/python -I "$qa_dir/client/share/nbody-uldm/examples/mcp_client.py"
python3 -m venv base
base/bin/python -m pip install "$asset_dir/nbody_uldm-0.11.0rc1-py3-none-any.whl[plotting]"
base/bin/python -I -c 'import importlib.util, nbody_uldm; assert importlib.util.find_spec("mcp") is None'
base/bin/python -I -m unittest discover -s "$repo_dir/tests" -p 'test_*.py'
```

The direct Python checks use the same installed numerical kernels as the
server. They test the scientific quantities exposed through MCP and their
normalization. The notebook benchmarks and comparisons between independent
force estimators provide additional checks at the stated parameter values.
