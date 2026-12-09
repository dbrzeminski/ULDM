# ULDM

ULDM supplies scalar-wave scattering and force solvers for isolated,
separated, and concentric spherical bodies, boosted Maxwell–Boltzmann (BMB)
field moments and per-body forces, spherical MICROSCOPE wind models, and an
optional parameter-space plotting module. Solver code and geometry tables are
included in the wheel.

## Local MCP server (0.11.0rc1)

Install the candidate wheel into a Python environment with its MCP extra.
From the directory containing the wheel and checksum, run

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install './nbody_uldm-0.11.0rc1-py3-none-any.whl[mcp]'
command -v uldm-mcp
```

From a checkout of this branch, `python -m pip install '.[mcp]'` installs
the same entry point. Configure a local stdio client with the absolute path
printed for `uldm-mcp`. For a client using the `mcpServers` convention,
the entry looks like this:

```json
{"mcpServers": {"uldm": {"command": "/absolute/path/to/venv/bin/uldm-mcp"}}}
```

| Tool | Example input | Result |
|---|---|---|
| `describe_preset` | `{"preset":"SUEP"}` | Geometry, material order, units, coupling definition, defaults, supported input ranges and numerical settings. Omit the preset to list all four. |
| `compare_terrestrial_recasts` | `{"mass_eV":1.0}` | Four published wind recasts and the nucleon cooling edge, with native cross sections, mapped universal coupling magnitudes, source figures, shared dataset IDs, and Earth-response and review status. |
| `check_body_born` | `{"preset":"core_shell","coupling":0.02,"k_m_inv":0.25}` | Signed plane-wave and BMB response areas for each body and the assembly, Born comparisons, and material, contour and transport checks. SUEP and SUREF also return the compact inner-minus-outer differential. |

At 1 eV the Braginskii and Eöt-Wash 2008/2012 recasts fall below the
free-streaming cooling estimate. At 0.5 eV all four do. The terrestrial
curves assume the incident halo at the apparatus. Earth and atmospheric
propagation and the detector response at the measured harmonic remain
unverified across the curves. Unavailable data retain their review fields.

Forces are reported as longitudinal response areas in m². Multiply the
area by the reference incident momentum flux in Pa to obtain newtons.
Four-layer acceleration differences are in m²/kg per reference pressure.
Numerical force results use decimal strings to retain precision through JSON.
A null ratio carries its reason. The resource `uldm://guide` explains the
conventions. A force request uses a temporary work directory and runs one
solver at a time. If the guard reports a busy solver, retry once the active
calculation finishes.

Run the [Python client example](examples/mcp_client.py) with the same
environment to exercise both comparisons. The wheel also installs that
example in `share/nbody-uldm/examples/mcp_client.py` inside the environment.
The [candidate verification record](docs/MCP_VERIFICATION.md) gives the tested
versions, checks, and numerical comparisons.

## Install and run

Use Python 3.10 or later. From the root of the clone, create an environment and install the package with its plotting dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[plotting]'
```

For the archived v0.10.0 wheel, download the wheel and its companion `SHA256SUMS` into the same directory. With your environment activated, run these commands from that directory.

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install './nbody_uldm-0.10.0-py3-none-any.whl[plotting]'
```

For either installation, keep the repository's notebook and `docs/review/` together. From the clone root, use the same environment to install and start Jupyter, then choose the **N-body ULDM** kernel.

```sh
python -m pip install jupyterlab ipykernel
python -m ipykernel install --sys-prefix --name nbody-uldm --display-name 'N-body ULDM'
python -m jupyterlab examples/getting_started.ipynb
```

The [getting-started notebook](examples/getting_started.ipynb) compares plane-wave and boosted Maxwell–Boltzmann forces, checks the Born force on each body, and computes atmospheric screening. Its photon figure identifies 20 selected curves through 1 eV. A separate universal-coupling panel compares four terrestrial torsion-balance recasts with the nucleon supernova cooling edge. The Earth-response qualification is printed below the plot. The [dated review table](docs/review/bounds_review_2026-12-01.csv) gives the scientific review status, owner decision, Earth response and dataset lineage for each entry. The general plotting API uses its own catalog defaults. To reproduce either notebook figure use the explicit IDs in the example.

The [collaborator manual](docs/nbody_uldm_manual_v0_10_0.pdf) covers the API, normalization conventions, and worked examples. Its [editable TeX source](docs/nbody_uldm_manual_v0_10_0.tex) builds with `latexmk -pdf` from `docs/`. See [verification](docs/VERIFICATION.md) for the tested installations and [source credits and distribution status](docs/PROVENANCE.md) before sharing the package.

To run the ordinary tests from the clone root, use the same Python environment.

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

The optional `tests/standalone_parity.py` takes a separately supplied frozen reference JSON and a fresh output directory. Use `python tests/standalone_parity.py --help` for its arguments.

This example gives the axial force on an isolated sphere of radius 1 m and
potential step 4 m⁻² under a unit-amplitude plane wave.

```python
from nbody_uldm import PlaneWave, Problem, Sphere, solve

sphere = Sphere(center=(0, 0, 0), radius=1.0, potential=4.0)
wave = PlaneWave((0, 0, 1))
problem = Problem((sphere,), k=0.2, waves=(wave,))
result = solve(problem, "analytic_sphere")
print(result.forces[0][0])  # (0.0, 0.0, approximately 0.13278)
```

## Separated spheres

`solve(problem, backend)` returns Cartesian force vectors indexed as
`result.forces[sphere][incidence][xyz]`. Lengths are in metres, the common wave
number is in inverse metres, and each sphere has a real nonnegative step in
effective mass squared in inverse square metres. The boundary condition is
outgoing in free space. Each incident direction is evaluated separately with
unit amplitude. Forces retain the research solvers' amplitude-squared
normalization.

- `analytic_sphere` computes the transport force for one sphere and projects it along the incident direction.
- `local_spheres` solves for one to three equal spheres of radius 1 m with equal potential steps and centers sorted along the z axis. It supports wave numbers from 10⁻⁶ to 0.8 m⁻¹ and potential steps up to 10⁸ m⁻².
- `global_multipole` uses a common radial multipole expansion for separated spheres. Supply an explicit inner radius and a fresh output directory. The solver writes its angular cache and diagnostics there.

For example, these calls compare two independent solutions for the same pair:

```python
from nbody_uldm import PlaneWave, Problem, Sphere, solve

pair = Problem((Sphere((0, 0, -1.5), 1, 4), Sphere((0, 0, 1.5), 1, 4)),
               k=0.2, waves=(PlaneWave((0, 0, 1)),))
local = solve(pair, "local_spheres")
global_result = solve(pair, "global_multipole", inner_radius=0.4, work_dir="pair-run-01")
print(local.forces, global_result.forces)
```

## Concentric bodies

`solve_concentric` takes a solid core, vacuum gap and material shell under one
unit-amplitude plane wave along positive z. Its coupling multiplies both
potential steps. Supply at least one contour strictly in the gap and one
strictly outside the shell. Tensor samples use Cartesian components at phi=0
and the supplied polar cosines.

```python
from nbody_uldm import ConcentricGeometry, solve_concentric

target = ConcentricGeometry(core_radius=1.0, shell_inner_radius=1.4, shell_outer_radius=2.0,
                            core_potential=0.5, shell_potential=0.8)
result = solve_concentric(target, k=0.25, coupling=0.02, contours=(1.15, 2.2),
                          mu=(-0.5, 0, 0.5), work_dir="core-shell-run-01")
print(result["forces"])  # Cartesian forces on core, shell, and total assembly
```

The result includes local stresses, contour and material-interface forces,
the exterior transport force, and an independent first-Born reference.
The complete dictionary is also written to `result.json`.

## Four-layer MICROSCOPE wind response

`solve_four_layer` selects the bundled folded-volume spherical SUEP or SUREF
geometry. Both test masses, the apparatus, and the spacecraft bus scatter
the same incident plane wave. The signed differential uses inner minus outer
acceleration with density-times-volume inertial masses. The returned wind
response is for one wave number and direction.

```python
from nbody_uldm import solve_four_layer

result = solve_four_layer("SUEP", k=0.5, d=1e24, work_dir="suep-run-01")
print(result["Q_contour"])  # Differential per incident intensity and k², in m²/kg
```

The default calculation includes Cartesian stress at eight contours, material
and stress-derived forces, and first-Born checks. Set `precision_digits=60`
to use independent high-precision finite-wave and static partial-wave
matching. The two modes retain their respective result fields.

## Atmospheric screening and the horizontal wind current

The positive quadratic photon benchmark uses a uniform Earth and an exponential
atmosphere. In `nbody_uldm.atmosphere`, heights and radii are in metres and
`mass_eV` is the scalar rest energy. The default halo has Galactic Maxwellian
speed scale 220 km/s, laboratory boost 232 km/s, Galactic escape speed
544 km/s and far-field energy density 0.40 GeV/cm³.

```python
from nbody_uldm.atmosphere import (
    atmospheric_moments, fractional_alpha_shift, free_wind_pa,
    gradient_acceleration, static_field,
)

B, dB_dh = static_field(1e14, heights_m=(1., 10.))
moments = atmospheric_moments(1e-14, 1e14, heights_m=(1., 10.))
mean_shift = fractional_alpha_shift(1e-14, 1e14, moments.S0)
accel_inward = gradient_acceleration(1e-14, 1e14, moments.J0)
horizontal_current_pa = moments.wind_pa
print(horizontal_current_pa / free_wind_pa())
```

`S0, S1` are scalar intensity orientation multipoles about the mean incident
momentum. The archived study used the opposite polar axis (the laboratory
velocity), so its odd scalar multipoles have the opposite sign. `J0, J1` are
outward radial derivatives per metre. For comparison to `sphere_moments`,
multiply its dimensionless radial gradient by −1/R. `ProbeSphere` sets the
test sphere's radius, density and photon charge. The external gradient drives
the leading local, static, isolated-sphere acceleration.

`wind_pa` is the total speed-weighted current along a horizontal asymptotic
wind. Its pressure units follow from multiplying the dimensionless moment by
the halo mass density and the square of the speed scale. The direction, speed
weight and normalization also apply to `free_wind_pa()`. At fixed inputs,
vary `order`, `ell_extra` and the per-speed `handoff` to assess convergence.
The reported omission bounds cover strongly evanescent spherical modes only.
A model mask and additional current-specific convergence tests are applied by
[the contour example](examples/atmospheric_wind.py). The wheel supplies the
same example under `share/nbody-uldm/examples/` in the installation prefix.

## Vertical wind at the two poles

```python
from nbody_uldm.atmosphere import vertical_wind

result = vertical_wind(1e-12, 1e12, heights_m=(1., 10.))
print(result.orientations, result.heights_m)
print(result.total_pa)  # Pa, positive outward at either site
print(result.spherical_pa[:, 1] - result.spherical_pa[:, 0])
```

The first row has the asymptotic wind directed down toward the surface. In
the second row it is directed up from below. The planar contribution has
identical values at all heights. The spherical contribution contains the
height dependence. The returned bounds include mode omissions and numerical
kernel estimates; use quadrature refinement and a varied spherical–planar
split to assess the total and the height difference. The contour example,
`share/nbody-uldm/examples/vertical_wind.py`, performs those checks.

## BMB forces on concentric bodies

Run [the four-layer example](examples/bmb_four_layer.py) with an explicit fresh
output path.

```sh
python examples/bmb_four_layer.py SUEP suep-bmb-example-01
```

`bmb_quadrature` returns `y=k/k0`, radial quadrature weights, Gaussian
angular weights indexed by Legendre order, and the actual settings. The
boost axis points along the mean velocity in the apparatus frame.
`quadrature.wave_numbers(k0)` returns the wave numbers in inverse metres.
The default speed interval is `0 < y < 4` with one-dimensional dispersion
`sigma_ratio=1/sqrt(2)`. Change `nk` and `y_max` separately to assess the
momentum resolution and the excluded tail. A narrower distribution can
require more nodes. The weights retain the original Gaussian normalization.

`average_force_response` accepts a callable of the physical wave number or a
sequence of precomputed named responses in node order. It weights each
`F_norm/k²` channel by `W[1] * y²`. The `L=1` weight already projects
the propagation direction onto the boost axis. A supplied `pressure` in Pa
represents `rho_DM * v0²` and gives forces in N. For acceleration channels,
include the division by the inertial mass when supplying the response. The
results are decimal values so the two test-mass averages can be subtracted
with the intended precision. The base BMB weights are shared with the
matched single-sphere calculation.

`four_layer_force_response` adapts the dictionary returned by
`solve_four_layer`. `force_1` through `force_4` follow the material layer
order, and their `born_` counterparts include the quadratic coupling factor.
`Q` is the signed material differential, `Q_contour` uses the vacuum
traction, and `Q_born` uses the cancellation-safe coherent Born expression.
Choose high-precision matching for a compact differential. The adapter
preserves the separate high-precision body accelerations and signed
node-level differentials. If subtracting two averages outside the API,
use a `decimal.localcontext()` with sufficient precision.

`concentric_force_response` similarly returns `force_core`, `force_shell`,
`force_total`, and the per-body Born responses. Supply `k_m_inv` in physical
inverse metres using the same length calibration as the solver input. For
acceleration and the signed core-minus-shell differential, pass a
`masses_kg` mapping containing the two inertial masses.

## Field and moments around one sphere

`nbody_uldm.bmb.sphere_moments` evaluates the exterior field of a uniform sphere
in a shifted isotropic Gaussian momentum distribution. The polar axis points
along its mean momentum. Supply `K=k0*R`, `xi=r/R > 1`, and either
`boundary="dirichlet"` (zero field at the sphere surface) or
`boundary="finite", U=V*R**2`, where the real potential step is nonnegative.
Test-body response factors can be applied downstream.

```python
from nbody_uldm.bmb import sphere_moments

moments = sphere_moments(1.0, 1.15, boundary="finite", U=0.7)
print(moments.field.total)                   # Legendre coefficients, L=0 through 5
print(moments.at_mu(0.37)["gradient"])      # radial and polar components
print(moments.wind.scattered["r"])          # change relative to homogeneous wind

hard = sphere_moments(1.0, 1.15, boundary="dirichlet", observables="field")
print(hard.at_mu([0.0, 1.0])["field"])       # equator and positive polar axis
```

For a plane wave of unit incident amplitude write the total wave as ψ
and let D = R∇ be the dimensionless spatial derivative. Angle brackets denote
the BMB momentum average. All returned quantities are dimensionless.

| Observable | Quantity | Coefficient families |
|---|---|---|
| `field` | ⟨\|ψ\|²⟩, normalized to one in vacuum | `scattered` is the field-square excess, `total` includes the unit monopole, and `da_dxi` differentiates the coefficients |
| `gradient` | −D⟨\|ψ\|²⟩. Divide by R for a derivative per unit length. | `r`, `theta` |
| `wind` | ⟨y Im(ψ* Dψ)⟩/K, with y=k/k0 | `r`, `theta` |
| `tensor` | Re⟨(Dᵢψ)* Dⱼψ⟩/K², the spatial-gradient tensor in an orthonormal spherical frame | `rr`, `rtheta`, `plus` = θθ + φφ, `minus` = θθ − φφ |

Wind and tensor expose `vacuum`, `scattered` (the full correction, including
interference), and `total`. The archive uses units of ρ_DM v₀² for these
moments. Its wind convention includes the extra speed weight y and sets the
probe response weight to one. The tensor vacuum uses the full analytic BMB
average. The wind vacuum and all scattered corrections use the chosen momentum
interval. With U=0 every scattered correction vanishes.

`at_mu(cos_theta, part="total")` reconstructs the requested field and local
components. The angular basis uses ordinary Legendre polynomials for the scalar,
radial, and tensor trace families, and associated Legendre polynomials with the
Condon–Shortley phase for the polar vectors and rθ (order 1) and the transverse
difference (order 2). Reconstruction retains the selected multipoles through
`L_max` (0–5). Higher physical multipoles can contribute to the pointwise field.

The default `method="matched"` evaluates stable spherical functions. The finite
solver matches the field and radial derivative at the interface for propagating,
threshold and evanescent interior waves. For 0 < U ≤ 10⁻⁸ and U < 10⁻³(Ky)²,
it uses the leading weak-step term in the real scattering ratio to avoid
cancellation. Near threshold it uses the full matching equations.
The exact Dirichlet boundary uses the same exterior moment calculation.
For historical comparisons, `method="archive", boundary="dirichlet"` selects
the original gradient V3b, wind and tensor V3 algorithms. This matters for even
field and gradient multipoles. At K=1 and ξ=1.15 the historical gradient
recurrence loses accuracy at large partial-wave order. Independent angular
integration agrees with the matched solution at this point.

The default momentum interval is 0 < y < 4 with `sigma_ratio=sigma_k/k0=1/sqrt(2)`
and `nk=128` Gauss–Legendre nodes. Set `y_max` for the tail of the chosen
dispersion and increase `nk` to check integration accuracy. A finite sphere at
K=10, ξ=1.15 and U=100, for example, changes its radial gradient coefficients
by up to 0.0050 from 128 to 256 nodes and by less than 5×10⁻¹² from 2048
to 4096 nodes. `ell_max` caps internal partial waves independently of the output
`L_max`. The matched solver keeps scattered orders through the smaller of
`ell_max` and the per-node bound `floor(K*y + buffer_scale*cbrt(K*y) + buffer_offset)`,
with defaults 10 and 3, and includes the incident partners needed to form
each moment. For convergence checks vary the ceiling, buffer and momentum
grid separately. `chunk_size` limits the matched solver’s radial batch size.
`metadata["calculations"]` records the actual settings and tensor families.

## Execution and reproducibility

- The force solvers run in a separate interpreter with numerical threads set
  to one. The default is the calling interpreter. Their three public functions
  accept `python=` to select another interpreter with the numerical libraries.
- For guarded runs choose a **fresh output directory** with an existing parent
  outside the installed package. Repeated runs require new names. A shared
  per-user lock serializes guarded package calls across output locations and
  both solver routes.
  The worker monitors RSS with a 4.3 GB stop threshold. Each completed run
  records elapsed time, peak RSS, and source/input integrity. Core–shell and
  four-layer runs also write their full numerical results.
- The installed run guard uses POSIX facilities on macOS and Linux. Standalone
  verification for this release was performed on macOS arm64. Linux runtime
  verification is pending. Guarded runs require one of those two platforms.
- To use the original numerical code from a research folder, explicitly pass
  `checkout="/path/to/N-body_ULDM"`. That mode uses the original research
  output rules and also acquires its original project lock. Omitting the argument always selects the
  bundled implementation.
- The distribution includes `nbody_uldm/_solvers/SOURCES.json`, recording
  each incorporated source file, research version, original SHA-256, and
  package adaptations. The model inputs have a separate provenance record in
  `nbody_uldm/_solvers/inputs/`.
- BMB moments run in the calling interpreter and return arrays in memory.
  `nbody_uldm/_bmb/SOURCES.json` records the source ZIP, member hashes and
  adaptations for historical replay and angular coefficients.

## Parameter-space plots

`nbody_uldm.plotting` draws tabulated curves using Matplotlib. It works from an
installed package without a solver checkout. The optional dependency group is
`plotting` (install the supplied wheel with
`python -m pip install './nbody_uldm-0.10.0-py3-none-any.whl[plotting]'`).

```python
from nbody_uldm.plotting import available_panels, panel_info, plot_csv, plot_parameter_space

print(available_panels("quadratic"))
info = panel_info("quadratic", "photon")
print(info["curves"]["recast"]["source"])

fig, ax = plot_parameter_space(order="quadratic", coupling="photon")
# Optionally overlay a CSV with mass_eV,d in this panel's convention.
# plot_csv(ax, "my_photon_result.csv", label="My result", color="crimson")
# ax.legend()
fig.savefig("photon.pdf")
```

The six available `quadratic` panels are `universal`, `photon`, `electron_mass`,
`gluon`, `average_light_quark_mass`, and `quark_mass_difference`. The catalog
also recognizes the `linear` order. Its initial set of panels is empty.
The universal Fig. 2 includes the joint recast, statistical full-signal
projection, revisited LAGEOS-II sensitivity, BBN approximation and SN1987A
estimate. The five individual-coupling panels in Figs. 5–6 of
arXiv:2606.28491v1 use screened gradient-only recasts and forecasts, with
separate low-mass approximations. Each panel includes its own BBN and SN1987A
comparisons where supplied.

By default each panel shows its entire current catalog in the paper's axis
range. Use `curves="paper"` for the original selection or pass curve IDs such
as `curves=["bbn", "recast"]` for the photon panel. Get the IDs from
`panel_info(order, coupling)["curves"]`. Set `xlim=(min_eV, max_eV)` and
`ylim=(min_d, max_d)` in the plot call to frame a new result. The optional
top axis uses the panel's stated mass-to-`kR` conversion.

### Published constraints through 1 eV

Use `plot_constraints` for an extended mass range and a selectable quadratic
dilatonic coupling. The default is the positive universal branch. Select a
single operator with `photon`, `electron_mass`, `gluon`, `average_light_quark_mass`,
or `quark_mass_difference`. Each single-operator plot sets the other four
coefficients to zero. A published isoscalar nucleon cross section appears on the
universal plot under the mass-density approximation. Its sign is undetermined
by the cross section, and its force interpretation assumes the source's incident
field and perturbative response.

```python
from nbody_uldm.plotting import available_constraints, constraint_data, plot_constraints

fig, ax = plot_constraints()
fig, ax = plot_constraints(coupling="photon", include=["photon_sn1987a", "photon_hb"])
fig, ax = plot_constraints(
    ordinate="native",
    include=["fu_suep_with_housing", "fu_suref_with_housing",
             "matsumoto_eot_wash_2008_2012", "matsumoto_sn_cooling"],
)
curves = available_constraints("photon")  # omit the filter to include native-only results
citation = curves["photon_hb"]["source"]
values = constraint_data("photon_hb", coupling="photon")
```

The extended view uses the housing-inclusive spin-frequency fits for SUEP and
SUREF, the four torsion-balance recasts, and the published nucleon-cooling
and wake-force comparisons. The photon view uses Gan et al.'s three
free-streaming cooling edges. The legacy photon SN estimate uses the same
event and can be selected explicitly. Forecasts, screening thresholds and other
geometry variants can also be selected by ID. Each entry documents its role,
extraction and assumptions. In native mode, select entries sharing one
physical ordinate. For example, `brax_pair_stanford` and `brax_pair_iupui`
can be plotted together in inverse GeV. Supply `ax`, `xlim` and `ylim` for
an existing figure or a different display window.

`constraint_data` returns mass arrays in eV and either one ordinate or the
lower and upper edges for each segment. It also returns the shading direction
and excluded side where specified. To translate numbers for a single operator,
use `convert_ordinate(mass_eV, values, source="sigma_n_cm2", target="abs_d_n")`.
Its supported nucleon conventions include the microscopic cross section, the
operator scale and inverse scale in GeV units, and the magnitude of the
free-nucleon dilatonic coefficient. The photon scale and photon dilatonic
magnitude form a separate pair. The plotter applies only the mappings recorded
for the chosen experimental result. See [sources and normalization](PLOTTING_SOURCES.md).

### Add a curve from CSV

For a one-off comparison, pass the file directly to `plot_csv` as above.
For a persistent addition, place the CSV in
`src/nbody_uldm/plotting/data/<order>/<coupling>/` and add an entry to
`curves` in the adjacent `panel.json`. The entry key is the CSV filename
without its extension. An explicit `file` field can override that filename.
For example, an entry for `my_experiment.csv` could be

```json
"my_experiment": {
  "label": "My experiment",
  "role": "bound",
  "source": "Paper, version, figure or table, and assumptions",
  "color": "tab:purple"
}
```

Supply the mass in eV and the coupling in the convention identified by the
panel. These panels use positive dimensionless values and logarithmic axes.

| CSV columns | Geometry | Available `fill` |
|---|---|---|
| `mass_eV,d` | Sampled line | `none` (default), `above`, `below` |
| `mass_eV,lower,upper` | Two contour edges | `none`, `between` |
| `d` | One constant threshold, one data row | `none`, `above`, `below`. Supply `mass_range_eV` as two endpoints. |

Masses must increase within each contiguous segment. Use `NaN` or an empty
coupling cell for a gap, or change the optional `segment` column at a break.
The renderer draws interval edges independently and shades between them only
where both exist. Above/below shading extends to the axes limits at draw time.
Record the applicable mass range, sign, interpretation and any source-unit
conversion in the catalog. Leave the panel's `paper_curves` selection fixed
when adding later comparisons.

To add a new coupling panel, create the same directory under `linear/` or
`quadratic/` and use an existing `panel.json` as a template. Set its own
`ylabel`, convention, mass and coupling limits, curve entries and selection.
Omit `kR_per_eV` to omit the top axis. The loader discovers the new panel by
its directory. The bundled [curve provenance](PLOTTING_SOURCES.md) describes
how the initial catalog was extracted.

### Shared observations and forecasts

`available_constraints` accepts a coupling and optional `dataset`, `observable`,
`analysis` and `kind` filters. Each result carries its direct dataset identifiers,
parent datasets, observable, analysis and publication role. A parent query finds
different uses of the same mission or map family. Statistical combinations
require the underlying likelihoods and correlations.

```python
from nbody_uldm.plotting import available_constraints, plot_constraints, projection_index

mission = available_constraints(dataset="microscope_final")
ep = available_constraints("photon", dataset="microscope_final",
                           observable="ep_differential_acceleration")
fig, ax = plot_constraints("photon", selection="all_analyses")
fig, ax = plot_constraints("photon", selection="projections")
forecasts = projection_index()  # availability is tabulated or reference_only
```

The representative view includes published limits and identified estimates.
Higgs-portal EP fits and cold-halo pair-force recasts are available on their
native axes. A native source curve retains its full published mass range.
The extended dilatonic display ends at 1 eV by default. The six paper presets
are available through `plot_parameter_space`. For the Sherrill clocks the
package applies its factor of two in the response to the constants. For Kasuya
the catalog first matches the published photon emissivity to the two-photon
event rate. Numeric `physical_annihilation_cm3_s` conversions use the physical
self-conjugate rate directly.

### Pulsar timing, clocks, light elements and electron cooling

Version 0.8.0 adds Gan's observed NANOGrav 12.5-year results, Hees's signed
terrestrial curves, the Banerjee and Delaunay laboratory recasts, numerical
BBN contours and Day's SN1987A electron cooling edge. The installed wheel
contains the numerical data. The [third-pass report](docs/review/catalog_pass3.pdf)
and [inventory](docs/review/catalog_pass3_inventory.csv) document their checks.

```python
from nbody_uldm.plotting import available_constraints, constraint_data, plot_constraints

fig, ax = plot_constraints("photon")
pta = available_constraints(dataset="nanograv", kind="constraint")
affected = available_constraints(dataset="nanograv", kind="applicability")
clocks = available_constraints(dataset="kennedy_2020_atom_cavity")
fig, ax = plot_constraints(ordinate="native", include="hees_rb_cs_photon_negative")
edge = constraint_data("day_electron_sn1987a", coupling="electron_mass")
```

The PTA mock is returned by the projections view. Native Hees negative-branch
curves store the magnitude of the signed edge. The default view includes the
verified Rb/Cs and finite-wavelength-limited Be/Ti results. The Dy, Banerjee
and Delaunay recasts remain accessible by ID and in compatible all-analysis
views. Delaunay's published mass coordinate is preserved. BBN results may
have several branches at the same mass. Request the segments from
`constraint_data` to preserve that geometry. The electron cooling threshold
reverses excluded side when converting its native scale to a dilatonic coupling.

`convert_ordinate` accepts the reversible electron conventions
`day_electron_scale_gev`, `delaunay_electron` and `abs_d_electron_mass`,
and the universal pair `inverse_universal_scale_gev_inv` and `abs_d_universal`.
