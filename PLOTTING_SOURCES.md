# Plotting data sources

The plotting catalog stores figure coordinates. Each panel's `panel.json` records
its source figure, axis convention, paper selection, and per-curve interpretation.
The notebook uses explicit selections from the dated bounds review. Its figure
keys show review status, owner decision, and Earth-response validity separately.
[Notebook](examples/getting_started.ipynb) · [Bounds review, 1 December 2026](docs/review/bounds_review_2026-12-01.csv)

## Universal quadratic coupling

Source archive `figure2_standalone.zip`, SHA-256
`841680ba5456384a4a67f224762ca4fe2e6dd0fc9098e69568b755eb5158a8cb`.

The five CSVs in `figure2_standalone/data/` are copied byte for byte. The
standalone Fig. 2 renderer supplies the mass and coupling limits and top-axis
conversion. LAGEOS-II retains its source segments and missing samples. Shading
above its line represents the sensitivity shown in that figure. The BBN line is
the high-mass graphical approximation for positive universal coupling and a
scalar supplying all dark matter. The supernova threshold is the free-streaming
estimate over the displayed mass range. The original joint MICROSCOPE recast
is credited to Banerjee & Brzeminski. [Fig. 2 panel metadata](src/nbody_uldm/plotting/data/quadratic/universal/panel.json) · [BBN and SN1987A source](https://arxiv.org/abs/2006.04820v2)

## Individual quadratic couplings

Source archive `arxiv_2606.28491v1_figures.zip`, SHA-256
`dc2eb59164ea094c5b242acdec3a06ec4b265f96d7e158311987096bb4a1716e`.
All paths below are relative to its `fig5_6_limits/` directory.
[Directional-force paper, version 1, Figs. 5–6](https://arxiv.org/abs/2606.28491v1)

| Catalog data | Source and adaptation |
|---|---|
| `recast.csv`, `forecast.csv` | Split `data/screened_gradient_only_intervals.csv` by coupling and family. Keep `m_dm_eV,d_lower,d_upper` in increasing `kR` order. Absent intervals give two NaNs. |
| `low_mass.csv` | Use `data/low_mass_recast_approximation.csv` with the same ordering, its `interval_present_LM` flag and its two `_LM` edges. |
| `bbn.csv` | Take the two columns from the coupling's named file in `Resources/day_night_effect/external/`, sorted by mass, and add the CSV header. Source ordinates are already dimensionless. |
| `sn1987a.csv` | Tabulate the coupling-specific `sn_bounds_d` value in `june24_run.json`. The catalog entry records the original inverse scale and conversion. The mass endpoints reproduce the panel's displayed range. |

The interval tables preserve the interpolated vertices used to draw the
contours, including the point where two edges meet. The label and color mapping
comes from `data/plot_manifest.csv`. The mass limits, vertical padding and
secondary-axis factor follow `plot_limits.ipynb`, including its BBN endpoint
rule and frozen speed. The paper selections preserve the curve membership and
axis conventions. The package legend labels the comparisons alongside the main
results. The screened gradient-only MICROSCOPE recasts and their low-mass
comparisons are credited to Brzeminski & Pierce. [Directional-force paper, Figs. 5–6](https://arxiv.org/abs/2606.28491v1)

## Extended constraint catalog

The extended view loads the original paper entries by reference and adds
30 native entries. Each entry in the three catalog files gives the curve ID,
figure, operator and selection metadata. The manifests identify the source
assets and extraction or tabulation conventions.

| Entries | Native coordinates and source |
|---|---|
| Four MICROSCOPE spin-frequency limits | Cross section per nucleon in cm², two sensors with and without housing. [Fu et al., v1 Fig. 4](https://arxiv.org/html/2606.07008v1#Sx1.F4) |
| Four torsion balances, nucleon cooling, background force, proposed asymmetric balance and iron screening | Cross section per nucleon in cm². The two gray regions have different origins. The native figure shades above the nucleon cooling edge. The dilatonic plot shows the edge over its published mass range because trapping limits the free-streaming argument. [Matsumoto et al., v2 Fig. 2](https://arxiv.org/html/2506.07763v2#S4) |
| Fifteen vacuum pair-force traces | Published inverse scale in GeV⁻¹ for the real scalar operator. Three curves have descriptive labels where the figure does not identify the individual stroke. [Brax, Fichet and Pignol, v1 Fig. 2](https://arxiv.org/pdf/1710.00850v1#page=13) |
| Three photon cooling edges | Published GeV thresholds for SN1987A, horizontal-branch stars and red giants. The native catalog takes the numbers directly from the energy-loss calculation. [Gan et al., v2 App. F](https://arxiv.org/html/2504.11522v2#A6) |

The native [wind](src/nbody_uldm/plotting/data/literature/wind/catalog.json),
[pair](src/nbody_uldm/plotting/data/literature/pair/catalog.json) and
[cooling](src/nbody_uldm/plotting/data/literature/cooling/catalog.json)
manifests carry source-specific assumptions. Repeated comparison lines in
later figures refer to their original analysis. A catalog ID denotes a
published curve, and variants can share observations.

The notebook compares Matsumoto et al.'s wind recasts of Roll et al. (1964),
Braginskii et al. (1972), Eöt-Wash (1994), and Eöt-Wash (2008/2012) with the
nucleon free-streaming edge from Olive & Pospelov as reproduced by Matsumoto
et al. The four recasts assume the incident halo reaches the apparatus.
Earth and atmospheric propagation and torsion-balance response at the
measured harmonic remain unverified across the published contours.
[Matsumoto et al., Fig. 2 and Table I](https://arxiv.org/html/2506.07763v2#S4) · [Olive & Pospelov, Sec. III](https://arxiv.org/abs/0709.3825)

For the quadratic mass response use δln X = κ² d_X φ²/2. In GeV units
κ = 2.903543424313321 × 10⁻¹⁹ GeV⁻¹, m_N = 0.939 GeV and
ℏc = 1.973269804 × 10⁻¹⁴ GeV cm. The contact vertex −g_N φ² N̄N/2 gives
|g_N| = 1/Λ_N = κ² m_N |d_N| and
σ_N = (ℏc)² g_N² / [4π (1 + mφ/m_N)²] in cm².
The public conversion acts on the free-nucleon coefficient. The universal
wind overlays also assume isoscalar mass density for each target. Individual
operator plots would require material charges for the full differential
observable. The Brax results remain selectable in their native axes.

For φ² F²/(8Λγ²), d_e = (κΛγ)⁻² in the paper's photon notation. A bound toward
smaller Λγ points toward larger d_e on the positive branch. A finite published
band must exchange its edges under this map. The photon catalog uses unshaded
free-streaming edges through 1 eV. A model-matched sub-eV trapping boundary
remains undetermined. The extended photon preset uses a single SN1987A estimate.

## Second catalog pass (0.7.0)

| Source | Implemented figures and conventions |
|---|---|
| [Sherrill et al., v2](https://arxiv.org/abs/2302.04565v2) | Figs. 6 lower and 8. Compare Yb⁺/Sr photon and Sr/Cs electron and light-quark differences at twice the field frequency. Both Sr/Cs responses enter the pure-gluon slice. |
| [Gan et al., v2](https://arxiv.org/abs/2504.11522v2) | Fig. 19, final aggregate EP uncertainty with forward, backward and spherical field responses. The source extrapolates the directional solutions above its stated momentum cutoff. |
| [Bouley et al., v2](https://arxiv.org/abs/2606.28481v2) | Figs. 14 and 16. Finite EP bands, spherical response, full-band projected contours. The Fig. 14 ratio compares the photon solutions in Fig. 16. The Higgs portal retains its source axis. |
| [Burrage et al., v1](https://arxiv.org/abs/2605.28248v1) | Fig. 1(a–d), red LAGEOS II pericentre contours. Isolated material-charge terms and their assumptions are recorded per panel. |
| [Barbosa and Fichet, v2](https://arxiv.org/abs/2403.13894v2) | Fig. 6 cold-halo real-scalar force. The four contours use three historical measurements also represented in vacuum exchange. A bulk-material recast requires a material response check. |
| [Kasuya and Nakayama, v1](https://arxiv.org/abs/2605.00648v1) | Fig. 6, six angular-power bands and the density-consistency guide. The physical two-photon rate is half the plotted ordinate when matching the source emissivity. |

The wheel contains the native tables, roles, and coupling mappings. The
catalog's common parent dataset links existing and projected uses of
MICROSCOPE to their originating observations. Joint inference requires
a likelihood that accounts for shared data. [Dataset lineage](src/nbody_uldm/plotting/data/lineage.json) · [Projection references](src/nbody_uldm/plotting/data/projection_references.json)

### Third catalog pass (v0.8.0)

Gan, Kim and Mitridate Fig. 1 distinguishes observed NANOGrav and mock PTA
limits and their matter-affected portions. Hees Fig. 4 distinguishes signs,
clock channels and the Be/Ti and early MICROSCOPE analyses. Banerjee Figs. 2–3
and Delaunay Fig. 1 retain the printed laboratory axes. Sibiryakov Fig. 4
and Bouley Fig. 3 preserve numerical light-element contours. Day Fig. 4 and
Eqs. (3.1)–(3.4) give the electron cooling scale. The v0.7.0 data resources,
including their paper-panel approximations, were checked byte for byte during
release verification. [Third-pass report](docs/review/catalog_pass3.pdf) · [Numerical inventory](docs/review/catalog_pass3_inventory.csv) · [Third-pass dataset lineage](src/nbody_uldm/plotting/data/pass3_lineage.json)
