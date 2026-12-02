# Collaborator checkout verification

This record covers the standalone v0.10.0 checkout prepared on 2 December 2026. The [notebook](../examples/getting_started.ipynb) and [manual](nbody_uldm_manual_v0_10_0.pdf) accompany the Python distribution in this repository.

## Installation and numerical checks

The source was cloned into a fresh directory outside the research workspace and installed as a wheel from the clone. A second virtual environment installed the archived wheel. In both environments the imported package and resource paths resolved inside that environment's site-packages. All 254 Python, CSV and JSON files under `src/nbody_uldm/` matched the original source tree, the installed files and the archive byte for byte. Both installed example scripts also matched the archive.

The archived wheel is `nbody_uldm-0.10.0-py3-none-any.whl`, SHA-256 `ea0a251ffad704ac1487b12abd377e279982d35601cdf8f7050dfd7a60600d1a`. Its checksum accompanies the wheel in the release assets. Source installs include the collaborator README in their distribution metadata.

| Platform | Python and environment | Result |
|---|---|---|
| macOS 27.2.1, arm64 | CPython 3.13.9, baseline source installation | 57 tests passed. All nine notebook code cells executed. Outputs of the seven original code cells, including the photon figure, matched the starting notebook exactly. |
| macOS 27.2.1, arm64 | CPython 3.13.9, archived-wheel installation | All nine cells executed. The numeric tables, stream results and both figure images matched the baseline source installation. |
| macOS 27.2.1, arm64 | CPython 3.13.9, fresh virtual environment with no inherited site-packages | The README source install resolved build and runtime dependencies from PyPI. JupyterLab and its kernel were installed into this environment. All 57 tests and all nine notebook code cells passed. |
| Linux | No Linux runtime available on the verification host | Runtime verification outstanding. |

The baseline virtual environments used the provisioned numerical libraries. Versions were NumPy 2.3.5, SciPy 1.16.3, mpmath 1.3.0, psutil 7.0.0, and Matplotlib 3.10.6. JupyterLab 4.4.7, ipykernel 6.31.0 and nbconvert 7.16.6 supplied the notebook environment. The fully isolated install resolved NumPy 2.5.5, SciPy 1.18.1, mpmath 1.4.1, psutil 7.2.2, Matplotlib 3.11.2, JupyterLab 4.6.6, ipykernel 7.4.0 and nbconvert 7.17.2. All displayed numerical values and review tables matched the baseline. Matplotlib used a bold fallback for the photon plot headings in the newer environment. The saved notebook uses the baseline rendering.

## Terrestrial wind recasts

The following values come from the installed native `mass_eV,value` tables. The 0.5 eV entries use linear interpolation in log mass and log cross section. The 1 eV entries use the last tabulated point. At every tabulated mass the plotted quantity agreed with the equal-nucleon contact conversion to relative tolerance 2 × 10⁻¹⁴. Native cross section and universal coupling give the same ordering of recasts relative to the cooling edge at the two checkpoints. [Native tables and source metadata](../src/nbody_uldm/plotting/data/literature/wind)

| Source curve | Cross section at 0.5 eV (cm²) | Cross section at 1 eV (cm²) |
|---|---:|---:|
| Roll (1964) | 2.18 × 10⁻⁴⁶ | 4.70 × 10⁻⁴⁵ |
| Braginskii (1972) | 3.83 × 10⁻⁴⁸ | 5.77 × 10⁻⁴⁷ |
| Eöt-Wash (1994) | 1.37 × 10⁻⁴⁶ | 1.91 × 10⁻⁴⁵ |
| Eöt-Wash (2008/2012) | 1.19 × 10⁻⁴⁷ | 1.84 × 10⁻⁴⁶ |
| Nucleon cooling | 6.12 × 10⁻⁴⁶ | 6.12 × 10⁻⁴⁶ |

The executed plot contains five legend entries and zero fill artists. Its logarithmic mass axis covers 0.001 to 1 eV and each curve begins on its own support. Visual inspection of the saved HTML covered both figures, their legends, the visible Earth-response caption and the five-row review key. Review status and dataset fields come from the dated [bounds table](review/bounds_review_2026-12-01.csv), SHA-256 `bb515aeae5fdeed391ee2d8c9784612e5924282bf4e3d6ff2ec11fae6e7b9b16`. The numerical comparison checks the plotted coordinates and coupling translation. Applicability to terrestrial exclusions still depends on Earth propagation and detector response.

## Manual

The [TeX source](nbody_uldm_manual_v0_10_0.tex) was compiled with `latexmk -pdf -interaction=nonstopmode -halt-on-error` using a fresh build directory. All 25 pages were rendered and inspected. The final build had no warnings, missing characters, overfull boxes or unresolved references. All 108 internal links have named destinations. The [PDF](nbody_uldm_manual_v0_10_0.pdf) has SHA-256 `d9b5e44226ebd2e60a8ee1b4d93be38485543b8fab4d09b647b6b22cc665bee7`.

## Source identities

The original v0.10.0 notebook had SHA-256 `90d7025bab9c2e7a16c134caaf7cef641215c41a37949e65824f4133eaf4ac19`. The export adds the universal-coupling figure, a visible Earth-response caption and a table drawn from the shipped review snapshot. Earlier example outputs were retained through fresh execution. The original README and plotting-source guide had SHA-256 digests `a6f3992851f8127f37fe0dad2d0348f13861f3d24bcf814fc3c65cf4def9b6d4` and `ecceaf6acf163103c6c91207e33d684a1c6aa91fcae833f3090cab8f587d685a`. This edition adds standalone installation, review and provenance instructions and repository-relative links. The manual TeX source matches the original SHA-256 `cdaeb49fadb7919530eb2995224d461eff697bc29e139d436013a39dcba84280`.
