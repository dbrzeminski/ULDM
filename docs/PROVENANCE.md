# Provenance and distribution

This repository is a local collaborator handoff for `nbody-uldm` v0.10.0. The
wheel and checksum are supplied as separate release assets. The solver and
plotting files carry provenance through the package manifests.

| Material | Provenance |
| --- | --- |
| Spherical solvers and geometry inputs | The manifest records the originating N-body ULDM study paths, versions, hashes, and adaptations. [Solver source manifest](../src/nbody_uldm/_solvers/SOURCES.json) |
| Boosted Maxwell–Boltzmann reference routines | The manifest records the source archive `microscope_coefficient_solvers.zip`, its checksum, the members used, and their adaptations. [BMB source manifest](../src/nbody_uldm/_bmb/SOURCES.json) |
| Constraint tables | Source figures, native coordinates, coupling mappings, and assumptions are documented by curve. Shared observations are recorded by direct and parent dataset ID. [Plotting sources](../PLOTTING_SOURCES.md) · [Bounds review, 1 December 2026](review/bounds_review_2026-12-01.csv) |
| Third-pass catalog study | The report records the extraction and normalization checks. The inventory indexes the curated source entries. [Third-pass report](review/catalog_pass3.pdf) · [Numerical inventory](review/catalog_pass3_inventory.csv) |

When citing a curve, cite the analysis and the underlying experiment from
the bounds review. In particular, credit Banerjee & Brzeminski for the joint
universal MICROSCOPE recast and Brzeminski & Pierce for the directional
screened-gradient recasts. Credit Matsumoto et al. for the terrestrial
torsion-balance wind recasts and Olive & Pospelov for the nucleon cooling
estimate reproduced in their figure. [MICROSCOPE directional recasts](https://arxiv.org/abs/2606.28491v1) · [Torsion-balance recasts and cooling figure](https://arxiv.org/html/2506.07763v2#S4) · [Original cooling estimate](https://arxiv.org/abs/0709.3825)

The archived v0.10.0 wheel and its packaging metadata contain no package-wide
license or preferred software citation. The owner still needs to confirm the
software author list, license, and citation language. Redistribution terms
for the incorporated numerical routines and figure-derived tables also
require confirmation with the relevant rights holders before sharing. The
manifests and scientific citations identify the material and its origins for
that review.
