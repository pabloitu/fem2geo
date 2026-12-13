---
title: 'fem2geo: from 3D mechanical models to structural geology and seismology observations'
tags:
  - Python
  - structural geology
  - geomechanics
  - finite element modeling
  - stress analysis
  - seismology
authors:
  - name: Pablo Iturrieta
    orcid: 0000-0002-4787-1343
    corresponding: true
    affiliation: 1
  - name: Felipe Sáez
    orcid: 0000-0002-6687-737X
    affiliation: 2
  - name: Muriel Gerbault
    orcid: 0000-0003-3455-6683
    affiliation: 3
  - name: Cécile Massiot
    orcid: 0000-0002-7250-8554
    affiliation: 4
  - name: Javiera Ruz
    orcid: 0000-0002-1235-2156
    affiliation: 5
  - name: Gabriela Zañartu
    affiliation: 6
  - name: Diego Torres
    affiliation: 6
  - name: José Cembrano
    orcid: 0009-0003-1178-0874
    affiliation: 6
affiliations:
  - name: GFZ Helmholtz Centre for Geosciences, Potsdam, Germany
    index: 1
  - name: Géosciences Montpellier, France
    index: 2
  - name: GET - Géosciences Environnement Toulouse, France
    index: 3
  - name: GNS Science | Te Pū Ao, Lower Hutt, New Zealand
    index: 4
  - name: Geology Department, University of Otago, Dunedin, New Zealand
    index: 5
  - name: Pontificia Universidad Católica de Chile, Santiago, Chile
    index: 6
date: 13 December 2026
bibliography: paper.bib
---

# Summary

Numerical models of crustal deformation, built with finite element (FEM) or boundary element
(BEM) codes, predict the stress and strain in three dimensions, while geologists and
seismologists observe faults, fractures, slip lineations and earthquake focal mechanisms at
specific places. `fem2geo` is a Python package that connects the two. It reads model output in
VTK formats, extracts the cells around a site, averages their tensors, and compares the result
with field and catalog data in the forms used by structural geologists: stereonets of principal
directions and fracture poles, predicted versus observed slip on faults, Kostrov tensors of
fault populations, slip and dilation tendency, and ternary diagrams of focal mechanisms. It also
projects georeferenced data (earthquake catalogs, surfaces, rasters) into the local frame of a
model. Every analysis runs from a short YAML file through a command-line interface, or from
Python.

# Statement of need

Models of fault zones, magmatic reservoirs and geothermal systems are increasingly used to
interpret structural data [e.g. @ruzginouves2021; @saezleiva2023]. The comparison step is
rarely shared: it usually consists of exporting arrays from a visualization tool such as
ParaView and processing them with project-specific scripts. Each script repeats the same
error-prone choices, such as the sign convention of stress (compression negative in continuum
mechanics, positive in geology), the frame of the model (east-north-up) against geographic
conventions for planes and lines (right-hand rule strike, plunge positive down), the definition
of rake (Aki and Richards convention), and the ordering of eigenvalues. Small errors in these
conventions produce plots that look plausible and are wrong.

`fem2geo` fixes these conventions once, documents them, and tests them against analytic stress
fields. It is aimed at structural geologists and geophysicists who run or receive mechanical
models and want to test them against observations, and at students learning how stress
orientation controls faulting, fracturing and fluid pathways.

# State of the field

Stereonet plotting is available in open-source libraries such as `mplstereonet` [@mplstereonet],
which `fem2geo` uses for drawing. Slip and dilation tendency analyses
[@morris1996; @ferrill1999] are offered by dedicated or commercial packages that work from a
prescribed stress tensor, for example 3DStress, used by @ferrill2020. Focal mechanism
classification and ternary diagrams [@frohlich1992; @kaverina1996] are implemented in FMC
[@alvarezgomez2019]. General mesh processing is provided by PyVista [@sullivan2019] and
ParaView. None of these takes the output of a 3D mechanical model and turns it, site by site,
into the structural geology and seismology comparisons above. `fem2geo` builds on these tools
and adds the model-to-observation step: reading solver arrays through a schema, extracting and
averaging sites, and placing model tensors and observations in the same diagrams.

# Software design

A `Model` wraps a PyVista mesh. A schema, written in YAML, maps the array names of a solver to
canonical names (`stress`, `strain`, `strain_rate`, `strain_plastic`, `fluid_pressure`, ...),
with tensors given as six components or as one packed array. Built-in schemas cover the output
of the ADELI code [@hassani1997]; any other solver is supported by a user schema, as in the
tutorial on a synthetic model. Missing fields are derived where possible (for example, the
stress tensor from principal values and directions), and an optional lithostatic reference
stress can be added for models that hold only the tectonic perturbation.

Internally all vectors are east-north-up and stresses are compression negative, with principal
values in ascending order. Conversions to geological conventions happen only when plotting,
in a small set of transform and tensor functions that are tested against closed-form cases.

Analyses are jobs: `principal_directions`, `fracture`, `resolved_shear` (Wallace-Bott slip
predicted from the model tensor), `kostrov` [@kostrov1974], `tendency`, `ternary` and
`project`. Each job has the same structure (parse, compute, draw, run), so the `sites.<job>`
dispatcher can draw any stereonet job over several sites in one figure. The `tendency` job
implements slip tendency [@morris1996], dilation tendency [@ferrill1999], the summarized
tendency of @jolie2016, and the pore pressure increase to Coulomb slip, all on effective
stresses with an optional pore pressure, and can write the dilation versus slip tendency
cross-plot of @ferrill2020. The `ternary` job places catalog mechanisms, their Kostrov sum and
the stress of a model site on Frohlich or Kaverina diagrams with the FMC classes
[@alvarezgomez2019]. The `project` job transforms catalogs, meshes and rasters into a local
model frame defined by an anchor point and rotation, or into a projected coordinate system.

The test suite combines unit tests of the conventions, end-to-end runs of every tutorial
configuration, and checks against a synthetic strike-slip model whose principal stresses, slip
and dilation tendencies, Wallace-Bott rakes and Kostrov axes are known in closed form.
Documentation, with a user guide, theory notes and tutorials, is hosted on Read the Docs.

# Research impact statement

The workflow implemented in `fem2geo` grew out of the analyses of 3D elasto-plastic ADELI
models of fault-reservoir interaction in the Andean Southern Volcanic Zone by
@ruzginouves2021, who extracted slip and dilation tendency for spherical domains of the models
with an early version of the code, distributed in their supplementary material.
<!-- TODO(Pablo): add the Zañartu et al. and Massiot & Gerbault studies that use fem2geo, with
references, once confirmed. -->
The package is distributed on PyPI, archived on Zenodo, and its tutorials, with example models
and data, can be downloaded through the command-line interface.

# AI usage disclosure

Generative AI was used in the development of this version of the software and of this paper.
Claude (Anthropic) was used, in December 2026, to review the code, fix sign-convention errors,
implement the literature-based tendency definitions, the ternary job and the lithostatic
option, write tests and documentation, and draft this manuscript. All AI-generated content was
reviewed, modified and validated by the authors, who made the design decisions and checked the
tendency definitions against the original publications.
<!-- TODO(Pablo): confirm model names and versions, and any earlier AI use. -->

# Acknowledgements

<!-- TODO(Pablo): funding and acknowledgements. -->

# References
