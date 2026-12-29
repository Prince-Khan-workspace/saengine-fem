# SAEngine FEM

The engineer derives a finite-element model from the building model, runs it with OpenSeesPy and reads the results in a 3D view, tables and charts. The same program checks the members against the project's code pack and proposes reinforcement or steel sections for them.

> **Status: first export, 0.1.0.** This repository holds the code of SAEngine FEM: its Python modules, its screens, its tests and its program definition; the history of its files comes from [saengine](https://github.com/Prince-Khan-workspace/saengine), at commit `4ebabc20e000`. Exported files are edited there and arrive here with the next export; this repository's own files are described in [AGENTS.md](AGENTS.md).

## Tabs

| Tab | What is on it |
| --- | --- |
| **Model** | 3D view of the analysis model, Derive Model, mesh tools and mesh check, diaphragms and links, and whether the model is out of date against its sources. |
| **Load Cases** | The derived cases (gravity, wind, seismic, temperature, response spectrum), the load, wind and seismic tools, the load combinations audit, and running all or selected cases. |
| **Results** | Deflected shapes, member force diagrams, shell results, mode shapes, reactions, result tables, analysis charts, pushover, time history, special structures and CFD wind results. |
| **Design** | Design utilisation, joint checks, required steel, Design Reinforcement, Size Steel Members, connections, seismic detailing, cost optimisation and strut-and-tie models. |

## What the code already does

These exist in the single app today and move here.

- Derives the analysis model from the building model, object types, materials and project settings: columns, beams and inclined members become beam-column elements, walls (and slabs, when set to shells) become shell elements meshed with Gmsh, and the loads of the settings are applied. ([derive.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/fem/derive.py))
- Runs all or selected load cases of the model in a background solver process, with progress in the status bar and a log. ([femAnalysisRunner.ts](https://github.com/Prince-Khan-workspace/saengine/blob/beta/workbench/src/vs/workbench/contrib/saengineFem/electron-browser/femAnalysisRunner.ts))
- Lets the engineer choose a load case, combination or mode and what to show of it on the 3D model: deflected shape, force diagrams, shell results or design utilisation. ([femResultsBar.ts](https://github.com/Prince-Khan-workspace/saengine/blob/beta/workbench/src/vs/workbench/contrib/saengineFem/browser/femResultsBar.ts))
- Checks reinforced-concrete beams, columns and slabs for the project's load combinations, formed as factored sums of the case results, and reports each check's utilisation; other modules of the same package check walls, steel, timber, masonry and connections. ([check.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/design/check.py))
- Proposes bars for each object type from the steel its members require, and prepares the edit that applies them. ([proposal.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/design/proposal.py))
- Assigns hinges to the member ends of the fibre-section pushover model and compares their deformation with the performance levels of the code pack. ([hinges.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/fem/hinges.py))
- Draws strut-and-tie models of D-regions such as deep beams, dapped ends and corbels, and checks them. ([femStrutAndTieEditor.ts](https://github.com/Prince-Khan-workspace/saengine/blob/beta/workbench/src/vs/workbench/contrib/saengineFem/browser/femStrutAndTieEditor.ts))
- Prepares, runs and reads wind-tunnel cases in an OpenFOAM installation that the user provides; OpenFOAM is not bundled. ([__init__.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/fem/cfd_wind/__init__.py))
- Computes the bridges, lattice towers, silos, chimneys and other special structures entered in the project settings, and gives the reason for any that the code pack does not cover. ([project.py](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/special/project.py))

## Project files

**Edits or publishes**

- 08 FEM/model.osmodel: the derived analysis model
- 08 FEM/model.results/: published results, including reactions, member and face forces, design-report.json, design-required.json and design-summary.json
- 08 FEM/pushover.osmodel and 08 FEM/nonlinear-history.osmodel with their results
- 08 FEM/strut-and-tie.json: the strut-and-tie models drawn by the engineer
- 08 FEM side files such as faces.json, ssi.json, thermal.json, isolation.json, dampers.json and special-structures.json
- 08 FEM/cfd-wind/: wind-tunnel cases and results
- To publish: wall, lintel, precast and special-structure design data for BOQ, which calls the design code today

**Reads, never edits**

| What | From |
| --- | --- |
| Building model: members, walls, slabs, storeys, end releases and point springs (06 BIM/bim.json) | [SAEngine 3D BIM](https://github.com/Prince-Khan-workspace/saengine-bim) |
| Object types and sections (04 Objects/objects.json) and materials (03 Materials/materials.json) | [SAEngine Libraries](https://github.com/Prince-Khan-workspace/saengine-libraries) |
| Code pack choice, loads, hazard, load combinations, analysis options and special structures (02 Project Settings/project-settings.json) | [SAEngine Codes](https://github.com/Prince-Khan-workspace/saengine-codes) |
| Line and point loads and architectural loads (05 Floor Plan/loads.json, architecture.json) | [SAEngine Floor Plan](https://github.com/Prince-Khan-workspace/saengine-floorplan) |
| Site class and soil data (01 Soil Report/soil-report.json) | [SAEngine Soil](https://github.com/Prince-Khan-workspace/saengine-soil) |
| Foundations, when supports are set to soil springs, and their thickness for column bar anchorage (09 Substructure/substructure.json) | [SAEngine Substructure](https://github.com/Prince-Khan-workspace/saengine-substructure) |
| Entered equipment, openings and shafts (07 MEP/mep.json) | [SAEngine Coordination](https://github.com/Prince-Khan-workspace/saengine-coordination) |
| Planned: published water tank weights, today computed by calling the plumbing code through mep.loads | [SAEngine Plumbing](https://github.com/Prince-Khan-workspace/saengine-plumbing) |
| Planned: published plant weights and footprints | [SAEngine HVAC](https://github.com/Prince-Khan-workspace/saengine-hvac) |
| Planned: published electrical equipment weights | [SAEngine Electrical](https://github.com/Prince-Khan-workspace/saengine-electrical) |
| Planned: published fire pump and tank weights | [SAEngine Fire](https://github.com/Prince-Khan-workspace/saengine-fire) |
| Schedule of rates used by cost optimisation (10 BOQ/rates.json) | [SAEngine BOQ](https://github.com/Prince-Khan-workspace/saengine-boq) |

## The work, in order

1. Sort the design and fem modules into calculations that Substructure, BOQ and Drawings also use, which go to [SAEngine Core](https://github.com/Prince-Khan-workspace/saengine-core), and code only this program runs. Settle the shared home of the opensees-studio solver package, which Substructure also needs for rafts and for reading reactions.
2. Point clause references at the core and move the kept design results (pipeline/design_mode.py) out of the Hub's package.
3. Define schemas and format versions for the published results: reactions, member forces, design checks and required steel.
4. Break the two-way link with Substructure: shared foundation stiffness in the core, everything else through project files.
5. Clean the interface code: move Run All (runAll.ts, runAll.contribution.ts) to the Hub, since runAll.ts imports the BOQ, MEP, report and substructure folders in 8 lines; move the viewer loader, viewer tools and chart drawing to [SAEngine Shell](https://github.com/Prince-Khan-workspace/saengine-shell); and drop the 2 imports from the Soil folder.
6. Route Design Reinforcement, Size Steel Members and cost optimisation through the project store, because they change object types and some can also change building model and floor plan assignments, all owned by other programs.
7. Create the repository with file history, pin [SAEngine Core](https://github.com/Prince-Khan-workspace/saengine-core) and [SAEngine Shell](https://github.com/Prince-Khan-workspace/saengine-shell) versions, and build an installer with OpenSeesPy and Gmsh.

## Done when

- [ ] scripts/ci/check_imports.py reports no import from fem, design, special or their feature files into another program.
- [ ] The installed program opens the Sample Frame, derives, runs and designs it with no other SAEngine program installed.
- [ ] The Sample Frame gives the same results as the single app did before the move.
- [ ] Substructure, BOQ and Drawings read this program's results from the project without importing its code.

## What has to be untangled first

80 imports in this program's code reach into another program today.

| With | Imports | Repair |
| --- | ---: | --- |
| [SAEngine Drawings](https://github.com/Prince-Khan-workspace/saengine-drawings) | 38 | 26 of these import report.clauses, which mostly re-exports saengine.codes.citations: import that from the core and move its in_force helper there. Move the detailing rules both programs need (drawings.detailing, 9 imports) into the core. |
| [SAEngine Hub](https://github.com/Prince-Khan-workspace/saengine-hub) | 18 | Move pipeline/design_mode.py (6 imports) into this repository, and the job notes (rpc.jobs, 5 imports) and project file lookup (pipeline.project, 2 imports) into the core. The remaining 5 calls to pipeline.run_all and rpc.handlers become functions of this program or the core. |
| [SAEngine Substructure](https://github.com/Prince-Khan-workspace/saengine-substructure) | 11 | Move the foundation stiffness, pile and support-load calculations used for soil springs and basement loads into the core. Read foundation check results from 09 Substructure/substructure.results. Remove the deprecated design/footing.py. |
| [SAEngine Coordination](https://github.com/Prince-Khan-workspace/saengine-coordination) | 5 | All five import mep.loads: move the conversion of equipment into structural loads into the core, and read the entered equipment and the weights that the MEP programs publish from the project. |
| [SAEngine BOQ](https://github.com/Prince-Khan-workspace/saengine-boq) | 4 | Move the rate schedule model and the precast piece and quantity helpers into the core, and read the rates from 10 BOQ/rates.json. |
| [SAEngine HVAC](https://github.com/Prince-Khan-workspace/saengine-hvac) | 2 | Both are in features/studies_environment.py, which calls the environment package for daylight and sun: move those studies to [SAEngine HVAC](https://github.com/Prince-Khan-workspace/saengine-hvac). |
| [SAEngine Soil](https://github.com/Prince-Khan-workspace/saengine-soil) | 1 | features/studies_site.py imports gis.terrain and writes 01 Soil Report/terrain.json: move those tools to [SAEngine Soil](https://github.com/Prince-Khan-workspace/saengine-soil). |
| verification tools | 1 | features/studies_verification.py imports verification.cases: ship the cases it needs with this program. |

<details>
<summary>Code that moves in</summary>

| Path in the single app | What |
| --- | --- |
| [`python/src/saengine/fem`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/python/src/saengine/fem) | Model derivation, loads, meshing, analysis post-processing, seismic, wind and nonlinear procedures |
| [`python/src/saengine/design`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/python/src/saengine/design) | Member and connection design; the calculations that other programs also use go to [SAEngine Core](https://github.com/Prince-Khan-workspace/saengine-core) |
| [`python/src/saengine/special`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/python/src/saengine/special) | Bridges, towers, silos, chimneys, cooling towers, offshore structures and piping |
| [`python/src/saengine/features`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/python/src/saengine/features) | Only the files named fem_* and studies_*, and design_results.py, story_results.py and table_results.py; studies_environment.py goes to HVAC and studies_site.py to Soil |
| [`python/src/saengine/pipeline/design_mode.py`](https://github.com/Prince-Khan-workspace/saengine/blob/beta/python/src/saengine/pipeline/design_mode.py) | The kept design checks and required steel of a run. The import check counts this file with the Hub today; it belongs with the design code |
| [`workbench/src/vs/workbench/contrib/saengineFem`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/workbench/src/vs/workbench/contrib/saengineFem) | The model, results, design and strut-and-tie editors. The Run All files go to the Hub, and the viewer loader, viewer tools and chart drawing that other editors use go to [SAEngine Shell](https://github.com/Prince-Khan-workspace/saengine-shell) |
| [`workbench/src/vs/platform/saengine/common/femSolver.ts`](https://github.com/Prince-Khan-workspace/saengine/blob/beta/workbench/src/vs/platform/saengine/common/femSolver.ts) | The service that runs the analysis, with its node and desktop files; the requests in it that serve other programs, such as the bill, report and soil import, go to those programs |
| [`workbench/src/vs/workbench/contrib/saengineOffice`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/workbench/src/vs/workbench/contrib/saengineOffice) | Only the Cost Optimisation tab of the Office Tools editor, which runs the design package |
| [`python/tests`](https://github.com/Prince-Khan-workspace/saengine/tree/beta/python/tests) | Only the analysis, design and special-structure tests (test_fem_*, test_design_*, test_special_* and related files) |

</details>

## Not here

- Foundation design: in [SAEngine Substructure](https://github.com/Prince-Khan-workspace/saengine-substructure)
- Load combinations, load patterns, area loads and hazard settings: in [SAEngine Codes](https://github.com/Prince-Khan-workspace/saengine-codes)
- Drawing columns, beams, walls and slabs: in [SAEngine Floor Plan](https://github.com/Prince-Khan-workspace/saengine-floorplan)
- Inclined members, end releases and point springs: in [SAEngine 3D BIM](https://github.com/Prince-Khan-workspace/saengine-bim)
- Object types and the section designer: in [SAEngine Libraries](https://github.com/Prince-Khan-workspace/saengine-libraries)
- The printed calculation report: in [SAEngine Drawings](https://github.com/Prince-Khan-workspace/saengine-drawings)
- Run All across the whole project: in [SAEngine Hub](https://github.com/Prince-Khan-workspace/saengine-hub)
- The 3D viewer package (packages/fem-viewer): in [SAEngine Shell](https://github.com/Prince-Khan-workspace/saengine-shell)

## The suite

| | |
| --- | --- |
| Shared | [Core](https://github.com/Prince-Khan-workspace/saengine-core) · [Shell](https://github.com/Prince-Khan-workspace/saengine-shell) |
| Hub | [Hub](https://github.com/Prince-Khan-workspace/saengine-hub) |
| Setup | [Soil](https://github.com/Prince-Khan-workspace/saengine-soil) · [Codes](https://github.com/Prince-Khan-workspace/saengine-codes) · [Libraries](https://github.com/Prince-Khan-workspace/saengine-libraries) |
| Modeling | [Floor Plan](https://github.com/Prince-Khan-workspace/saengine-floorplan) · [3D BIM](https://github.com/Prince-Khan-workspace/saengine-bim) |
| MEP | [Plumbing](https://github.com/Prince-Khan-workspace/saengine-plumbing) · [HVAC](https://github.com/Prince-Khan-workspace/saengine-hvac) · [Electrical](https://github.com/Prince-Khan-workspace/saengine-electrical) · [Fire](https://github.com/Prince-Khan-workspace/saengine-fire) · [Coordination](https://github.com/Prince-Khan-workspace/saengine-coordination) |
| Analysis | **FEM** · [Substructure](https://github.com/Prince-Khan-workspace/saengine-substructure) |
| Deliverables | [BOQ](https://github.com/Prince-Khan-workspace/saengine-boq) · [Drawings](https://github.com/Prince-Khan-workspace/saengine-drawings) |

The programs install and run separately. They work on the same project folder.

## Licence

AGPL-3.0. See [LICENSE](LICENSE).
