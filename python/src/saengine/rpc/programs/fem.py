# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""FEM's JSON-RPC methods (registered by :mod:`saengine.rpc.host`).

- ``project/validate`` ``{path}`` -> schema and reference check of an ``.osmodel``
- ``results/tables`` ``{outDir, projectPath?}`` -> result tables of a finished run
- ``results/list`` ``{outDir, projectPath}`` -> the results that can be shown in 3D
- ``results/view`` ``{outDir, projectPath, key, mode?}`` -> one result's shape and diagrams
- ``design/report`` ``{outDir, projectPath}`` -> the RC member design checks of a run
- ``design/required`` ``{outDir, projectPath, options?}`` -> the reinforcement each element
  requires (``saengine.fem.design_gathering.design_required``; kept in ``design-required.json`` beside the
  results while the project does not change; in a worker thread)
- ``design/proposal`` ``{outDir, projectPath, options?}`` -> the bars proposed per object type
  and foundation (``options.mode`` "byType" or "splitTypes"; in a worker thread)
- ``design/strutAndTie`` ``{model, projectPath?}`` -> a strut-and-tie model of a D-region
  solved and checked with the project's code pack (``saengine.design.stm_model``);
  ``design/strutAndTieTemplate`` ``{template, parameters?}`` -> ``{model}`` to start from
- ``design/applyProposal`` ``{objectsText, bimText?, proposal, floorPlanText?,
  substructureText?}`` -> the part files with the proposal applied (pure)
- ``design/steelSizing`` ``{projectRoot, options?}`` -> Size Steel Members: the lightest
  catalogue section per member group, analysis and design iterated in a temporary copy of the
  project (``saengine.fem.steel_sizing``; in a design thread); applied with
  ``design/applyProposal``
- ``fem/derive`` also takes ``soilText?`` (else the project's soil report beside ``modelFolder``)
- ``fem/derive`` also takes ``mepText?`` and ``substructureText?`` (else the project's files beside
  ``modelFolder``): the MEP openings and equipment loads, and the foundations of soil springs
- ``fem/ssiCompare`` ``{projectRoot}`` -> fixed base against soil springs (runs the fixed model)
- ``fem/meshCheck`` ``{projectRoot}`` -> the mesh convergence check of Run All (runs the gravity
  cases on the project's mesh and a coarser one; ``{"skipped"}`` when not needed)
- ``fem/seismicDesign`` ``{outDir, projectPath}`` -> the response spectrum design of a run
  (scaling, orthogonal rule, accidental torsion, drifts, combinations; runs the modal forces
  once per run; null when the project designs from the static cases; in a worker thread)
- ``fem/secondOrder`` ``{outDir, projectPath}`` -> the P-Delta drift amplification and the
  stability coefficient θ of a run (``{"method": "none"}`` for a first-order model)
- ``fem/storyResponse`` ``{outDir, projectPath}`` -> storey displacements, drifts, forces,
  shears and overturning per case and combination, modal participation, the design spectrum,
  base reactions, pushover and time-history curves (``saengine.fem.story_response``; worker)
- ``fem/existingAssessment`` ``{outDir, projectPath}`` -> the assessment of an existing
  building of a run and its retrofit's before and after comparison
  (``saengine.fem.existing_building``; worker)
- ``fem/memberForces`` ``{outDir, projectPath, member}`` -> a member's section forces and
  deflection along it per case and combination (``saengine.fem.member_detail``; worker)
- ``fem/columnInteraction`` ``{outDir, projectPath, member?}`` -> the columns' P-M interaction
  diagrams and demand points (once per run, cached beside the results; worker)
- ``fem/exportXlsx`` ``{path, sheets: [{name, columns, rows, notes?}]}`` -> the tables written
  to an Excel workbook (``{path, sheets}``; worker)
- ``fem/tableIndex`` ``{outDir, projectPath}`` -> the results with tables and their tables;
  ``fem/table`` ``{outDir, projectPath, key, table}`` -> one of them; ``fem/exportTables``
  ``{outDir, projectPath, path, keys?, tables?, extra?}`` -> the chosen tables streamed to a
  workbook, ``fem/exportProgress`` / ``fem/exportCancel`` ``{}`` while it runs
  (``saengine.fem.result_tables``; worker, except progress and cancel)
- Alpha 9 L3, the CFD wind tunnel (``saengine.fem.cfd_wind``; OpenFOAM installed by the user):
  ``cfd/detect`` ``{openfoam?, distribution?}`` -> the installation found and how to install one;
  ``cfd/write`` ``{projectRoot, installation?}`` -> the cases written (nothing runs);
  ``cfd/start`` ``{projectRoot, openfoam?, distribution?}`` -> the background run started;
  ``cfd/status`` / ``cfd/cancel`` ``{projectRoot}`` (answered at once); ``cfd/results``
  ``{projectRoot}`` -> the coefficients, storey forces and the code comparison
- ``office/optimise`` ``{outDir, projectPath, ratesText?, options?}`` -> the cheapest passing
  options per member group (:mod:`saengine.fem.cost_optimisation`; design worker);
  ``office/applyOptimisation`` ``{objectsText, result, accept?}`` -> the new 04 Objects text

Analyses themselves are not run here: the workbench starts
``python -m opensees_studio.run`` per run, so an OpenSees hard exit can never take
this long-lived server down.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from saengine.codes.report_clauses import in_force
from saengine.fem.derive_project import derive_fem
from saengine.fem.studio_tables import tables_for
from saengine.rpc.common import (
    _load_building,
    _load_materials,
    _load_objects,
    _load_osmodel,
    _load_settings,
    _messages,
    _pack_guard,
    _panel_json,
    _results_dir,
    design_report,
    design_required,
    mesh_check,
    register_steel_sections_table,
    register_validation,
    ssi_compare,
    validate_project,
    warm_tanks,
)
from saengine.rpc.shared import _first_line, _read_text


def results_tables(out_dir: str, project_path: str | None = None) -> dict[str, Any]:
    """Every case in ``out_dir/manifest.json`` with its result tables."""
    from opensees_studio.services.persistence import load_project
    from opensees_studio.services.result_store import load_manifest, load_results

    manifest = load_manifest(out_dir)
    project_file = project_path or manifest.get("project")
    project = load_project(project_file) if project_file and Path(project_file).exists() else None

    cases = []
    for entry in manifest["cases"]:
        results = load_results(entry, out_dir)
        cases.append(
            {
                "caseId": entry["case_id"],
                "caseName": entry["case_name"],
                "resultType": entry["result_type"],
                "earlyStop": bool(entry.get("early_stop")),
                "warnings": list(entry.get("warnings", [])),
                "tables": tables_for(results, project),
            }
        )
    # Models derived by SAEngine: the project settings' load combinations of these results.
    # (Not for the pushover model: its single gravity case is no design load case.)
    pushover_model = project is not None and any(
        type(a).__name__ == "PushoverCase" for a in project.analyses
    )
    if (
        project is not None
        and project.meta.author == "SAEngine"
        and project_file
        and not pushover_model
    ):
        import json as _json

        from saengine.structural.combinations import combination_results, settings_beside
        from saengine.structural.thermal import load_corrections

        settings = settings_beside(project_file)
        if settings is not None:
            payload = _json.loads(Path(project_file).read_text(encoding="utf-8"))
            thermal = load_corrections(project_file)
            # The response spectrum design combinations (E = the scaled spectrum), when the
            # project designs from it and its modal-force run is there (fem/seismicDesign).
            from saengine.structural import seismic_design as rs

            seismic = rs.load_summary(out_dir) if rs.design_uses_spectrum(settings) else None
            cases.extend(combination_results(out_dir, payload, settings, thermal, seismic=seismic))
    return {"cases": cases}


def result_list(out_dir: str, project_path: str) -> dict[str, Any]:
    """The results of a run that can be shown in 3D (see ``saengine.fem.display``)."""
    from saengine.fem.display import result_list as listing

    return listing(out_dir, project_path)


def result_view(out_dir: str, project_path: str, key: str, mode: int | None) -> dict[str, Any]:
    """One result's deflected shape and force diagrams (see ``saengine.fem.display``)."""
    from saengine.fem.display import result_view as view

    return view(out_dir, project_path, key, mode)


def strut_and_tie(model: Any, project_path: str | None) -> dict[str, Any]:
    """One strut-and-tie model of a D-region solved and checked
    (``saengine.design.stm_model.check_model``) with the code pack the project of the analysis
    model ``project_path`` chooses; ``{"problems"}`` when the model is not valid."""
    from pydantic import ValidationError

    from saengine.codes import context as code_context
    from saengine.design.stm_model import check_model
    from saengine.library.strut_and_tie import StmModel
    from saengine.pipeline.design_mode import _plain

    try:
        parsed = StmModel.model_validate(model)
    except ValidationError as exc:
        return {"problems": _messages(exc, "Strut-and-tie model"), "checks": [], "ok": False}
    settings = _project_settings(project_path) if project_path else None
    try:
        pack = code_context.pack_for(settings, project_path)
    except Exception:  # noqa: BLE001 - a pack that cannot load: the default's procedure
        pack = None
    with code_context.using(pack):
        return _plain(check_model(parsed))


def strut_and_tie_template(kind: str, parameters: dict[str, float] | None) -> dict[str, Any]:
    """A strut-and-tie model to start from (``saengine.design.stm_model.template``), or
    ``{"error"}``."""
    from saengine.design.stm_model import template

    try:
        return {"model": template(kind, parameters).model_dump(mode="json")}
    except ValueError as exc:
        return {"error": str(exc)}


def _project_settings(project_path: str) -> Any:
    """The project settings of the model ``project_path`` (two folders up), with the site class
    the analysis uses; None when they cannot be read."""
    from pydantic import ValidationError

    from saengine.library.settings import ProjectSettings, read_soil_text, resolve_site_class

    root = Path(project_path).resolve().parent.parent
    try:
        settings = ProjectSettings.model_validate_json(
            (root / "02 Project Settings/project-settings.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        return None
    return resolve_site_class(settings, read_soil_text(root))[0]


def seismic_design(out_dir: str, project_path: str) -> dict[str, Any] | None:
    """The response spectrum design of a run (``saengine.structural.seismic_design.seismic_design``,
    run=True: the modal-force run is made once per analysis run): its scaling, orthogonal rule,
    accidental torsion, drifts and combinations; None when the project designs for earthquake
    from the static cases (``analysis.seismicDesign``)."""
    from saengine.design.check import ensure_seismic_design
    from saengine.pipeline.design_mode import _plain
    from saengine.structural import seismic_design as rs

    settings = _project_settings(project_path)
    if settings is None or not rs.design_uses_spectrum(settings):
        return None
    summary = ensure_seismic_design(out_dir, project_path, settings)
    if summary is None:
        summary = rs.seismic_design(out_dir, project_path, settings, run=False)
    return _plain({k: v for k, v in summary.items() if k != "run"})


def second_order_summary(out_dir: str, project_path: str) -> dict[str, Any] | None:
    """What the P-Delta analysis of a run changed (``saengine.structural.second_order.
    drift_amplification`` with the stories, I and Cd): ``{"method": "pDelta", "stiffness",
    "cases", "notes"}``; ``{"method": "none", "stiffness"}`` for a first-order model."""
    import json

    from saengine.library.settings import derived
    from saengine.pipeline.design_mode import _plain
    from saengine.structural import second_order

    settings = _project_settings(project_path)
    stiffness = getattr(getattr(settings, "analysis", None), "stiffness", None)
    try:
        project = json.loads(Path(project_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not second_order.is_second_order(project):
        return {"method": "none", "stiffness": stiffness, "cases": []}
    levels = _story_levels(project_path)
    values = derived(settings) if settings is not None else {}
    result = second_order.drift_amplification(
        project,
        out_dir,
        levels=levels,
        importance=values.get("seismicImportance"),
        cd=values.get("Cd"),
    )
    return _plain({"method": "pDelta", "stiffness": stiffness, **result})


def nonlinear_stability(out_dir: str, project_path: str, run: bool) -> dict[str, Any]:
    """Alpha 9 L4: the nonlinear stability analysis (GMNIA, cables) of the project's settings
    (``saengine.fem.nonlinear_stability.run_project``) when ``run``, else the last one kept
    beside the results (``{"available": False, "reason"}`` when none was made)."""
    from saengine.fem import nonlinear_stability as ns
    from saengine.pipeline.design_mode import _plain

    if not run:
        found = ns.load_summary(out_dir)
        if found:
            return _plain({**found, "configured": True})
        from saengine.structural.combinations import settings_beside

        settings = settings_beside(project_path)
        configured = getattr(getattr(settings, "analysis", None), "nonlinearStability", None)
        return {
            "available": False,
            "configured": configured is not None,
            "reason": "not run yet" if configured is not None else "not set",
        }
    return _plain(ns.run_project(out_dir, project_path))


def special_structures(project_path: str, run: bool) -> dict[str, Any]:
    """Alpha 9 L9: the project's bridges and special structures (Project Settings): computed
    anew and kept when ``run`` (``saengine.special.project.run_project``), else the last run
    kept beside the analysis model (``{"available": False, "configured", "reason"}`` without
    one). ``project_path``: any file of the project (the analysis model)."""
    from saengine.codes.context import find_project_root
    from saengine.pipeline.design_mode import _plain
    from saengine.special import project as special

    root = find_project_root(project_path) or Path(project_path).parent
    try:
        return _plain(special.run_project(root) if run else special.kept(root))
    except (ValueError, OSError) as error:
        return {"available": False, "configured": True, "reason": str(error)}


def connection_fe(out_dir: str, project_path: str, member: str | None) -> dict[str, Any]:
    """Alpha 9 L6: the CBFEM check of ``member``'s end connection
    (``saengine.fem.connection_fe.check_member_joint``); without a member, the checks made
    on this run (``{"checks": {member: check}}``). ``{"error"}`` when it cannot be made."""
    from saengine.fem import connection_fe as cfe
    from saengine.pipeline.design_mode import _plain

    if not member:
        return {"checks": _plain(cfe.load_checks(out_dir))}
    try:
        return _plain(cfe.check_member_joint(out_dir, project_path, member))
    except (cfe.ConnectionFeError, ValueError, KeyError, OSError) as error:
        return {"error": str(error)}


def _pt_project_root(project_path: str) -> Path:
    from saengine.codes.context import find_project_root

    found = find_project_root(project_path)
    if found is not None:
        return found
    p = Path(project_path).resolve()
    return p if p.is_dir() else p.parent.parent


def pt_propose_layout(
    project_path: str,
    slab_id: str,
    balanced_share: float = 80.0,
    target_precompression: float | None = 1.4,
    cover: float = 25.0,
    banded_direction: str = "auto",
) -> dict[str, Any]:
    """Propose banded and distributed PT tendon groups for ``slab_id`` from the building model."""
    from pydantic import ValidationError

    from saengine.codes.report_clauses import in_force
    from saengine.design import check as design_check
    from saengine.library.bim import BuildingModel
    from saengine.library.materials import MaterialLibrary
    from saengine.library.objects import ObjectLibrary
    from saengine.pipeline.design_mode import _plain

    root = _pt_project_root(project_path)
    settings = _project_settings(str(root / "08 FEM/model.osmodel"))
    try:
        bim = BuildingModel.model_validate_json(
            (root / "06 BIM/bim.json").read_text(encoding="utf-8")
        )
        obj_lib = ObjectLibrary.model_validate_json(
            (root / "04 Objects/objects.json").read_text(encoding="utf-8")
        )
        mat_lib = MaterialLibrary.model_validate_json(
            (root / "03 Materials/materials.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as error:
        return {"error": str(error)}
    types = {o.id: o for o in obj_lib.objects}
    mats = {m.id: m for m in mat_lib.materials}
    try:
        with in_force(root, settings):
            proposal = design_check.propose_slab_tendon_layout(
                bim,
                types,
                mats,
                settings,
                slab_id,
                balanced_share=balanced_share,
                target_precompression=target_precompression,
                cover=cover,
                banded_direction=banded_direction,
            )
    except (TypeError, ValueError, ArithmeticError) as error:
        return {"error": str(error)}
    return _plain(proposal.to_dict())


def pt_apply_layout(
    project_path: str,
    slab_id: str,
    tendons: list[dict[str, Any]],
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Return updated ``06 BIM/bim.json`` text with ``tendons`` written for ``slab_id``."""
    from pydantic import ValidationError

    from saengine.design import prestress
    from saengine.library.bim import BuildingModel

    root = _pt_project_root(project_path)
    try:
        bim = BuildingModel.model_validate_json(
            (root / "06 BIM/bim.json").read_text(encoding="utf-8")
        )
        updated = prestress.apply_tendon_layout(
            bim, slab_id, tendons, replace_existing=replace_existing
        )
    except (OSError, ValidationError, ValueError) as error:
        return {"error": str(error)}
    data = updated.model_dump(mode="json", by_alias=True, exclude_none=True)
    return {
        "bimText": json.dumps(data, indent="\t", ensure_ascii=False) + "\n",
        "count": len(tendons),
    }


def pt_update_settings(
    project_path: str,
    loss_method: str | None = None,
    relative_humidity: float | None = None,
    volume_surface_ratio: float | None = None,
    relaxation_class: str | None = None,
) -> dict[str, Any]:
    """Return updated ``02 Project Settings/project-settings.json`` text with PT loss options."""
    from pydantic import ValidationError

    from saengine.library.settings import ProjectSettings

    root = _pt_project_root(project_path)
    settings_file = root / "02 Project Settings/project-settings.json"
    try:
        settings = ProjectSettings.model_validate_json(settings_file.read_text(encoding="utf-8"))
        patch: dict[str, Any] = {}
        if loss_method is not None:
            patch["lossMethod"] = loss_method
        if relative_humidity is not None:
            patch["relativeHumidity"] = float(relative_humidity)
        if volume_surface_ratio is not None:
            patch["volumeSurfaceRatio"] = float(volume_surface_ratio)
        if relaxation_class is not None:
            patch["relaxationClass"] = relaxation_class
        pt_updated = settings.analysis.prestress.model_copy(update=patch)
        # Re-validate the updated sub-model so range errors are caught cleanly.
        pt_valid = type(pt_updated).model_validate(pt_updated.model_dump(mode="python"))
        analysis_updated = settings.analysis.model_copy(update={"prestress": pt_valid})
        updated = settings.model_copy(update={"analysis": analysis_updated})
    except (OSError, ValidationError, ValueError) as error:
        return {"error": str(error)}
    data = updated.model_dump(mode="json", by_alias=True, exclude_none=True)
    return {
        "settingsText": json.dumps(data, indent="\t", ensure_ascii=False) + "\n",
        "prestress": pt_valid.model_dump(mode="json"),
    }


def _story_levels(project_path: str) -> list[float] | None:
    """The building's storey elevations [m] (``06 BIM/bim.json``); None for a special structure
    or when it cannot be read."""
    from pydantic import ValidationError

    from saengine.library.bim import BuildingModel

    root = Path(project_path).resolve().parent.parent
    try:
        building = BuildingModel.model_validate_json(
            (root / "06 BIM/bim.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        return None
    if building.source is not None and building.source.structure is not None:
        return None
    return sorted({s.elevation / 1e3 for s in building.stories}) or None


def steel_sizing(project_root: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Size Steel Members (issue #286, ``saengine.fem.steel_sizing.size_project``): the
    lightest catalogue section per group, analysis and design iterated; nothing is written."""
    from saengine.fem.steel_sizing import size_project
    from saengine.pipeline.design_mode import _plain

    return _plain(size_project(project_root, options))


def design_proposal(
    out_dir: str, project_path: str, options: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The bars SAEngine proposes per object type and foundation
    (``saengine.fem.proposal.design_proposal``); an unknown mode is a ValueError."""
    from saengine.fem.proposal import design_proposal as propose
    from saengine.pipeline.design_mode import _plain

    return _plain(propose(out_dir, project_path, options))


def design_apply_proposal(
    objects_text: str,
    bim_text: str | None,
    proposal: dict[str, Any],
    floor_plan_text: str | None = None,
    substructure_text: str | None = None,
) -> dict[str, Any]:
    """The part files with a proposal applied, as new texts (``saengine.fem.proposal.apply_proposal``,
    pure). A project without a building model sends no ``bimText``: an empty one is used."""
    from saengine.fem.proposal import apply_proposal

    return apply_proposal(
        objects_text, bim_text or "{}", proposal, floor_plan_text, substructure_text
    )


def design_analysis_changed(
    project_root: str, objects_text: str, bim_text: str | None = None
) -> dict[str, Any]:
    """R3-3: whether the analysis Run All would run again with ``objects_text`` (and
    ``bim_text``) in place of the project's: the analysis model derived from them, stamped as
    Run All stamps the analysis it keeps (``saengine.pipeline.run_state.analysis_inputs_stamp``:
    the model without its meta and its side files), against the stamp kept beside the results
    (``analysis-inputs.json``). ``{"changed": bool}``; ``{"changed": None}`` when it cannot be
    told (no results kept, an input that does not derive): the caller says what it can."""
    import json

    from saengine.codes import context as code_context
    from saengine.design.kept_checks import ANALYSIS_INPUTS_FILE
    from saengine.library.bim import source_stamp
    from saengine.pipeline.run_state import FACES_FILE, SSI_FILE, THERMAL_FILE
    from saengine.structural.model_basics import model_stamp

    root = Path(project_root)
    folder = root / "08 FEM"
    try:
        kept = json.loads((folder / "model.results" / ANALYSIS_INPUTS_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        return {"changed": None}
    if not isinstance(kept, dict) or not isinstance(kept.get("stamp"), str):
        return {"changed": None}
    bim = bim_text if bim_text is not None else _read_text(root / "06 BIM/bim.json")
    materials = _read_text(root / "03 Materials/materials.json")
    settings = _read_text(root / "02 Project Settings/project-settings.json")
    if bim is None or materials is None or settings is None:
        return {"changed": None}
    with code_context.project(root):
        derived = derive_fem(bim, objects_text, materials, settings, None, *_derive_texts(root))
    if not isinstance(derived.get("text"), str):
        return {"changed": None}
    # The side files as Run All writes them from the derivation (absent: "name=").
    sides = {THERMAL_FILE: "thermalText", SSI_FILE: "ssiText", FACES_FILE: "facesText"}
    parts = [model_stamp(derived["text"])] + [
        f"{name}={source_stamp(derived[key]) if isinstance(derived.get(key), str) else ''}"
        for name, key in sides.items()
    ]
    return {"changed": source_stamp("\n".join(parts)) != kept["stamp"]}


def _derive_texts(root: Path) -> tuple[str | None, ...]:
    """The texts :func:`derive_fem` reads beside the model folder (soil report, MEP,
    substructure, member loads, architecture), read from the project ``root``."""
    from saengine.library import architecture as arch_lib
    from saengine.library import line_loads as ll
    from saengine.library import mep as mep_library
    from saengine.library import substructure as substructure_library
    from saengine.library.settings import read_soil_text

    return (
        read_soil_text(root),
        _read_text(root / mep_library.MEP_FILE),
        _read_text(root / substructure_library.SUBSTRUCTURE_FILE),
        _read_text(root / ll.LOADS_FILE),
        _read_text(root / arch_lib.ARCHITECTURE_FILE),
    )


def cfd_detect(openfoam: str | None, distribution: str | None) -> dict[str, Any]:
    """Alpha 9 L3: the user's OpenFOAM (WSL on Windows), or how to install it."""
    from saengine.fem.cfd_wind import service

    return service.detect(openfoam, distribution)


def cfd_write(project_root: str, installation: dict[str, Any] | None) -> dict[str, Any]:
    """Alpha 9 L3: the CFD wind tunnel's cases written, nothing run."""
    from saengine.fem.cfd_wind import service

    return service.write_cases(project_root, installation)


def cfd_start(project_root: str, openfoam: str | None, distribution: str | None) -> dict[str, Any]:
    """Alpha 9 L3: the CFD wind tunnel's run started in the background (the user pressed Run)."""
    from saengine.fem.cfd_wind import service

    return service.start(project_root, openfoam, distribution)


def cfd_status(project_root: str) -> dict[str, Any]:
    """Alpha 9 L3: the CFD run's status and progress."""
    from saengine.fem.cfd_wind import service

    return service.status(project_root)


def cfd_cancel(project_root: str) -> dict[str, Any]:
    """Alpha 9 L3: asks the CFD run to stop."""
    from saengine.fem.cfd_wind import service

    return service.cancel(project_root)


def cfd_results(project_root: str) -> dict[str, Any]:
    """Alpha 9 L3: the CFD coefficients, storey forces and the code comparison."""
    from saengine.fem.cfd_wind import service

    return service.results(project_root)


def story_response(out_dir: str, project_path: str) -> dict[str, Any]:
    """The storey response, modal participation, spectrum and curves of a run (the FEM
    results' charts; ``saengine.fem.story_response``)."""
    from saengine.fem.story_response import story_response as compute

    return compute(out_dir, project_path)


def existing_assessment(out_dir: str, project_path: str) -> dict[str, Any]:
    """Alpha 9 P4: the assessment of an existing building of a run, with the before and after
    comparison of its retrofit (``saengine.fem.existing_building.assessment``)."""
    from saengine.fem.existing_building import assessment

    return assessment(out_dir, project_path)


def member_forces(out_dir: str, project_path: str, member: str) -> dict[str, Any]:
    """A member's section forces and deflection along it for every static case and load
    combination (the member detail window; ``saengine.fem.member_detail``)."""
    from saengine.fem.member_detail import member_forces as compute

    return compute(out_dir, project_path, member)


def column_interaction(out_dir: str, project_path: str, member: str | None) -> dict[str, Any]:
    """The P-M interaction diagrams of the run's concrete columns with their demand points
    (worked out once per run by the design checks; ``saengine.fem.member_detail``)."""
    from saengine.fem.member_detail import column_interaction as compute

    return compute(out_dir, project_path, member)


def export_xlsx(path: str, sheets: list[dict[str, Any]]) -> dict[str, Any]:
    """Result tables written to an Excel workbook (``saengine.structural.table_export``)."""
    from saengine.structural.table_export import write_xlsx

    return write_xlsx(path, sheets)


def _building_height_m(building: Any | None, fallback: float = 12.0) -> float:
    if building is not None and getattr(building, "stories", None):
        tops = [
            float(getattr(s, "elevation", 0.0) or 0.0) + float(getattr(s, "height", 0.0) or 0.0)
            for s in building.stories
        ]
        if tops:
            h = max(tops)
            return h / 1000.0 if h > 200.0 else max(h, 3.0)
    return fallback


def _site_params(settings: Any) -> tuple[str, float, float, float]:
    from saengine.structural import seismic_design

    site = getattr(settings, "site", None)
    occ = getattr(settings, "occupancy", None)
    seis = getattr(settings, "seismic", None)
    wind = getattr(settings, "wind", None)

    site_class = str(getattr(site, "siteClass", None) or "SD")
    z_coeff = getattr(site, "zoneCoefficient", None)
    if z_coeff is None:
        z_coeff = seismic_design.peak_ground_acceleration(settings)
    try:
        z_val = float(z_coeff) if z_coeff is not None else 0.2
    except Exception:  # noqa: BLE001
        z_val = 0.2
    wind_speed = getattr(site, "windSpeed", None)
    try:
        vb = float(wind_speed) if wind_speed is not None else 65.7
    except Exception:  # noqa: BLE001
        vb = 65.7
    r_val = getattr(seis, "r", None)
    try:
        r_fac = float(r_val) if r_val is not None else 8.0
    except Exception:  # noqa: BLE001
        r_fac = 8.0
    _ = (occ, wind)
    return site_class, z_val, vb, r_fac


def _importance_value(settings: Any) -> float:
    occ = getattr(settings, "occupancy", None)
    cat = str(getattr(occ, "category", None) or "II")
    return {"I": 0.85, "II": 1.0, "III": 1.15, "IV": 1.25}.get(cat, 1.0)


def _exposure_value(settings: Any) -> str:
    wind = getattr(settings, "wind", None)
    return str(getattr(wind, "exposure", None) or "B")


@_pack_guard
def fem_notional_loads(
    project_root: str,
    *,
    method: str = "directAnalysis",
    drift: float = 0.0,
    tau: str = "additive",
    height_m: float = 12.0,
) -> dict[str, Any]:
    """Compute notional lateral load coefficients and level gravity notional loads."""
    from saengine.structural import notional_loads

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    h_val = float(height_m) if height_m else _building_height_m(building)

    with in_force(root):
        try:
            coeff = notional_loads.coefficient(method, drift=float(drift), tau=tau, height=h_val)
        except Exception:  # noqa: BLE001
            coeff = notional_loads.sway_coefficient(h_val)
        sway_coeff = notional_loads.sway_coefficient(h_val)
        stab = notional_loads.stability_table()
        imp = notional_loads.sway_imperfection()
        every = notional_loads.every_combination()

    model_path, project = _load_osmodel(root)
    level_rows: list[dict[str, Any]] = []
    if project:
        levels = sorted(
            {
                round(float(n.get("z", 0.0)), 3)
                for n in (project.get("nodes") or [])
                if float(n.get("z", 0.0)) > 0
            }
        )
        raw_levels = notional_loads.level_loads(project, ("D", "L"), levels)
        for z, item in zip(levels, raw_levels, strict=False):
            level_rows.append({"elevationM": z, **item})
    else:
        notes.append("08 FEM/model.osmodel not derived yet; showing code coefficients only.")

    configured = getattr(getattr(settings, "analysis", None), "notionalLoads", None)
    return _panel_json(
        {
            "summary": {
                "method": method,
                "configured": str(configured or method),
                "coefficient": coeff,
                "swayCoefficient": sway_coeff,
                "everyCombination": every,
                "heightM": h_val,
                "modelPresent": model_path is not None,
            },
            "levels": level_rows,
            "tables": {"stability": stab is not None, "swayImperfection": imp is not None},
            "notes": notes,
        }
    )


@_pack_guard
def fem_pattern_live(
    project_root: str,
    *,
    system: str = "rcSmf",
    dead_kpa: float = 5.0,
    live_kpa: float = 2.0,
    adjacent: bool = True,
    alternate: bool = True,
) -> dict[str, Any]:
    """Evaluate code live load patterning requirements and checkerboard patterns."""
    from saengine.structural import pattern_live

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    sys_name = str(getattr(getattr(settings, "seismic", None), "system", None) or system)

    with in_force(root):
        required, reason = pattern_live.patterns_required(
            sys_name, float(dead_kpa), float(live_kpa)
        )
        clause_ref = pattern_live.clause("adjacent")

    xs: tuple[float, ...] = (0.0, 6000.0, 12000.0, 18000.0)
    ys: tuple[float, ...] = (0.0, 6000.0, 12000.0)
    if building is not None and getattr(building, "beams", None):
        x_pts: list[float] = []
        y_pts: list[float] = []
        for bm in building.beams:
            if len(bm.start) >= 2 and len(bm.end) >= 2:
                x_pts.extend([bm.start[0], bm.end[0]])
                y_pts.extend([bm.start[1], bm.end[1]])
        gx = pattern_live.grid_lines(x_pts)
        gy = pattern_live.grid_lines(y_pts)
        if len(gx) >= 2:
            xs = gx
        if len(gy) >= 2:
            ys = gy

    grid = pattern_live.Grid(xs=xs, ys=ys)
    patterns = pattern_live.live_patterns(grid, adjacent=adjacent, alternate=alternate)
    rows = [
        {
            "name": p.name,
            "kind": getattr(p, "kind", ""),
            "loadedPanels": len(getattr(p, "cells", []) or getattr(p, "spans", []) or []),
            "clause": clause_ref,
        }
        for p in patterns
    ]
    return _panel_json(
        {
            "summary": {
                "system": sys_name,
                "deadKpa": float(dead_kpa),
                "liveKpa": float(live_kpa),
                "required": required,
                "reason": reason,
                "patternCount": len(rows),
                "clause": clause_ref,
            },
            "patterns": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_snow_rain_loads(project_root: str) -> dict[str, Any]:
    """Compute code roof snow load and ponding/rain load summary from Project Settings."""
    from saengine.fem import special_loads
    from saengine.structural import snow_load

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)

    with in_force(root):
        snow = snow_load.roof_snow(settings)
        angle = snow_load.roof_angle(settings)
        rain = special_loads.project_rain_load(settings)

    snow_desc = snow_load.describe(snow) if snow else "No snow load configured in site settings."
    if not getattr(settings.site, "snow", None):
        notes.append("Site snow parameters not configured in 02 Project Settings.")
    if not getattr(settings.site, "rain", None):
        notes.append("Site rain intensity not configured in 02 Project Settings.")

    return _panel_json(
        {
            "summary": {
                "roofAngleDeg": angle,
                "rainLoadKpa": rain,
                "snowDescription": snow_desc,
                "snowConfigured": snow is not None,
            },
            "snow": snow or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_thermal_loads(
    project_root: str,
    *,
    uniform: float = 20.0,
    gradient: float = 0.0,
    thickness_mm: float = 200.0,
    e_mpa: float = 25000.0,
    alpha: float = 1e-5,
) -> dict[str, Any]:
    """Evaluate thermal resultants, cached model corrections, and thermal combinations."""
    from saengine.structural import thermal

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    model_path, _project = _load_osmodel(root)

    with in_force(root):
        nt, mt = thermal.plate_thermal_resultants(
            float(e_mpa), 0.2, float(thickness_mm), float(alpha), float(uniform), float(gradient)
        )
        strength = thermal.strength_combinations_with_t()
        service = thermal.service_combinations_with_t(["D", "L"])

    corrections = thermal.load_corrections(model_path) if model_path is not None else None
    if model_path is None:
        notes.append("08 FEM/model.osmodel not found; computed analytical plate resultants.")

    combos = [
        {"kind": "Strength", "name": name, "factors": factors} for name, factors in strength
    ] + [{"kind": "Service", "name": name, "factors": factors} for name, factors in service]

    return _panel_json(
        {
            "summary": {
                "uniformDeltaC": float(uniform),
                "gradientDeltaC": float(gradient),
                "axialResultantKnM": nt,
                "momentResultantKnmM": mt,
                "modelCorrections": bool(corrections),
                "combinationCount": len(combos),
            },
            "combinations": combos,
            "notes": notes,
        }
    )


@_pack_guard
def fem_flood_loads(
    project_root: str,
    *,
    wave_height_m: float = 1.2,
    still_depth_m: float = 2.0,
    pile_width_m: float = 0.5,
    velocity_m_s: float = 2.0,
) -> dict[str, Any]:
    """Compute coastal/flood wave, pile, wall, debris impact, and breakaway loads."""
    from saengine.structural import flood

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    cat = str(getattr(settings.occupancy, "category", None) or "II")
    site_flood = getattr(settings.site, "flood", None)

    with in_force(root):
        covered = flood.covered()
        if not covered:
            notes.append("Active code pack does not tabulate flood loads.")
            return _panel_json(
                {
                    "summary": {"covered": False, "category": cat},
                    "notes": notes,
                }
            )
        ret = flood.return_period(cat)
        gamma = flood.unit_weight(True)
        hb = flood.breaking_wave_height(float(still_depth_m))
        f_pile = flood.breaking_wave_on_pile(hb, float(pile_width_m), True, gamma)
        wall = flood.breaking_wave_on_wall(float(still_depth_m), cat, gamma)
        impact = flood.impact_force(float(velocity_m_s), cat, float(still_depth_m))
        breakaway = flood.breakaway_pressure()
        depth_info = flood.design_depth(site_flood, cat) if site_flood is not None else None

    if site_flood is None:
        notes.append("Site flood parameters not entered in 02 Project Settings; using defaults.")

    return _panel_json(
        {
            "summary": {
                "covered": True,
                "category": cat,
                "returnPeriodYr": ret,
                "unitWeightKnM3": gamma,
                "breakingWaveHeightM": hb,
                "pileWaveForceKn": f_pile,
                "breakawayPressureKpa": breakaway,
                "designDepthM": getattr(depth_info, "depth", None) if depth_info else wave_height_m,
            },
            "wallLoads": wall,
            "impactLoads": impact,
            "notes": notes,
        }
    )


@_pack_guard
def fem_stair_crane_loads(project_root: str) -> dict[str, Any]:
    """Compute stair reaction loads and crane runway wheel/bumper loads."""
    from saengine.fem import cranes, stair_loads

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    _, objs = _load_objects(root, notes)
    _, mats = _load_materials(root, notes)
    building = _load_building(root, notes)

    stairs_summary: dict[str, Any] = {}
    if building is not None:
        with in_force(root):
            try:
                sl = stair_loads.stair_loads(building, objs, mats, settings)
                if sl is not None:
                    stairs_summary = {
                        "count": len(getattr(sl, "stairs", []) or []),
                        "reactions": len(getattr(sl, "reactions", []) or []),
                    }
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Stair loads note: {_first_line(exc)}")

    crane_list = list(getattr(settings, "cranes", None) or [])
    crane_rows: list[dict[str, Any]] = []
    crane_notes: list[str] = []
    if crane_list:
        with in_force(root):
            try:
                crane_rows, crane_notes = cranes.crane_summary(crane_list, objs, mats)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Crane summary note: {_first_line(exc)}")
    else:
        notes.append("No crane runways defined in 02 Project Settings.")

    return _panel_json(
        {
            "summary": {
                "stairFlights": len(getattr(building, "stairs", []) or []) if building else 0,
                "craneCount": len(crane_list),
                "craneSummaryRows": len(crane_rows),
            },
            "stairs": stairs_summary,
            "cranes": crane_rows,
            "notes": notes + crane_notes,
        }
    )


@_pack_guard
def fem_load_combinations(project_root: str) -> dict[str, Any]:
    """List code strength, service, allowable, and configured load combinations."""
    from saengine.structural import combinations

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    model_path, project = _load_osmodel(root)

    present = combinations.model_cases(project) if project else {"D", "L", "Lr", "WX", "WY"}
    with in_force(root):
        strength = combinations.strength_combinations(present)
        service = combinations.service_combinations(present)
        allowable = combinations.allowable_combinations(present)
        design_combos = combinations.design_combinations(settings, present)

    rows: list[dict[str, Any]] = []
    for label, group in (
        ("Strength", strength),
        ("Service", service),
        ("Allowable", allowable),
        ("Design", design_combos),
    ):
        for item in group:
            if isinstance(item, dict):
                rows.append({"kind": label, **item})
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                rows.append({"kind": label, "name": item[0], "factors": item[1]})
            else:
                rows.append({"kind": label, "name": str(item)})

    return _panel_json(
        {
            "summary": {
                "presentCases": sorted(present),
                "strengthCount": len(strength),
                "serviceCount": len(service),
                "allowableCount": len(allowable),
                "designCount": len(design_combos),
                "modelPresent": model_path is not None,
            },
            "combinations": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_spectral_hazard(project_root: str, *, damping: float = 0.05) -> dict[str, Any]:
    """Compute site spectral hazard curve (mapped or zone-based) under the active code pack."""
    from saengine.structural import loads, spectral_hazard

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    site_class, z_val, _vb, r_fac = _site_params(settings)
    imp = _importance_value(settings)

    periods = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0]
    rows: list[dict[str, Any]] = []
    hazard_desc = ""
    mapped = False
    with in_force(root):
        mapped = spectral_hazard.uses_mapped()
        hazard = spectral_hazard.site_hazard(settings.site.spectral, site_class, z=z_val)
        if hazard is not None:
            hazard_desc = spectral_hazard.describe(hazard)
        for t in periods:
            if hazard is not None:
                sa = spectral_hazard.spectral_acceleration(t, hazard)
                coeff = spectral_hazard.response_coefficient(t, hazard, imp, r_fac)
            else:
                sa = loads.normalized_spectrum(t, site_class, damping=float(damping))
                coeff = loads.design_acceleration(
                    t, site_class, z_val, imp, r_fac, damping=float(damping)
                )
            rows.append({"periodS": t, "saG": sa, "cs": coeff})

    return _panel_json(
        {
            "summary": {
                "siteClass": site_class,
                "z": z_val,
                "mappedHazard": mapped,
                "damping": float(damping),
                "r": r_fac,
                "importance": imp,
                "description": hazard_desc or f"Site {site_class}, Z={z_val}",
            },
            "spectrum": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_seismic_summary(project_root: str) -> dict[str, Any]:
    """Summarize Seismic Design Category, drift limits, PGA, and analyzed seismic response."""
    from saengine.structural import seismic_design

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    site_class, z_val, _vb, _r = _site_params(settings)
    occ = str(getattr(settings.occupancy, "category", None) or "II")
    height_m = _building_height_m(building)

    with in_force(root):
        zone = seismic_design.zone_of(z_val)
        sdc = seismic_design.seismic_design_category(zone, site_class, occ, height=height_m)
        pga = seismic_design.peak_ground_acceleration(settings)
        av = seismic_design.vertical_coefficient(settings)
        drift_lim = seismic_design.settings_drift_limit(settings, category=sdc)
        h_note = seismic_design.height_limit_note(settings, sdc, height_m)
        uses_rs = seismic_design.design_uses_spectrum(settings)
        uses_th = seismic_design.design_uses_time_history(settings)

    out_dir = _results_dir(root)
    drifts: list[Any] = []
    irregs: list[Any] = []
    if out_dir is not None:
        try:
            summary = seismic_design.load_summary(out_dir)
            if summary:
                drifts = seismic_design.drift_rows(summary)
                irregs = seismic_design.irregularity_rows(summary)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Seismic results summary warning: {_first_line(exc)}")
    else:
        notes.append("Analysis results not found in 08 FEM/model.results.")

    if h_note:
        notes.append(h_note)

    return _panel_json(
        {
            "summary": {
                "zone": zone,
                "sdc": sdc or "-",
                "pgaG": pga,
                "verticalCoeff": av,
                "driftLimit": drift_lim.get("allowable") if isinstance(drift_lim, dict) else None,
                "usesSpectrum": uses_rs,
                "usesTimeHistory": uses_th,
                "heightM": height_m,
            },
            "driftRows": drifts,
            "irregularityRows": irregs,
            "notes": notes,
        }
    )


@_pack_guard
def fem_ground_motions(project_root: str, *, procedure: str = "linear") -> dict[str, Any]:
    """Inspect ground-motion scaling rules, suite requirements, and configured records."""
    from saengine.structural import records

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    histories = list(getattr(settings.analysis, "timeHistories", None) or [])

    with in_force(root):
        rules = records.rules()
        mod = records.modification(settings, procedure=procedure)
        match = records.matching_rule(settings)
        rule_3 = records.design_rule(3)
        rule_7 = records.design_rule(7)
        suites = records.suites(histories)

    if not histories:
        notes.append("No time-history records configured in Project Settings > Analysis.")

    return _panel_json(
        {
            "summary": {
                "procedure": procedure,
                "modification": mod,
                "matchingRule": str(match) if match is not None else "Standard scaling",
                "ruleFor3Records": rule_3,
                "ruleFor7Records": rule_7,
                "historyCount": len(histories),
                "suiteCount": len(suites),
                "rulesLoaded": rules is not None,
            },
            "suites": [{"suite": k, "indices": v} for k, v in suites.items()],
            "notes": notes,
        }
    )


@_pack_guard
def fem_linear_time_history(project_root: str) -> dict[str, Any]:
    """List linear time-history transient load cases and response summaries if analyzed."""
    from saengine.structural import linear_time_history

    root = Path(project_root)
    notes: list[str] = []
    model_path, project = _load_osmodel(root)
    cases = linear_time_history.transient_cases(project) if project else []

    if model_path is None:
        notes.append("08 FEM/model.osmodel not found.")
    elif not cases:
        notes.append("No transient time-history cases present in the derived model.")

    rows = [
        {
            "id": c.get("id"),
            "name": c.get("name", f"Case {c.get('id', '')}"),
            "steps": len(c.get("series", [])) if isinstance(c.get("series"), list) else None,
        }
        for c in cases
    ]
    return _panel_json(
        {
            "summary": {"modelPresent": model_path is not None, "transientCases": len(cases)},
            "cases": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_irregularities(project_root: str) -> dict[str, Any]:
    """Run pre-analysis plan/vertical regularity check and post-analysis irregularity checks."""
    from saengine.structural import irregularity, seismic_regularity

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    _, objs = _load_objects(root, notes)
    _, mats = _load_materials(root, notes)
    building = _load_building(root, notes)

    pre = None
    if building is not None:
        with in_force(root):
            try:
                pre = seismic_regularity.pre_analysis(building, objs, mats)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Pre-analysis regularity warning: {_first_line(exc)}")

    model_path, project = _load_osmodel(root)
    out_dir = _results_dir(root)
    post = None
    findings: list[Any] = []
    storeys: list[Any] = []
    if out_dir is not None and model_path is not None:
        with in_force(root):
            try:
                post = irregularity.assessment_of(out_dir, model_path, settings=settings)
                if not post and project is not None and building is not None:
                    post = irregularity.assess(project, out_dir, building, objs, mats, settings)
                if post:
                    findings = irregularity.finding_rows(post)
                    storeys = irregularity.storey_rows(post)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Post-analysis irregularity warning: {_first_line(exc)}")
    else:
        notes.append("Run FEM analysis to compute post-analysis drift/torsion irregularities.")

    return _panel_json(
        {
            "summary": {
                "preAnalysisEvaluated": pre is not None,
                "postAnalysisEvaluated": post is not None,
                "findingCount": len(findings),
                "storeyRows": len(storeys),
            },
            "preAnalysis": pre or {},
            "findings": findings,
            "storeys": storeys,
            "notes": notes,
        }
    )


@_pack_guard
def fem_torsional_effects(project_root: str) -> dict[str, Any]:
    """Evaluate code torsional amplification rules and accidental eccentricity diaphragm groups."""
    from saengine.structural import combinations, torsional_effects

    root = Path(project_root)
    notes: list[str] = []
    building = _load_building(root, notes)
    _model_path, project = _load_osmodel(root)
    present = combinations.model_cases(project) if project else {"D", "L", "EX", "EY"}

    with in_force(root):
        rules = torsional_effects.rules()
        groups = torsional_effects.delta_groups(building, present) if building is not None else []
        note = torsional_effects.note(groups) if groups else ""

    if note:
        notes.append(note)
    if building is None:
        notes.append("06 BIM/bim.json required to group storeys for torsional delta effects.")

    return _panel_json(
        {
            "summary": {
                "rulesLoaded": rules is not None,
                "deltaGroupCount": len(groups),
                "presentCases": sorted(present),
            },
            "groups": groups,
            "notes": notes,
        }
    )


@_pack_guard
def fem_two_level_seismic(project_root: str) -> dict[str, Any]:
    """Compute code two-level seismic performance grade and rare-earthquake drift criteria."""
    from saengine.structural import seismic_design, two_level_seismic

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    _site_class, z_val, _vb, _r = _site_params(settings)
    height_m = _building_height_m(building)
    sys_name = str(getattr(settings.seismic, "system", None) or "rcSmf")
    occ = str(getattr(settings.occupancy, "category", None) or "II")

    with in_force(root):
        zone = seismic_design.zone_of(z_val)
        grade = two_level_seismic.seismic_grade(sys_name, height_m, zone, occ)
        g_note = two_level_seismic.grade_note(grade) if grade else ""

    if g_note:
        notes.append(g_note)

    return _panel_json(
        {
            "summary": {
                "system": sys_name,
                "heightM": height_m,
                "zone": zone,
                "occupancy": occ,
                "grade": grade.get("grade") if isinstance(grade, dict) else str(grade or "-"),
            },
            "details": grade or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_floor_spectra(project_root: str) -> dict[str, Any]:
    """Compute nonstructural floor acceleration response spectra ordinates."""
    from saengine.structural import floor_spectra

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)

    with in_force(root):
        tbl = floor_spectra.table()
        periods = floor_spectra.periods_of(tbl) if tbl is not None else []

    if tbl is None:
        notes.append("Active code pack does not define code floor spectra tables.")

    return _panel_json(
        {
            "summary": {"tableLoaded": tbl is not None, "periodCount": len(periods)},
            "periods": list(periods) if hasattr(periods, "__iter__") else [],
            "notes": notes,
        }
    )


@_pack_guard
def fem_isolation_dampers(project_root: str) -> dict[str, Any]:
    """Inspect base isolation bearings, supplemental damper braces, and design summaries."""
    from saengine.fem import dampers
    from saengine.structural import isolation

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    _, objs = _load_objects(root, notes)
    building = _load_building(root, notes)
    fem_dir = root / "08 FEM"

    with in_force(root):
        iso_cov = isolation.covered()
        damp_cov = dampers.covered()
        iso_types = isolation.isolated_types(objs)
        damp_types = dampers.damper_types(objs)
        braces = dampers.damper_braces(building, objs) if building is not None else []
        iso_res = isolation.load(fem_dir) if fem_dir.is_dir() else None
        damp_res = dampers.load(fem_dir) if fem_dir.is_dir() else None

    if not iso_types and not damp_types:
        notes.append("No isolator or supplemental damper object types defined in 04 Objects.")

    return _panel_json(
        {
            "summary": {
                "isolationCovered": iso_cov,
                "dampersCovered": damp_cov,
                "isolatorTypes": len(iso_types),
                "damperTypes": len(damp_types),
                "damperBraces": len(braces),
                "isolationDesignLoaded": iso_res is not None,
                "damperDesignLoaded": damp_res is not None,
            },
            "isolation": iso_res or {},
            "dampers": damp_res or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_wind_speed_factors(project_root: str, *, height_m: float = 0.0) -> dict[str, Any]:
    """Compute height-wise basic/design wind speed factors and velocity pressures."""
    from saengine.structural import loads, wind_speed_factors

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    _sc, _z, vb, _r = _site_params(settings)
    exp = _exposure_value(settings)
    imp = _importance_value(settings)
    h_max = float(height_m) if height_m and height_m > 0 else _building_height_m(building)

    heights = sorted({round(x, 2) for x in [3.0, 6.0, 9.0, 12.0, h_max] if x <= max(h_max, 3.0)})
    rows: list[dict[str, Any]] = []
    top_factors: dict[str, Any] = {}
    top_vd: float | None = None
    top_qz: float | None = None
    with in_force(root):
        try:
            top_factors = wind_speed_factors.factors(h_max, vb, exp, imp)
            top_vd = wind_speed_factors.design_speed(h_max, vb, exp, imp)
            top_qz = wind_speed_factors.design_pressure(h_max, vb, exp, imp)
        except ValueError as error:
            # Speed-factor codes (k1-k4) only; others give the velocity pressure profile below.
            notes.append(f"No wind speed factors in the active code pack ({error}).")
        for z in heights:
            rows.append(
                {
                    "heightM": z,
                    "kz": loads.exposure_coefficient(z, exp),
                    "qzKpa": loads.velocity_pressure(z, vb, exp, imp),
                    "designSpeedMS": (
                        wind_speed_factors.design_speed(z, vb, exp, imp)
                        if top_vd is not None
                        else None
                    ),
                }
            )

    return _panel_json(
        {
            "summary": {
                "basicWindSpeedMS": vb,
                "exposure": exp,
                "importance": imp,
                "roofHeightM": h_max,
                "designSpeedRoofMS": top_vd,
                "designPressureRoofKpa": top_qz,
                **top_factors,
            },
            "profile": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_gust_response(
    project_root: str, *, frequency_hz: float = 1.0, damping: float = 0.02
) -> dict[str, Any]:
    """Compute rigid vs. flexible gust response factor and dynamic wind applicability."""
    from saengine.fem import gust_response
    from saengine.structural import loads

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    _sc, _z, vb, _r = _site_params(settings)
    exp = _exposure_value(settings)
    imp = _importance_value(settings)
    h_m = _building_height_m(building)
    breadth = 18.0
    depth = 12.0

    with in_force(root):
        rules = gust_response.rules()
        applies = gust_response.applies(h_m, breadth, float(frequency_hz))
        rigid_g = loads.gust_factor(h_m, exp)
        flex = loads.flexible_gust_factor(
            h_m, breadth, depth, float(frequency_hz), vb, exp, damping=float(damping)
        )
        try:
            g_detail = gust_response.gust_factor(
                h_m, breadth, float(frequency_hz), vb, exp, imp, damping=float(damping)
            )
        except ValueError as error:
            # The detailed gust factor needs a speed-factor code pack (k1-k4).
            g_detail = None
            notes.append(f"No detailed gust factor for the active code pack ({error}).")
        is_flex = loads.is_flexible(float(frequency_hz))

    return _panel_json(
        {
            "summary": {
                "heightM": h_m,
                "breadthM": breadth,
                "frequencyHz": float(frequency_hz),
                "damping": float(damping),
                "flexibleBuilding": is_flex,
                "gustRuleApplies": applies,
                "rigidGustFactor": rigid_g,
                "rulesLoaded": rules is not None,
            },
            "flexibleTerms": flex or {},
            "gustBreakdown": g_detail or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_peak_velocity_pressure(project_root: str) -> dict[str, Any]:
    """Compute terrain roughness terms, peak velocity pressure q_p(z), and structural factor."""
    from saengine.structural import peak_velocity_pressure

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    _sc, _z, vb, _r = _site_params(settings)
    exp = _exposure_value(settings)
    imp = _importance_value(settings)
    h_m = _building_height_m(building)

    with in_force(root):
        rough = peak_velocity_pressure.roughness_terms(h_m, exp, settings.wind)
        qp = peak_velocity_pressure.peak_velocity_pressure(h_m, vb, exp, imp, settings.wind)
        cs_cd, desc = peak_velocity_pressure.structural_factor(
            h_m, 12.0, settings.wind, width=18.0, speed=vb, terrain=exp
        )

    return _panel_json(
        {
            "summary": {
                "heightM": h_m,
                "terrain": exp,
                "peakPressureKpa": qp,
                "structuralFactorCsCd": cs_cd,
                "basis": desc,
            },
            "roughness": rough,
            "notes": notes,
        }
    )


@_pack_guard
def fem_local_pressures(
    project_root: str, *, tributary_area_m2: float = 10.0, parapet_m: float = 1.0
) -> dict[str, Any]:
    """Compute local cladding and components (C&C) net wind pressures across roof and wall zones."""
    from saengine.fem import local_pressures
    from saengine.structural import loads

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    building = _load_building(root, notes)
    _sc, _z, vb, _r = _site_params(settings)
    exp = _exposure_value(settings)
    imp = _importance_value(settings)
    h_m = _building_height_m(building)

    with in_force(root):
        rules = local_pressures.rules()
        local = local_pressures.local_pressures(
            h_m, 18.0, 12.0, vb, exp, imp, area=float(tributary_area_m2), parapet=float(parapet_m)
        )
        cladding = loads.cladding_pressures(
            h_m, 12.0, vb, exp, imp, area=float(tributary_area_m2), parapet=float(parapet_m)
        )

    return _panel_json(
        {
            "summary": {
                "rulesLoaded": rules is not None,
                "tributaryAreaM2": float(tributary_area_m2),
                "parapetM": float(parapet_m),
                "heightM": h_m,
            },
            "localPressures": local or {},
            "claddingPressures": cladding or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_wind_comfort(
    project_root: str, *, frequency_hz: float = 0.5, damping: float = 0.015
) -> dict[str, Any]:
    """Check serviceability wind-induced floor acceleration against occupancy comfort limits."""
    from saengine.fem import wind_comfort

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    occ = str(getattr(settings.occupancy, "use", None) or "residential")

    with in_force(root):
        rules = wind_comfort.table()
        ratio = wind_comfort.speed_ratio(rules) if rules is not None else None
        limit = (
            wind_comfort.limit_of(occ, float(frequency_hz), rules) if rules is not None else None
        )

    if rules is None:
        notes.append("Active code pack does not specify wind comfort acceleration limits.")

    return _panel_json(
        {
            "summary": {
                "tableLoaded": rules is not None,
                "occupancy": occ,
                "frequencyHz": float(frequency_hz),
                "damping": float(damping),
                "speedRatio": ratio,
                "accelLimitMg": limit,
            },
            "notes": notes,
        }
    )


@_pack_guard
def fem_open_structures(
    project_root: str,
    *,
    solidity: float = 0.35,
    width_m: float = 6.0,
    depth_m: float = 6.0,
    height_m: float = 15.0,
) -> dict[str, Any]:
    """Compute wind force coefficients for open lattice towers, free roofs, and solid signs."""
    from saengine.structural import loads, open_wind

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    _sc, _z, vb, _r = _site_params(settings)
    exp = _exposure_value(settings)
    imp = _importance_value(settings)

    with in_force(root):
        tbl = open_wind.open_buildings_table()
        qh = loads.velocity_pressure(float(height_m), vb, exp, imp)
        gust = loads.gust_factor(float(height_m), exp)
        sign_res = open_wind.solid_sign_wind(
            qh, gust, float(width_m), float(depth_m), float(height_m)
        )
        lat_cf = open_wind.lattice_cf(tbl, float(solidity)) if tbl is not None else None
        twr_cf = open_wind.tower_cf(tbl, float(solidity), "square") if tbl is not None else None

    return _panel_json(
        {
            "summary": {
                "solidity": float(solidity),
                "qhKpa": qh,
                "gustFactor": gust,
                "latticeCf": lat_cf,
                "squareTowerCf": twr_cf,
                "signForceKn": sign_res.get("force") if isinstance(sign_res, dict) else None,
            },
            "signResult": sign_res,
            "notes": notes,
        }
    )


@_pack_guard
def fem_pushover_analysis(project_root: str) -> dict[str, Any]:
    """Inspect plastic hinge rules, performance target displacement rules, and pushover results."""
    from saengine.fem import hinges, pushover_target

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    _model_path, project = _load_osmodel(root)

    with in_force(root):
        p_tbl = pushover_target.table()
        h_tbl = hinges.table()
        assigned = hinges.assign(project) if project else []

    if project is None:
        notes.append("Derive 08 FEM/model.osmodel to inspect member plastic hinge assignments.")

    return _panel_json(
        {
            "summary": {
                "targetRuleLoaded": p_tbl is not None,
                "hingeRuleLoaded": h_tbl is not None,
                "assignedHinges": len(assigned),
                "configured": getattr(settings.analysis, "pushover", None) is not None,
            },
            "notes": notes,
        }
    )


@_pack_guard
def fem_nonlinear_history(project_root: str) -> dict[str, Any]:
    """Inspect nonlinear time-history acceptance criteria and cached response runs."""
    from saengine.fem import nonlinear_history

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    fem_dir = root / "08 FEM"

    with in_force(root):
        tbl = nonlinear_history.table()
        proc = nonlinear_history.target_procedure()
        mean_n = nonlinear_history.mean_from()
    res = nonlinear_history.results_of(fem_dir) if fem_dir.is_dir() else None
    if res is None:
        notes.append("No nonlinear time-history output found in 08 FEM.")

    return _panel_json(
        {
            "summary": {
                "tableLoaded": tbl is not None,
                "targetProcedure": proc,
                "meanFromRecords": mean_n,
                "resultsPresent": res is not None,
            },
            "results": res or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_p_delta_buckling(project_root: str) -> dict[str, Any]:
    """Inspect P-Delta / Direct Analysis options and elastic/inelastic buckling factors."""
    from saengine.fem import buckling
    from saengine.structural import second_order

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    model_path, project = _load_osmodel(root)
    out_dir = _results_dir(root)

    with in_force(root):
        opts = second_order.options_from_settings(settings)
        p_factors = second_order.pdelta_factors()
        grav_factors = second_order.stability_gravity_factors()

    pdelta_res = None
    stab_res = None
    frames_count = 0
    if project:
        try:
            frames, _ = buckling.frames_of(project)
            frames_count = len(frames)
        except Exception:  # noqa: BLE001
            frames_count = 0
    if model_path is not None and out_dir is not None:
        try:
            pdelta_res = second_order_summary(str(out_dir), str(model_path))
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Second-order summary note: {_first_line(exc)}")
        try:
            stab_res = nonlinear_stability(str(out_dir), str(model_path), False)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Stability summary note: {_first_line(exc)}")
    else:
        notes.append("Run FEM analysis to compute P-Delta drift amplification and buckling modes.")

    return _panel_json(
        {
            "summary": {
                "secondOrderOption": opts.secondOrder,
                "stiffness": opts.stiffness,
                "directAnalysis": opts.directAnalysis,
                "bucklingFrames": frames_count,
                "pDeltaComputed": pdelta_res is not None,
                "stabilityComputed": stab_res is not None,
            },
            "pDeltaFactors": p_factors,
            "gravityFactors": grav_factors,
            "secondOrderSummary": pdelta_res or {},
            "stabilitySummary": stab_res or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_staged_construction(project_root: str) -> dict[str, Any]:
    """Inspect staged construction / column shortening configuration and run summary."""
    from saengine.fem import staged

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    model_path, _project = _load_osmodel(root)
    out_dir = _results_dir(root)
    seq = getattr(settings.analysis, "constructionSequence", None)
    td = getattr(settings.analysis, "timeDependent", None)

    model_info = staged.model_of(td) if td is not None else None
    run_res = None
    if out_dir is not None and model_path is not None:
        try:
            run_res = staged.from_run(out_dir, model_path)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Staged results note: {_first_line(exc)}")
    if run_res is None:
        notes.append("No staged construction / column shortening results cached in 08 FEM.")

    return _panel_json(
        {
            "summary": {
                "sequenceConfigured": seq is not None,
                "timeDependentConfigured": td is not None,
                "method": getattr(model_info, "method", "not configured") if model_info else "none",
                "resultsPresent": run_res is not None,
            },
            "results": run_res or {},
            "notes": notes,
        }
    )


@_pack_guard
def fem_creep_shrinkage(
    project_root: str,
    *,
    thickness_mm: float = 200.0,
    humidity: float = 70.0,
    age_days: float = 28.0,
    fck_mpa: float = 28.0,
) -> dict[str, Any]:
    """Compute time-dependent creep coefficient phi, free shrinkage strain, and E/f_c growth."""
    from saengine.structural import concrete_time

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)

    rows: list[dict[str, Any]] = []
    with in_force(root):
        try:
            tbl = concrete_time.table()
            m_name = concrete_time.model_name()
        except Exception:  # noqa: BLE001
            tbl = None
            m_name = "Not covered by active code pack"
        if tbl is None:
            notes.append("Active code pack does not tabulate time-dependent creep/shrinkage.")
            return _panel_json({"summary": {"covered": False, "model": m_name}, "notes": notes})
        for days in (7, 14, 28, 90, 365, 3650):
            phi = concrete_time.creep_phi(
                float(thickness_mm), float(humidity), float(age_days), float(days), float(fck_mpa)
            )
            eps_sh = concrete_time.free_shrinkage(
                float(thickness_mm), float(humidity), float(days), 7.0, float(fck_mpa)
            )
            e_ratio = concrete_time.modulus_ratio(float(days), float(fck_mpa))
            fc_share = concrete_time.strength_share(float(days))
            rows.append(
                {
                    "ageDays": days,
                    "creepPhi": phi,
                    "shrinkageMicrostrain": eps_sh * 1e6 if abs(eps_sh) < 0.01 else eps_sh,
                    "eRatio": e_ratio,
                    "strengthShare": fc_share,
                }
            )

    return _panel_json(
        {
            "summary": {
                "covered": True,
                "model": m_name,
                "thicknessMm": float(thickness_mm),
                "humidityPct": float(humidity),
                "loadingAgeDays": float(age_days),
                "fckMpa": float(fck_mpa),
            },
            "schedule": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_ssi_springs(
    project_root: str,
    *,
    length_m: float = 2.5,
    width_m: float = 2.5,
    depth_m: float = 1.5,
) -> dict[str, Any]:
    """Compute Gazetas footing impedance springs and SSI shear-modulus reduction."""
    from saengine.fem import ssi

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)

    opts = ssi.options_from_settings(settings)
    pga = ssi.peak_acceleration(settings)
    g_ratio = opts.shear_modulus_ratio or ssi.shear_modulus_ratio(pga)
    vs_eff = 220.0
    g0_kpa = 1.85 * vs_eff**2  # ~rho * Vs^2 (kPa)
    soil_raw = _read_text(root / "01 Soil Report/soil-report.json")
    if soil_raw:
        try:
            from saengine.library.soil import SoilReport

            soil_rep = SoilReport.model_validate_json(soil_raw)
            avg = ssi.soil_average(soil_rep, 0.0, float(depth_m) + float(width_m))
            if avg is not None:
                vs_eff = avg.vs
                g0_kpa = avg.g0
        except Exception as error:  # noqa: BLE001
            notes.append(f"Soil report not read ({error}); using nominal Vs = 220 m/s.")
    else:
        notes.append("01 Soil Report/soil-report.json not found; using nominal Vs = 220 m/s.")

    g_eff = g0_kpa * float(g_ratio)
    stiff, embed = ssi.footing_springs(
        g_eff, g_eff, 0.35, float(length_m), float(width_m), depth=float(depth_m)
    )
    return _panel_json(
        {
            "summary": {
                "supports": opts.supports,
                "pgaG": pga,
                "gOverG0": g_ratio,
                "vsMS": vs_eff,
                "g0Kpa": g0_kpa,
                "gEffKpa": g_eff,
                "kxKnM": stiff[0] if len(stiff) > 0 else None,
                "kyKnM": stiff[1] if len(stiff) > 1 else None,
                "kzKnM": stiff[2] if len(stiff) > 2 else None,
            },
            "springs": stiff,
            "embedmentFactors": embed,
            "notes": notes,
        }
    )


@_pack_guard
def fem_sway_drift(project_root: str) -> dict[str, Any]:
    """Inspect code wind sway criteria, storey drift limits, and foundation overturning."""
    from saengine.structural import serviceability

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    group = str(getattr(settings.seismic, "system", None) or "rcSmf")

    with in_force(root):
        tbl = serviceability.table()
        covered = serviceability.covered(group)
        lim_short, lim_basis = serviceability.storey_drift_limit(0.6)
        sway = serviceability.sway_basis()

    return _panel_json(
        {
            "summary": {
                "tableLoaded": tbl is not None,
                "covered": covered,
                "storeyDriftLimit": lim_short,
                "driftBasis": lim_basis,
                "swayLimit": sway[0] if sway else None,
                "swayBasis": sway[2] if sway else "H/400 to H/500",
            },
            "notes": notes,
        }
    )


@_pack_guard
def fem_floor_vibration(
    project_root: str,
    *,
    fn_hz: float = 6.0,
    span_m: float = 6.0,
    area_m2: float = 36.0,
    w_kn: float = 150.0,
) -> dict[str, Any]:
    """Evaluate walking excitation floor vibration acceleration / response factor R."""
    from saengine.fem import floor_vibration

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    occ = str(getattr(settings.occupancy, "use", None) or "residential")

    with in_force(root):
        rules = floor_vibration.table()
        if rules is None:
            notes.append("Active code pack does not include floor vibration tables.")
            return _panel_json({"summary": {"tableLoaded": False}, "notes": notes})
        occupancy_id = rules.areaUses.get(occ, rules.defaultOccupancy)
        check = floor_vibration.check_panel(
            "walking",
            float(fn_hz),
            float(w_kn),
            float(area_m2),
            float(span_m),
            rules.occupancies[occupancy_id],
            rules,
        )

    return _panel_json(
        {
            "summary": {
                "tableLoaded": True,
                "occupancy": occ,
                "frequencyHz": float(fn_hz),
                "spanM": float(span_m),
                **{k: v for k, v in check.items() if isinstance(v, (str, int, float, bool))},
            },
            "details": check,
            "notes": notes,
        }
    )


@_pack_guard
def fem_differential_settlement(project_root: str, *, thermal: bool = False) -> dict[str, Any]:
    """List support differential settlement load combinations and code clause references."""
    from saengine.structural import settlement

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    cfg = getattr(settings.analysis, "settlement", None)

    with in_force(root):
        cl = settlement.clause()
        combos = settlement.strength_combinations_with_st(thermal=bool(thermal))

    rows = [{"name": name, "factors": factors} for name, factors in combos]
    if cfg is None:
        notes.append(
            "No differential settlement supports configured in Project Settings > Analysis."
        )

    return _panel_json(
        {
            "summary": {
                "clause": cl,
                "configured": cfg is not None,
                "includeThermal": bool(thermal),
                "combinationCount": len(rows),
            },
            "combinations": rows,
            "notes": notes,
        }
    )


@_pack_guard
def fem_punching_shear(
    project_root: str,
    *,
    vu_kn: float = 350.0,
    c1_mm: float = 400.0,
    c2_mm: float = 400.0,
    d_mm: float = 180.0,
    fc_mpa: float = 28.0,
) -> dict[str, Any]:
    """Check two-way slab punching shear perimeter, capacity phi*Vc, and stud need."""
    from saengine.design import punching

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    boundary = [(0.0, 0.0), (6000.0, 0.0), (6000.0, 6000.0), (0.0, 6000.0)]
    demand = punching.Demand(vu=float(vu_kn) * 1000.0, combination="U1")

    with in_force(root):
        res = punching.slab_punching(
            centre=(3000.0, 3000.0),
            c1=float(c1_mm),
            c2=float(c2_mm),
            angle=0.0,
            d=float(d_mm),
            boundary=boundary,
            demands=[demand],
            fc=float(fc_mpa),
        )

    if res is None:
        return _panel_json(
            {"summary": {"ok": False}, "notes": notes + ["Could not evaluate punching."]}
        )

    return _panel_json(
        {
            "summary": {
                "location": res.location,
                "perimeterMm": res.b0,
                "depthMm": res.d,
                "vuKn": res.vu / 1000.0,
                "phiVcKn": res.phi_vc / 1000.0,
                "utilisation": res.utilisation,
                "reinforcementNeeded": res.utilisation > 1.0,
                "studLayout": res.reinforcement.text if res.reinforcement else "None required",
            },
            "notes": notes + list(res.notes),
        }
    )


@_pack_guard
def fem_deflection_check(
    project_root: str,
    *,
    ma_knm: float = 45.0,
    fc_mpa: float = 28.0,
    b_mm: float = 300.0,
    h_mm: float = 500.0,
    span_mm: float = 6000.0,
) -> dict[str, Any]:
    """Compute cracking moment, Branson/Bischoff effective I_e, and long-term multiplier."""
    from saengine.design import deflection

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    b, h = float(b_mm), float(h_mm)
    ig = b * h**3 / 12.0
    icr = ig * 0.35

    with in_force(root):
        method = deflection.inertia_method()
        mcr = deflection.cracking_moment(float(fc_mpa), ig, h / 2.0)
        ie = deflection.effective_inertia(float(ma_knm) * 1e6, mcr, ig, icr, method=method)
        lam_delta = deflection.long_term_multiplier(0.005, 2.0)

    return _panel_json(
        {
            "summary": {
                "inertiaMethod": method,
                "igMm4": ig,
                "icrMm4": icr,
                "mcrKnm": mcr / 1e6,
                "maKnm": float(ma_knm),
                "ieMm4": ie,
                "ieOverIg": ie / ig if ig else None,
                "longTermMultiplier": lam_delta,
                "spanOver360Mm": float(span_mm) / 360.0,
            },
            "notes": notes,
        }
    )


@_pack_guard
def fem_crack_control(
    project_root: str,
    *,
    exposure: str = "XC3",
    moment_knm: float = 45.0,
    b_mm: float = 300.0,
    h_mm: float = 500.0,
    bar_mm: float = 16.0,
    as_mm2: float = 804.0,
) -> dict[str, Any]:
    """Compute serviceability bar stress, crack width w_k, and min crack-control steel."""
    from saengine.design import crack_control

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    group = str(getattr(settings.seismic, "system", None) or "rcSmf")
    d_mm = float(h_mm) - 40.0

    with in_force(root):
        covered = crack_control.covered(group)
        stress = crack_control.stress_limits(28.0, 420.0, exposure=exposure)
        cw = crack_control.crack_width(
            float(b_mm),
            float(h_mm),
            d_mm,
            float(as_mm2),
            float(bar_mm),
            30.0,
            float(moment_knm) * 1e6,
            28.0,
        )
        wmax = crack_control.wmax(exposure)
        as_min = crack_control.min_crack_steel(float(b_mm), float(h_mm), 28.0, 420.0)
        l_over_d = crack_control.span_depth_limit(group, 0.006, 0.0, 28.0)

    wk_val = getattr(cw, "wk", None) or getattr(cw, "width", None)
    return _panel_json(
        {
            "summary": {
                "covered": covered,
                "exposure": exposure,
                "wkMm": wk_val,
                "wmaxMm": wmax,
                "passCrackWidth": (wk_val <= wmax) if (wk_val is not None and wmax) else True,
                "minCrackSteelMm2": as_min,
                "spanOverDLimit": l_over_d,
            },
            "stressLimits": stress,
            "notes": notes,
        }
    )


@_pack_guard
def fem_torsion_design(
    project_root: str,
    *,
    tu_knm: float = 15.0,
    vu_kn: float = 120.0,
    b_mm: float = 300.0,
    h_mm: float = 500.0,
    fc_mpa: float = 28.0,
    fy_mpa: float = 420.0,
) -> dict[str, Any]:
    """Compute threshold/cracking torsion and required closed transverse/longitudinal torsion steel."""
    from saengine.design import torsion

    root = Path(project_root)
    notes: list[str] = []
    _load_settings(root, notes)
    sec = torsion.TorsionSection(
        b=float(b_mm),
        h=float(h_mm),
        cover=30.0,
        stirrup_dia=10.0,
        d=float(h_mm) - 30.0 - 10.0 - 10.0,
    )

    with in_force(root):
        t_th = torsion.threshold_torsion(sec, float(fc_mpa))
        t_cr = torsion.cracking_torsion(sec, float(fc_mpa))
        des = torsion.design_torsion(
            sec,
            float(tu_knm) * 1e6,
            float(vu_kn) * 1000.0,
            float(fc_mpa),
            float(fy_mpa),
            float(fy_mpa),
            kind="equilibrium",
        )

    return _panel_json(
        {
            "summary": {
                "thresholdTorsionKnm": t_th / 1e6,
                "crackingTorsionKnm": t_cr / 1e6,
                "tuKnm": float(tu_knm),
                "exceedsThreshold": float(tu_knm) * 1e6 > t_th,
                "alRequiredMm2": getattr(des, "al", None),
                "atOverS": getattr(des, "at_s", None),
            },
            "notes": notes,
        }
    )


@_pack_guard
def fem_capacity_seismic_detailing(project_root: str) -> dict[str, Any]:
    """Check strong-column weak-beam, capacity shear, and ductile seismic detailing scope."""
    from saengine.design import capacity_design, seismic_detailing

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    _, objs = _load_objects(root, notes)
    _, mats = _load_materials(root, notes)
    building = _load_building(root, notes)

    with in_force(root):
        cap_selected = capacity_design.selected()
        scope = seismic_detailing.scope_of(settings, mats, objs, building, root=root)

    return _panel_json(
        {
            "summary": {
                "capacityDesignSelected": cap_selected,
                "seismicSystem": getattr(settings.seismic, "system", None) or "rcSmf",
                "scopeItems": len(scope) if isinstance(scope, (dict, list)) else 0,
            },
            "scope": scope if isinstance(scope, dict) else {"items": scope},
            "notes": notes,
        }
    )


@_pack_guard
def fem_fire_steel_connections(
    project_root: str,
    *,
    bolt_dia_mm: float = 20.0,
    grade: str = "8.8",
    weld_mm: float = 6.0,
    height_m: float = 12.0,
) -> dict[str, Any]:
    """Compute code fire-resistance ratings and bolt/weld capacities plus FE joint checks."""
    from saengine.design import fire_resistance, steel_connections
    from saengine.fem import connection_fe

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    out_dir = _results_dir(root)

    with in_force(root):
        fire_cov = fire_resistance.covered()
        constr = fire_resistance.construction_summary(settings, height=float(height_m))
        ratings = fire_resistance.ratings_of(settings)
        v_bolt = steel_connections.bolt_shear_capacity(grade, float(bolt_dia_mm), planes=1)
        t_bolt, _t_clause = steel_connections.bolt_tension_capacity(grade, float(bolt_dia_mm))
        edge_min = steel_connections.min_edge(float(bolt_dia_mm))
        pitch_min = steel_connections.min_spacing(float(bolt_dia_mm))
        fw = steel_connections.fillet_capacity_per_mm(float(weld_mm), 480.0)

    fe_checks = connection_fe.load_checks(out_dir) if out_dir is not None else None
    if fe_checks is None:
        notes.append("No nonlinear FE steel joint checks cached in 08 FEM/model.results.")

    return _panel_json(
        {
            "summary": {
                "fireCovered": fire_cov,
                "boltDiameterMm": float(bolt_dia_mm),
                "boltGrade": grade,
                "boltShearKn": v_bolt / 1000.0 if v_bolt > 500 else v_bolt,
                "boltTensionKn": t_bolt / 1000.0 if t_bolt > 500 else t_bolt,
                "minEdgeMm": edge_min,
                "minSpacingMm": pitch_min,
                "weldCapacityKnPerMm": fw / 1000.0 if fw > 100 else fw,
                "feChecksCount": len(fe_checks) if isinstance(fe_checks, dict) else 0,
            },
            "constructionSummary": constr,
            "fireRatings": {k: list(v) for k, v in ratings.items()} if ratings else {},
            "notes": notes,
        }
    )


@_pack_guard
def studies_special_structures(project_root: str) -> dict[str, Any]:
    """Inspect chimneys, silos, cooling towers, bridges, and special shell structure analyses."""
    import numpy as np

    from saengine.special import project as sp_project
    from saengine.special import shells

    root = Path(project_root)
    notes: list[str] = []
    settings = _load_settings(root, notes)
    spec_cfg = getattr(settings, "specialStructures", None)

    kept_res: dict[str, Any] = {}
    try:
        kept_res = sp_project.kept(root)
    except Exception:  # noqa: BLE001
        kept_res = {}

    if not kept_res:
        notes.append("No special structure analysis kept yet (06 BIM/special.json).")

    sample_janssen = shells.janssen(6.0, 15.0, 0.5, 0.4, np.array([2.0, 5.0, 10.0]))
    return _panel_json(
        {
            "summary": {
                "configured": spec_cfg is not None,
                "keptResults": bool(kept_res),
                "sampleSiloPressure10mKpa": sample_janssen.get("p")[-1]
                if isinstance(sample_janssen.get("p"), list) and sample_janssen.get("p")
                else None,
            },
            "kept": kept_res,
            "notes": notes,
        }
    )


def optimise(args: dict[str, Any]) -> dict[str, Any]:
    from saengine.fem.cost_optimisation import optimise as run

    try:
        return run(args["outDir"], args["projectPath"], args.get("ratesText"), args.get("options"))
    except (ValueError, OSError) as error:
        return {"problems": [str(error).strip().splitlines()[0]]}


def apply_optimisation(args: dict[str, Any]) -> dict[str, Any]:
    from saengine.fem.cost_optimisation import apply_optimisation as apply

    return apply(args["objectsText"], args["result"], args.get("accept"))


def warm() -> None:
    """What the engine imports ahead of the first request."""
    warm_tanks()


def register(server: Any) -> None:
    """Adds FEM's methods."""
    from saengine.rpc.host import _in_design_worker, _in_worker, _plain

    register_validation(server)
    register_steel_sections_table(server)

    @server.feature("project/validate")
    def _validate(params: Any) -> dict[str, Any]:
        return validate_project(_plain(params)["path"])

    @server.feature("results/tables")
    def _results_tables(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return results_tables(args["outDir"], args.get("projectPath"))

    @server.feature("results/list")
    def _result_list(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return result_list(args["outDir"], args["projectPath"])

    @server.feature("results/view")
    def _result_view(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return result_view(args["outDir"], args["projectPath"], args["key"], args.get("mode"))

    @server.feature("fem/derive")
    def _derive_fem(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return derive_fem(
            args["bimText"],
            args["objectsText"],
            args["materialsText"],
            args["settingsText"],
            args.get("modelFolder"),
            args.get("soilText"),
            args.get("mepText"),
            args.get("substructureText"),
            args.get("loadsText"),
            args.get("architectureText"),
        )

    @server.feature("design/report")
    @_in_design_worker
    def _design_report(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return design_report(args["outDir"], args["projectPath"])

    @server.feature("design/required")
    @_in_design_worker
    def _design_required(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return design_required(args["outDir"], args["projectPath"], args.get("options"))

    @server.feature("design/proposal")
    @_in_design_worker
    def _design_proposal(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return design_proposal(args["outDir"], args["projectPath"], args.get("options"))

    @server.feature("design/strutAndTie")
    def _strut_and_tie(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return strut_and_tie(args["model"], args.get("projectPath"))

    @server.feature("design/strutAndTieTemplate")
    def _strut_and_tie_template(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return strut_and_tie_template(args["template"], args.get("parameters"))

    @server.feature("design/steelSizing")
    @_in_design_worker  # analyses the model again (minutes)
    def _design_steel_sizing(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return steel_sizing(args["projectRoot"], args.get("options"))

    @server.feature("design/applyProposal")
    def _design_apply_proposal(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return design_apply_proposal(
            args["objectsText"],
            args.get("bimText"),
            args["proposal"],
            args.get("floorPlanText"),
            args.get("substructureText"),
        )

    @server.feature("design/analysisChanged")
    @_in_worker  # derives the analysis model (seconds)
    def _design_analysis_changed(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return design_analysis_changed(
            args["projectRoot"], args["objectsText"], args.get("bimText")
        )

    @server.feature("fem/meshCheck")
    @_in_design_worker
    def _mesh_check(params: Any) -> dict[str, Any]:
        return mesh_check(_plain(params)["projectRoot"])

    @server.feature("fem/ssiCompare")
    def _ssi_compare(params: Any) -> dict[str, Any]:
        return ssi_compare(_plain(params)["projectRoot"])

    @server.feature("fem/seismicDesign")
    @_in_design_worker
    def _seismic_design(params: Any) -> dict[str, Any] | None:
        args = _plain(params)
        return seismic_design(args["outDir"], args["projectPath"])

    @server.feature("fem/secondOrder")
    @_in_design_worker
    def _second_order(params: Any) -> dict[str, Any] | None:
        args = _plain(params)
        return second_order_summary(args["outDir"], args["projectPath"])

    @server.feature("fem/nonlinearStability")
    @_in_worker
    def _nonlinear_stability(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return nonlinear_stability(args["outDir"], args["projectPath"], bool(args.get("run")))

    @server.feature("special/structures")
    @_in_worker
    def _special_structures(params: Any) -> dict[str, Any]:
        # Alpha 9 L9: bridges and special structures, kept or computed anew (``run``).
        args = _plain(params)
        return special_structures(args["projectPath"], bool(args.get("run")))

    @server.feature("design/connectionFe")
    @_in_worker
    def _connection_fe(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return connection_fe(args["outDir"], args["projectPath"], args.get("member"))

    @server.feature("design/ptProposeLayout")
    @_in_worker
    def _pt_propose_layout(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return pt_propose_layout(
            args["projectPath"],
            args["slabId"],
            float(args.get("balancedShare", 80.0)),
            args.get("targetPrecompression", 1.4),
            float(args.get("cover", 25.0)),
            str(args.get("bandedDirection", "auto")),
        )

    @server.feature("design/ptApplyLayout")
    @_in_worker
    def _pt_apply_layout(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return pt_apply_layout(
            args["projectPath"],
            args["slabId"],
            list(args.get("tendons") or []),
            bool(args.get("replaceExisting", True)),
        )

    @server.feature("design/ptUpdateSettings")
    @_in_worker
    def _pt_update_settings(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return pt_update_settings(
            args["projectPath"],
            args.get("lossMethod"),
            args.get("relativeHumidity"),
            args.get("volumeSurfaceRatio"),
            args.get("relaxationClass"),
        )

    @server.feature("fem/storyResponse")
    @_in_worker
    def _story_response(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return story_response(args["outDir"], args["projectPath"])

    @server.feature("fem/existingAssessment")
    @_in_worker
    def _existing_assessment(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return existing_assessment(args["outDir"], args["projectPath"])

    @server.feature("fem/memberForces")
    @_in_worker
    def _member_forces(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return member_forces(args["outDir"], args["projectPath"], args["member"])

    @server.feature("fem/columnInteraction")
    @_in_design_worker
    def _column_interaction(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return column_interaction(args["outDir"], args["projectPath"], args.get("member"))

    @server.feature("fem/exportXlsx")
    @_in_worker
    def _export_xlsx(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return export_xlsx(args["path"], args["sheets"])

    @server.feature("fem/tableIndex")
    @_in_worker
    def _table_index(params: Any) -> dict[str, Any]:
        from saengine.fem import result_tables

        args = _plain(params)
        return result_tables.table_index(args["outDir"], args["projectPath"])

    @server.feature("fem/table")
    @_in_worker
    def _table(params: Any) -> dict[str, Any]:
        from saengine.fem import result_tables

        args = _plain(params)
        return result_tables.result_table(
            args["outDir"], args["projectPath"], args["key"], args["table"]
        )

    @server.feature("fem/exportTables")
    @_in_worker
    def _export_tables(params: Any) -> dict[str, Any]:
        from saengine.fem import result_tables

        args = _plain(params)
        try:
            return result_tables.export_xlsx(
                args["outDir"],
                args["projectPath"],
                args["path"],
                args.get("keys"),
                args.get("tables"),
                args.get("extra"),
            )
        except result_tables.ExportCancelled:
            return {"cancelled": True}

    # Alpha 9 L3: the CFD wind tunnel (saengine.fem.cfd_wind.service). Finding OpenFOAM, writing
    # the cases and starting the run in a worker; the run itself is a process of its own, its
    # status and cancel answered at once.
    @server.feature("cfd/detect")
    @_in_worker
    def _cfd_detect(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return cfd_detect(args.get("openfoam"), args.get("distribution"))

    @server.feature("cfd/write")
    @_in_worker
    def _cfd_write(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return cfd_write(args["projectRoot"], args.get("installation"))

    @server.feature("cfd/start")
    @_in_worker
    def _cfd_start(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return cfd_start(args["projectRoot"], args.get("openfoam"), args.get("distribution"))

    @server.feature("cfd/status")
    def _cfd_status(params: Any) -> dict[str, Any]:
        return cfd_status(_plain(params)["projectRoot"])

    @server.feature("cfd/cancel")
    def _cfd_cancel(params: Any) -> dict[str, Any]:
        return cfd_cancel(_plain(params)["projectRoot"])

    @server.feature("cfd/results")
    @_in_worker
    def _cfd_results(params: Any) -> dict[str, Any]:
        return cfd_results(_plain(params)["projectRoot"])

    @server.feature("fem/exportProgress")
    def _export_progress(params: Any) -> dict[str, Any]:
        from saengine.fem import result_tables

        return result_tables.export_progress()

    @server.feature("fem/exportCancel")
    def _export_cancel(params: Any) -> dict[str, Any]:
        from saengine.fem import result_tables

        return result_tables.cancel_export()

    @server.feature("fem/notionalLoads")
    def _fem_notional_loads(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_notional_loads(
            args["projectRoot"],
            method=str(args.get("method") or "directAnalysis"),
            drift=float(args.get("drift") or 0.0),
            tau=str(args.get("tau") or "additive"),
            height_m=float(args.get("heightM") or 0.0),
        )

    @server.feature("fem/patternLive")
    def _fem_pattern_live(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_pattern_live(
            args["projectRoot"],
            system=str(args.get("system") or "rcSmf"),
            dead_kpa=float(args.get("deadKpa") or 5.0),
            live_kpa=float(args.get("liveKpa") or 2.0),
            adjacent=bool(args.get("adjacent") if args.get("adjacent") is not None else True),
            alternate=bool(args.get("alternate") if args.get("alternate") is not None else True),
        )

    @server.feature("fem/snowRainLoads")
    def _fem_snow_rain_loads(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_snow_rain_loads(args["projectRoot"])

    @server.feature("fem/thermalLoads")
    def _fem_thermal_loads(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_thermal_loads(
            args["projectRoot"],
            uniform=float(args.get("uniform") or 20.0),
            gradient=float(args.get("gradient") or 0.0),
            thickness_mm=float(args.get("thicknessMm") or 200.0),
            e_mpa=float(args.get("eMpa") or 25000.0),
            alpha=float(args.get("alpha") or 1e-5),
        )

    @server.feature("fem/floodLoads")
    def _fem_flood_loads(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_flood_loads(
            args["projectRoot"],
            wave_height_m=float(args.get("waveHeightM") or 1.2),
            still_depth_m=float(args.get("stillDepthM") or 2.0),
            pile_width_m=float(args.get("pileWidthM") or 0.5),
            velocity_m_s=float(args.get("velocityMS") or 2.0),
        )

    @server.feature("fem/stairCraneLoads")
    def _fem_stair_crane_loads(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_stair_crane_loads(args["projectRoot"])

    @server.feature("fem/loadCombinations")
    def _fem_load_combinations(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_load_combinations(args["projectRoot"])

    @server.feature("fem/spectralHazard")
    def _fem_spectral_hazard(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_spectral_hazard(
            args["projectRoot"],
            damping=float(args.get("damping") or 0.05),
        )

    @server.feature("fem/seismicSummary")
    @_in_worker
    def _fem_seismic_summary(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_seismic_summary(args["projectRoot"])

    @server.feature("fem/groundMotions")
    def _fem_ground_motions(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_ground_motions(
            args["projectRoot"],
            procedure=str(args.get("procedure") or "linear"),
        )

    @server.feature("fem/linearTimeHistory")
    def _fem_linear_time_history(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_linear_time_history(args["projectRoot"])

    @server.feature("fem/irregularities")
    @_in_worker
    def _fem_irregularities(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_irregularities(args["projectRoot"])

    @server.feature("fem/torsionalEffects")
    def _fem_torsional_effects(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_torsional_effects(args["projectRoot"])

    @server.feature("fem/twoLevelSeismic")
    def _fem_two_level_seismic(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_two_level_seismic(args["projectRoot"])

    @server.feature("fem/floorSpectra")
    def _fem_floor_spectra(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_floor_spectra(args["projectRoot"])

    @server.feature("fem/isolationDampers")
    def _fem_isolation_dampers(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_isolation_dampers(args["projectRoot"])

    @server.feature("fem/windSpeedFactors")
    def _fem_wind_speed_factors(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_wind_speed_factors(
            args["projectRoot"],
            height_m=float(args.get("heightM") or 0.0),
        )

    @server.feature("fem/gustResponse")
    def _fem_gust_response(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_gust_response(
            args["projectRoot"],
            frequency_hz=float(args.get("frequencyHz") or 1.0),
            damping=float(args.get("damping") or 0.02),
        )

    @server.feature("fem/peakVelocityPressure")
    def _fem_peak_velocity_pressure(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_peak_velocity_pressure(args["projectRoot"])

    @server.feature("fem/localPressures")
    def _fem_local_pressures(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_local_pressures(
            args["projectRoot"],
            tributary_area_m2=float(args.get("tributaryAreaM2") or 10.0),
            parapet_m=float(args.get("parapetM") or 1.0),
        )

    @server.feature("fem/windComfort")
    def _fem_wind_comfort(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_wind_comfort(
            args["projectRoot"],
            frequency_hz=float(args.get("frequencyHz") or 0.5),
            damping=float(args.get("damping") or 0.015),
        )

    @server.feature("fem/openStructures")
    def _fem_open_structures(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_open_structures(
            args["projectRoot"],
            solidity=float(args.get("solidity") or 0.35),
            width_m=float(args.get("widthM") or 6.0),
            depth_m=float(args.get("depthM") or 6.0),
            height_m=float(args.get("heightM") or 15.0),
        )

    @server.feature("fem/pushoverAnalysis")
    def _fem_pushover_analysis(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_pushover_analysis(args["projectRoot"])

    @server.feature("fem/nonlinearHistory")
    def _fem_nonlinear_history(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_nonlinear_history(args["projectRoot"])

    @server.feature("fem/pDeltaBuckling")
    @_in_worker
    def _fem_p_delta_buckling(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_p_delta_buckling(args["projectRoot"])

    @server.feature("fem/stagedConstruction")
    def _fem_staged_construction(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_staged_construction(args["projectRoot"])

    @server.feature("fem/creepShrinkage")
    def _fem_creep_shrinkage(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_creep_shrinkage(
            args["projectRoot"],
            thickness_mm=float(args.get("thicknessMm") or 200.0),
            humidity=float(args.get("humidity") or 70.0),
            age_days=float(args.get("ageDays") or 28.0),
            fck_mpa=float(args.get("fckMpa") or 28.0),
        )

    @server.feature("fem/ssiSprings")
    def _fem_ssi_springs(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_ssi_springs(
            args["projectRoot"],
            length_m=float(args.get("lengthM") or 2.5),
            width_m=float(args.get("widthM") or 2.5),
            depth_m=float(args.get("depthM") or 1.5),
        )

    @server.feature("fem/swayDrift")
    def _fem_sway_drift(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_sway_drift(args["projectRoot"])

    @server.feature("fem/floorVibration")
    def _fem_floor_vibration(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_floor_vibration(
            args["projectRoot"],
            fn_hz=float(args.get("fnHz") or 6.0),
            span_m=float(args.get("spanM") or 6.0),
            area_m2=float(args.get("areaM2") or 36.0),
            w_kn=float(args.get("wKn") or 150.0),
        )

    @server.feature("fem/differentialSettlement")
    def _fem_differential_settlement(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_differential_settlement(
            args["projectRoot"],
            thermal=bool(args.get("thermal") or False),
        )

    @server.feature("fem/punchingShear")
    def _fem_punching_shear(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_punching_shear(
            args["projectRoot"],
            vu_kn=float(args.get("vuKn") or 350.0),
            c1_mm=float(args.get("c1Mm") or 400.0),
            c2_mm=float(args.get("c2Mm") or 400.0),
            d_mm=float(args.get("dMm") or 180.0),
            fc_mpa=float(args.get("fcMpa") or 28.0),
        )

    @server.feature("fem/deflectionCheck")
    def _fem_deflection_check(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_deflection_check(
            args["projectRoot"],
            ma_knm=float(args.get("maKnm") or 45.0),
            fc_mpa=float(args.get("fcMpa") or 28.0),
            b_mm=float(args.get("bMm") or 300.0),
            h_mm=float(args.get("hMm") or 500.0),
            span_mm=float(args.get("spanMm") or 6000.0),
        )

    @server.feature("fem/crackControl")
    def _fem_crack_control(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_crack_control(
            args["projectRoot"],
            exposure=str(args.get("exposure") or "XC3"),
            moment_knm=float(args.get("momentKnm") or 45.0),
            b_mm=float(args.get("bMm") or 300.0),
            h_mm=float(args.get("hMm") or 500.0),
            bar_mm=float(args.get("barMm") or 16.0),
            as_mm2=float(args.get("asMm2") or 804.0),
        )

    @server.feature("fem/torsionDesign")
    def _fem_torsion_design(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_torsion_design(
            args["projectRoot"],
            tu_knm=float(args.get("tuKnm") or 15.0),
            vu_kn=float(args.get("vuKn") or 120.0),
            b_mm=float(args.get("bMm") or 300.0),
            h_mm=float(args.get("hMm") or 500.0),
            fc_mpa=float(args.get("fcMpa") or 28.0),
            fy_mpa=float(args.get("fyMpa") or 420.0),
        )

    @server.feature("fem/capacitySeismicDetailing")
    def _fem_capacity_seismic_detailing(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_capacity_seismic_detailing(args["projectRoot"])

    @server.feature("fem/fireSteelConnections")
    def _fem_fire_steel_connections(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return fem_fire_steel_connections(
            args["projectRoot"],
            bolt_dia_mm=float(args.get("boltDiaMm") or 20.0),
            grade=str(args.get("grade") or "8.8"),
            weld_mm=float(args.get("weldMm") or 6.0),
            height_m=float(args.get("heightM") or 12.0),
        )

    @server.feature("studies/specialStructures")
    def _studies_special_structures(params: Any) -> dict[str, Any]:
        args = _plain(params)
        return studies_special_structures(args["projectRoot"])

    @server.feature("office/optimise")
    @_in_design_worker
    def _office_optimise(params: Any) -> dict[str, Any]:
        return optimise(_plain(params))

    @server.feature("office/applyOptimisation")
    def _office_applyOptimisation(params: Any) -> dict[str, Any]:
        return apply_optimisation(_plain(params))
