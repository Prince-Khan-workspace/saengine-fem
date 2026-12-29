"""Analysis Charts - Dynamics tab: mode shapes, frequencies, mass participation, time history, and floor spectra."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from saengine.codes import context as code_context
from saengine.codes.report_clauses import in_force
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    checkbox,
    feature,
    number,
    result,
    select,
    story_results,
    table,
    table_results,
    text,
)
from saengine.features.fem_charts_envelopes import listed
from saengine.features.fem_charts_time_series import (
    case_field,
    history,
    point_name,
    transient_entries,
)
from saengine.features.fem_common import (
    load_settings,
    optional_osmodel,
    require_results,
    results_dir,
)
from saengine.fem import result_tables
from saengine.structural import floor_spectra as fem_floor_spectra
from saengine.structural import loads, second_order, seismic_design

G = 9.80665


def _response(ctx: FeatureContext) -> dict[str, Any]:
    return story_results.view(*require_results(ctx))


def _modes(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """The modes with a period: ``mode``, ``period`` [s], ``ux``, ``uy`` (shares of the mass)."""
    found = [m for m in resp["modes"] if m.get("period")]
    if not found:
        raise FeatureInputError(
            "The last analysis has no modes of vibration. Run the analysis with the masses of the "
            "building (Project Settings, Mass source)."
        )
    return found


def _percent(share: float | None) -> float | None:
    return None if share is None else 100.0 * share


def _site(ctx: FeatureContext) -> tuple[Any, dict[str, Any]]:
    """The project settings with the site class the analysis uses, and their code values."""
    from saengine.library.settings import derived, read_soil_text, resolve_site_class

    settings = load_settings(ctx)
    if ctx.root is not None:
        settings, _ = resolve_site_class(settings, read_soil_text(ctx.root))
    return settings, derived(settings)


@dataclass(frozen=True)
class _Modal:
    """The modal results of the run with the model they are of."""

    project: dict[str, Any]
    model_path: Path
    results: Any
    levels: list[tuple[str, float]]  # bottom up, without the base
    floors: list[list[int]]  # the nodes with mass at each level


def _modal(ctx: FeatureContext) -> _Modal:
    from saengine.structural.results import load_cached

    out_dir, model_path = require_results(ctx)
    manifest = json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))
    entry = next((e for e in manifest["cases"] if e.get("result_type") == "ModalResults"), None)
    resp = _response(ctx)
    _modes(resp)
    if entry is None or not resp["cases"]:
        raise FeatureInputError("The last analysis has no mode shapes.")
    results = load_cached(entry, out_dir)
    if not results.mode_shapes:
        raise FeatureInputError("The last analysis kept no mode shapes. Run it again.")
    project = json.loads(Path(model_path).read_text(encoding="utf-8"))
    levels = [(lv["name"], float(lv["z"])) for lv in resp["cases"][0]["levels"]][1:]
    floors = fem_floor_spectra._floor_nodes(project, [z for _, z in levels])
    return _Modal(project, Path(model_path), results, levels, floors)


def floor_shape(
    shape: dict[int, Any], floors: list[list[int]], masses: dict[int, float]
) -> list[dict[str, float] | None]:
    """The movement of each floor in a mode, 1 being the largest horizontal movement of any
    point: ``ux``, ``uy`` of its centre of mass, ``largest`` of its points and ``rz`` [rad per
    m of the largest]. None for a floor without results."""
    moved = {int(n): np.asarray(v, dtype=float) for n, v in shape.items()}
    size = max((math.hypot(v[0], v[1]) for v in moved.values()), default=0.0)
    if size <= 0:
        raise FeatureInputError("This mode has no horizontal movement.")
    out: list[dict[str, float] | None] = []
    for nodes in floors:
        found = [(masses.get(n, 0.0), moved[n] / size) for n in nodes if n in moved]
        total = sum(m for m, _ in found)
        if not total:
            out.append(None)
            continue
        out.append(
            {
                "ux": sum(m * v[0] for m, v in found) / total,
                "uy": sum(m * v[1] for m, v in found) / total,
                "rz": sum(m * v[5] for m, v in found) / total if len(found[0][1]) > 5 else 0.0,
                "largest": max(math.hypot(v[0], v[1]) for _, v in found),
            }
        )
    return out


def node_masses(project: dict[str, Any]) -> dict[int, float]:
    """The horizontal mass of the nodes of a model [kg]."""
    return {
        int(n["id"]): float((n.get("mass") or [0.0])[0] or 0.0) for n in project.get("nodes", [])
    }


@feature(
    "femDynamics.modeShapes",
    "Mode Shapes",
    part="fem",
    fields=[number("modeIndex", "Mode number", 1, min=1, max=50)],
    requires_project=True,
)
def mode_shapes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the shape of a mode floor by floor, and the period and mass share of every mode."""
    modes = _modes(_response(ctx))
    wanted = int(values["modeIndex"])
    mode = next((m for m in modes if m["mode"] == wanted), None)
    if mode is None:
        raise FeatureInputError(f"The last analysis has modes 1 to {modes[-1]['mode']}.")
    modal = _modal(ctx)
    shape = modal.results.mode_shapes.get(wanted)
    if not shape:
        raise FeatureInputError(f"The last analysis kept no shape of mode {wanted}.")
    found = floor_shape(shape, modal.floors, node_masses(modal.project))
    shape_rows = [
        {"level": name, "zM": z, **(moved or dict.fromkeys(("ux", "uy", "rz", "largest")))}
        for (name, z), moved in zip(modal.levels, found, strict=True)
    ]
    # Where the floors' centres hardly move but their edges do, the mode twists the building.
    centre = max((math.hypot(m["ux"], m["uy"]) for m in found if m), default=0.0)
    sway = {a: max((abs(m[a]) for m in found if m), default=0.0) for a in ("ux", "uy")}
    kind = "Twisting" if centre < 0.5 else "Sway in X" if sway["ux"] >= sway["uy"] else "Sway in Y"
    return result(
        summary={
            "modesAvailable": len(modes),
            "selectedMode": wanted,
            "periodS": mode["period"],
            "shape": kind,
            "massXPct": _percent(mode["ux"]),
            "massYPct": _percent(mode["uy"]),
            "t1S": modes[0]["period"],
        },
        tables=[
            table(
                f"Shape of mode {wanted} (1 = the largest movement of any point)",
                [
                    ("level", "Level"),
                    ("zM", "Elev", "m"),
                    ("ux", "UX of the floor's centre"),
                    ("uy", "UY of the floor's centre"),
                    ("rz", "Rotation", "rad/m"),
                    ("largest", "Largest of its points"),
                ],
                shape_rows,
            ),
            table(
                "Modes of the last analysis",
                [
                    ("mode", "Mode"),
                    ("periodS", "T", "s"),
                    ("freqHz", "f", "Hz"),
                    ("ux", "Mass in X", "%"),
                    ("uy", "Mass in Y", "%"),
                ],
                [
                    {
                        "mode": m["mode"],
                        "periodS": m["period"],
                        "freqHz": 1.0 / m["period"],
                        "ux": _percent(m["ux"]),
                        "uy": _percent(m["uy"]),
                    }
                    for m in modes
                ],
            ),
        ],
        notes=["A mode shape has no size or sign of its own: only its proportions mean something."],
    )


@feature(
    "femDynamics.frequencies",
    "Frequencies",
    part="fem",
    fields=[],
    requires_project=True,
)
def frequencies(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Tabulate circular frequencies ω, cyclic frequencies f [Hz], and periods T [s]."""
    rows = [
        {
            "mode": m["mode"],
            "periodS": m["period"],
            "freqHz": 1.0 / m["period"],
            "omegaRadS": 2.0 * math.pi / m["period"],
        }
        for m in _modes(_response(ctx))
    ]
    return result(
        summary={
            "modeCount": len(rows),
            "f1Hz": rows[0]["freqHz"],
            "t1S": rows[0]["periodS"],
            "highestHz": rows[-1]["freqHz"],
        },
        tables=[
            table(
                "Natural periods and frequencies",
                [
                    ("mode", "Mode"),
                    ("periodS", "Period", "s"),
                    ("freqHz", "Freq", "Hz"),
                    ("omegaRadS", "ω", "rad/s"),
                ],
                rows,
            )
        ],
        notes=["f = 1/T and ω = 2πf."],
    )


def _participation(resp: dict[str, Any]) -> tuple[list[dict[str, Any]], float | None]:
    """Per mode its mass shares and their running sums [%], and the share the modes must reach."""
    modes = _modes(resp)
    if all(m["ux"] is None and m["uy"] is None for m in modes):
        raise FeatureInputError("The last analysis has no mass participation of its modes.")
    sums = {"ux": 0.0, "uy": 0.0}
    rows = []
    for m in modes:
        for axis in sums:
            sums[axis] += 100.0 * (m[axis] or 0.0)
        rows.append(
            {
                "mode": m["mode"],
                "periodS": m["period"],
                "uxPct": _percent(m["ux"]),
                "sumUxPct": sums["ux"],
                "uyPct": _percent(m["uy"]),
                "sumUyPct": sums["uy"],
            }
        )
    return rows, _percent((resp.get("modal") or {}).get("required"))


@feature(
    "femDynamics.massParticipation",
    "Mass Participation",
    part="fem",
    fields=[],
    requires_project=True,
)
def mass_participation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Report the share of the mass each mode moves and whether the modes together are enough."""
    rows, required = _participation(_response(ctx))
    x, y = rows[-1]["sumUxPct"], rows[-1]["sumUyPct"]
    problems = [
        f"The {len(rows)} modes move {total:.1f} % of the mass in {axis}; {required:g} % are "
        "required. Extract more modes."
        for axis, total in (("X", x), ("Y", y))
        if required and total < required
    ]
    return result(
        summary={
            "modes": len(rows),
            "cumulativeUxPct": x,
            "cumulativeUyPct": y,
            "requiredPct": required,
            "ok": not problems if required else None,
        },
        tables=[
            table(
                "Modal mass participation ratios",
                [
                    ("mode", "Mode"),
                    ("periodS", "T", "s"),
                    ("uxPct", "UX", "%"),
                    ("sumUxPct", "ΣUX", "%"),
                    ("uyPct", "UY", "%"),
                    ("sumUyPct", "ΣUY", "%"),
                ],
                rows,
            )
        ],
        notes=["Of the mass that can move in each direction."],
        problems=problems,
    )


@feature(
    "femDynamics.timeHistoryPlots",
    "Time History Plots",
    part="fem",
    fields=[case_field(), text("nodeFilter", "Point (blank = all)", "")],
    requires_project=True,
)
def time_history_plots(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the peak displacements of every point in a time history, and when they happen."""
    found = transient_entries(ctx)
    entry = table_results.choose(found, values["caseName"]) if values["caseName"] else found[0]
    peaks = table_results.read(ctx, entry, "history:0")
    starts = {"node": "Node", "ux": "|ux|", "uy": "|uy|", "uz": "|uz|", "tS": "At time"}
    columns = {
        name: next((k for k, _, _ in peaks.columns if k.startswith(start)), start)
        for name, start in starts.items()
    }
    peaks.need(*columns.values())
    wanted = values["nodeFilter"].strip().lower()
    rows = []
    for r in peaks.rows:
        node = int(float(r[columns["node"]]))
        point = point_name(ctx, node)
        if wanted and wanted not in point.lower():
            continue
        # The table is in metres.
        rows.append(
            {"node": node, "point": point}
            | {k: 1e3 * float(r[columns[k]]) for k in ("ux", "uy", "uz")}
            | {"tS": float(r[columns["tS"]])}
        )
    if not rows:
        raise FeatureInputError(f"No point is called {values['nodeFilter'].strip()!r}.")
    rows.sort(key=lambda r: -max(r["ux"], r["uy"]))
    top = rows[0]
    axis = "X" if top["ux"] >= top["uy"] else "Y"
    # The table has the time of the largest movement in all directions together.
    moved = history(ctx, str(entry["key"]), top["node"], "disp", axis)
    at = float(moved.time[int(np.argmax(np.abs(moved.values)))])
    notes = [
        (
            "Largest magnitudes, from the position under the dead loads. Those of X, Y and Z need not "
            "happen together: the time is of the largest movement in all three. Time Series Chart "
            "draws the history of a point."
        )
    ]
    return result(
        summary={
            "transientCases": len(found),
            "case": peaks.label,
            "points": len(rows),
            "peakMm": max(top["ux"], top["uy"]),
            "direction": axis,
            "atPoint": top["point"],
            "atTimeS": at,
        },
        tables=[
            table(
                f"Peak displacements ({peaks.label})",
                [
                    ("point", "Point"),
                    ("ux", "|Ux|", "mm"),
                    ("uy", "|Uy|", "mm"),
                    ("uz", "|Uz|", "mm"),
                    ("tS", "Largest movement in all at", "s"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.dampingRatios",
    "Damping Ratios",
    part="fem",
    fields=[number("modalDampingPct", "Constant modal damping", 5.0, unit="%", min=0.5, max=25.0)],
    requires_project=False,
)
def damping_ratios(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the spectrum's correction factor η for a damping ratio and the modes it is for."""
    pct = values["modalDampingPct"]
    with in_force(ctx.root):
        eta = loads.damping_correction(pct / 100.0)
    modes = (_response(ctx)["modes"] if results_dir(ctx) else None) or []
    rows = [
        {
            "mode": f"Mode {m['mode']}",
            "periodS": m["period"],
            "dampingPct": pct,
            "spectralFactorEta": eta,
        }
        for m in modes
    ] or [{"mode": "All modes", "periodS": None, "dampingPct": pct, "spectralFactorEta": eta}]
    own = load_settings(ctx).seismic.damping if ctx.root is not None else None
    notes = ["One damping ratio for all modes; η multiplies the spectrum at that damping."]
    if ctx.root is not None:
        notes.append(
            f"The project's analysis uses {100 * own:g} %."
            if own
            else "The project's analysis uses the damping of the code pack's spectrum."
        )
    return result(
        summary={
            "dampingPct": pct,
            "spectralEta": eta,
            "projectDampingPct": _percent(own),
        },
        tables=[
            table(
                "Modal damping assignment",
                [
                    ("mode", "Mode"),
                    ("periodS", "T", "s"),
                    ("dampingPct", "ξ", "%"),
                    ("spectralFactorEta", "η"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.baseReaction",
    "Base Reaction",
    part="fem",
    fields=[
        text(
            "caseFilter",
            "Case or combination (blank = all load cases)",
            "",
            help="A code or name (EX), or 'combinations' for all of them.",
        )
    ],
    requires_project=True,
)
def base_reaction(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the total reactions of the supports, forces and moments, of the last analysis."""
    resp = _response(ctx)
    wanted = values["caseFilter"].strip()
    if wanted.lower() == "combinations":
        chosen = resp["combinations"]
    elif wanted:
        chosen = [story_results.find([*resp["cases"], *resp["combinations"]], wanted)]
    else:
        chosen = resp["cases"]
    keys = ("fxKn", "fyKn", "fzKn", "mxKnM", "myKnM", "mzKnM")
    rows = [
        {"case": c["label"], **{k: c["baseReaction"].get(k) for k in keys}}
        for c in chosen
        if c.get("baseReaction")
    ]
    without = [c["label"] for c in chosen if not c.get("baseReaction")]
    if not rows:
        raise FeatureInputError(
            f"The last analysis has no base reaction of {', '.join(without) or 'combinations'}."
            + (
                " Direction Results has the base shears of the response spectra."
                if any(c["kind"] == "spectrum" for c in chosen)
                else ""
            )
        )

    def largest(key: str) -> dict[str, Any]:
        return max(rows, key=lambda r: abs(r[key] or 0.0))

    notes = ["Sums of the support reactions in global axes: what the supports do to the building."]
    if without:
        notes.append(f"Without a total: {', '.join(without)}.")
        if any(c["kind"] == "spectrum" for c in chosen):
            notes.append(
                "A response spectrum has no signed total: Direction Results has its base shear."
            )
    vertical, x, y = largest("fzKn"), largest("fxKn"), largest("fyKn")
    return result(
        summary={
            "cases": len(rows),
            "largestFzKn": vertical["fzKn"],
            "largestFzCase": vertical["case"],
            "largestFxKn": x["fxKn"],
            "largestFxCase": x["case"] if x["fxKn"] else None,
            "largestFyKn": y["fyKn"],
            "largestFyCase": y["case"] if y["fyKn"] else None,
        },
        tables=[
            table(
                "Base reactions",
                [
                    ("case", "Case"),
                    ("fxKn", "Fx", "kN"),
                    ("fyKn", "Fy", "kN"),
                    ("fzKn", "Fz", "kN"),
                    ("mxKnM", "Mx", "kN·m"),
                    ("myKnM", "My", "kN·m"),
                    ("mzKnM", "Mz", "kN·m"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.spectrumCurves",
    "Spectrum Curves",
    part="fem",
    fields=[number("damping", "Damping ratio", 0.05, min=0.01, max=0.25)],
    requires_project=False,
)
def spectrum_curves(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Plot the elastic and the design spectrum of the site beside the one the last run used."""
    settings, site = _site(ctx)
    z, r_fac, imp = site.get("Z"), site.get("R"), site.get("seismicImportance")
    if not z or not r_fac or not imp:
        raise FeatureInputError(
            "The site has no earthquake values. Set its location or zone coefficient and the "
            "seismic system (Project Settings)."
        )
    site_class, xi = settings.site.siteClass, values["damping"]
    used = _response(ctx).get("spectrum") if results_dir(ctx) else None
    periods = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5]
    periods += [2.0, 2.5, 3.0, 4.0]
    with in_force(ctx.root):
        rows = [
            {
                "periodS": t,
                "elasticSaG": loads.design_acceleration(t, site_class, z, 1.0, 1.0, xi),
                "designCs": loads.design_acceleration(t, site_class, z, imp, r_fac, xi),
                "runSaG": float(np.interp(t, used["periods"], used["accelerations"])) / G
                if used and used["periods"][0] <= t <= used["periods"][-1]
                else None,
            }
            for t in periods
        ]
    top = max(rows, key=lambda r: r["elasticSaG"])
    notes = [
        (
            "Elastic: the site's spectrum with R = I = 1. Design: divided by R and multiplied by I, "
            "as the code pack in force combines them."
        )
    ]
    if used:
        notes.append(
            f"Of the last run: the spectrum its response spectrum cases used ({used['name']}), at "
            "its own damping."
        )
    return result(
        summary={
            "siteClass": site_class,
            "Z": float(z),
            "R": float(r_fac),
            "I": float(imp),
            "damping": xi,
            "peakElasticG": top["elasticSaG"],
            "peakDesignG": max(r["designCs"] for r in rows),
        },
        tables=[
            table(
                "Input & design spectrum curves",
                [
                    ("periodS", "T", "s"),
                    ("elasticSaG", "Elastic", "g"),
                    ("designCs", "Design", "g"),
                    *([("runSaG", "Of the last run", "g")] if used else []),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.modalCombination",
    "Modal Combination",
    part="fem",
    fields=[
        select(
            "rule",
            "Modal combination rule",
            [
                ("CQC", "Complete Quadratic Combination (CQC)"),
                ("SRSS", "Square Root of Sum of Squares (SRSS)"),
                ("ABS", "Absolute Sum (ABS)"),
            ],
            "CQC",
        ),
        number("damping", "Modal damping ξ", 0.05, min=0.005, max=0.25),
        number("mode1PeriodS", "Mode 1 period T1", 1.00, unit="s", min=0.05),
        number("mode2PeriodS", "Mode 2 period T2", 0.92, unit="s", min=0.05),
        number("peak1", "Mode 1 modal peak R1", 120.0),
        number("peak2", "Mode 2 modal peak R2", 95.0),
    ],
    requires_project=False,
)
def modal_combination(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Combine modal peak responses using CQC, SRSS, or ABS rules."""
    peaks = np.array([values["peak1"], values["peak2"]], dtype=float)
    omegas = [2.0 * math.pi / values["mode1PeriodS"], 2.0 * math.pi / values["mode2PeriodS"]]
    srss = float(seismic_design.combine(peaks, omegas, values["damping"], "SRSS"))
    cqc = float(seismic_design.combine(peaks, omegas, values["damping"], "CQC"))
    abs_sum = abs(values["peak1"]) + abs(values["peak2"])
    comb = {"CQC": cqc, "SRSS": srss, "ABS": abs_sum}[values["rule"]]
    rows = [
        {"rule": "CQC", "combined": cqc},
        {"rule": "SRSS", "combined": srss},
        {"rule": "ABS", "combined": abs_sum},
    ]
    return result(
        summary={
            "selectedRule": values["rule"],
            "combinedResponse": comb,
            "cqcValue": cqc,
            "srssValue": srss,
        },
        tables=[
            table(
                "Modal combination comparison",
                [("rule", "Rule"), ("combined", "Combined Response")],
                rows,
            )
        ],
        notes=[
            "CQC accounts for cross-modal correlation when periods are closely spaced (T2/T1 > 0.85)."
        ],
    )


@feature(
    "femDynamics.directionResults",
    "Direction Results",
    part="fem",
    fields=[],
    requires_project=True,
)
def direction_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Separate analyzed response spectrum and seismic results by X and Y excitation direction."""
    rows = []
    for c in _response(ctx)["cases"]:
        if not story_results.is_seismic(c):
            continue
        shears = {
            axis: next(
                (lv[key] for lv in c["levels"] if lv.get(key) is not None),  # the lowest storey's
                None,
            )
            for axis, key in (("X", "shearXKn"), ("Y", "shearYKn"))
        }
        roof = c["levels"][-1] if c["levels"] else {}
        rows.append(
            {
                "case": c["label"],
                "method": "Response spectrum" if c["kind"] == "spectrum" else "Static",
                "direction": c["code"][1:2].upper(),
                "vxKn": shears["X"],
                "vyKn": shears["Y"],
                "roofUxMm": roof.get("maxUxMm"),
                "roofUyMm": roof.get("maxUyMm"),
            }
        )
    if not rows:
        raise FeatureInputError("The last analysis has no earthquake cases.")
    summary: dict[str, Any] = {"directionalCases": len(rows)}
    for axis in ("X", "Y"):
        key = f"v{axis.lower()}Kn"
        found = [r for r in rows if r["direction"] == axis and r[key] is not None]
        if found:
            top = max(found, key=lambda r: abs(r[key]))
            summary |= {f"baseShear{axis}Kn": top[key], f"baseShear{axis}Case": top["case"]}
    return result(
        summary=summary,
        tables=[
            table(
                "Directional excitation breakdown",
                [
                    ("case", "Case"),
                    ("method", "Method"),
                    ("direction", "Axis"),
                    ("vxKn", "Base shear Vx", "kN"),
                    ("vyKn", "Base shear Vy", "kN"),
                    ("roofUxMm", "Roof Ux", "mm"),
                    ("roofUyMm", "Roof Uy", "mm"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "The base shear is the shear of the lowest storey. A response spectrum's shears are "
                "scaled as the design takes them and act both ways; its displacements are unscaled."
            )
        ],
    )


@feature(
    "femDynamics.modeCount",
    "Mode Count",
    part="fem",
    fields=[number("storeys", "Number of storeys (0 = the model's)", 0, min=0, max=120)],
    requires_project=False,
)
def mode_count(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Recommend how many modes to extract, and show how much mass those of the last run move."""
    n_st = int(values["storeys"])
    analysed = results_dir(ctx) is not None
    resp = _response(ctx) if analysed else None
    if n_st == 0:
        if resp is None or not resp["cases"]:
            raise FeatureInputError("Enter the number of storeys, or run the analysis.")
        n_st = len(resp["cases"][0]["levels"]) - 1
    rec = max(12, 3 * n_st)
    summary: dict[str, Any] = {"storeys": n_st, "recommendedModes": rec}
    tables = [
        table(
            "Modal extraction count sizing",
            [
                ("storeys", "Storeys"),
                ("dofsPerRigidDiaphragm", "DOFs/Floor"),
                ("recommendedModes", "Min Modes"),
            ],
            [{"storeys": n_st, "dofsPerRigidDiaphragm": 3, "recommendedModes": rec}],
        )
    ]
    notes = [
        (
            "Three modes for each floor (two sways and a twist of a rigid diaphragm), at least 12. A "
            "rule of thumb: the mass the modes move decides."
        )
    ]
    if resp is not None and resp["modes"]:
        rows, required = _participation(resp)
        enough = next(
            (r["mode"] for r in rows if required and min(r["sumUxPct"], r["sumUyPct"]) >= required),
            None,
        )
        summary |= {
            "modesOfLastRun": len(rows),
            "massXPct": rows[-1]["sumUxPct"],
            "massYPct": rows[-1]["sumUyPct"],
            "modesNeededInLastRun": enough,
        }
        tables.append(
            table(
                "Mass moved by the modes of the last analysis",
                [("mode", "Modes up to"), ("sumUxPct", "ΣUX", "%"), ("sumUyPct", "ΣUY", "%")],
                rows,
            )
        )
        if required:
            notes.append(
                f"{enough} modes reach the required {required:g} % of the mass in both directions."
                if enough
                else f"The modes of the last analysis do not reach the required {required:g} %."
            )
    return result(summary=summary, tables=tables, notes=notes)


@feature(
    "femDynamics.massSource",
    "Mass Source",
    part="fem",
    fields=[
        number("deadFactor", "Dead / SD mass factor (0 = the project's)", 0.0, min=0.0, max=2.0),
        number("liveFactor", "Live load mass factor (0 = the project's)", 0.0, min=0.0, max=1.0),
    ],
    requires_project=False,
)
def mass_source(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show which loads make the seismic mass, and the mass of every floor of the model."""
    from saengine.library.settings import seismic_weight_rule

    settings = load_settings(ctx)
    source = getattr(settings.analysis, "massSource", None)
    with in_force(ctx.root):
        rule = seismic_weight_rule(settings)
    share = rule.live_share if rule.user_live_share is None else rule.user_live_share
    own = {
        "D": float(getattr(source, "dead", 1.0)),
        "SD": float(getattr(source, "superimposed", 1.0)),
        "L": float(share),
    }
    dead, live = values["deadFactor"], values["liveFactor"]
    rows = [
        {"loadCase": "Dead (D)", "massFactor": dead or own["D"], "project": own["D"]},
        {
            "loadCase": "Superimposed dead (SD)",
            "massFactor": dead or own["SD"],
            "project": own["SD"],
        },
        {"loadCase": "Live (L)", "massFactor": live or own["L"], "project": own["L"]},
    ]
    notes = [
        (
            "The masses are those loads divided by g. The analysis uses the project's factors: change "
            "them in Project Settings, Mass source."
        )
    ]
    if rule.user_live_share is None and rule.heavy_share is not None and rule.heavy_limit:
        notes.append(
            f"Live loads above {rule.heavy_limit:g} kN/m² count with {rule.heavy_share:g}."
        )
    tables = [
        table(
            "Seismic mass source definition",
            [
                ("loadCase", "Load Type"),
                ("massFactor", "Mass Factor"),
                ("project", "Project's factor"),
            ],
            rows,
        )
    ]
    summary: dict[str, Any] = {
        "deadMassFactor": rows[0]["massFactor"],
        "liveMassFactor": rows[2]["massFactor"],
    }
    path, model = optional_osmodel(ctx)
    masses = node_masses(model) if model else {}
    if path is not None and any(masses.values()):
        at: dict[float, float] = {}
        for node in model["nodes"]:
            if masses[int(node["id"])]:
                z = round(float(node["coords"][2]), 2)
                at[z] = at.get(z, 0.0) + masses[int(node["id"])]
        total = sum(at.values())
        tables.append(
            table(
                "Masses of the analysis model",
                [
                    ("zM", "Elevation", "m"),
                    ("massT", "Mass", "t"),
                    ("weightKn", "Weight", "kN"),
                    ("sharePct", "Share", "%"),
                ],
                [
                    {
                        "zM": z,
                        "massT": 1e-3 * m,
                        "weightKn": 1e-3 * m * G,
                        "sharePct": 100.0 * m / total,
                    }
                    for z, m in sorted(at.items())
                ],
            )
        )
        summary |= {"modelMassT": 1e-3 * total, "modelWeightKn": 1e-3 * total * G}
        notes.append("The masses of the model were formed with the project's factors.")
    return result(summary=summary, tables=tables, notes=notes)


@feature(
    "femDynamics.stiffnessOptions",
    "Stiffness Options",
    part="fem",
    fields=[
        select(
            "mode",
            "Modal stiffness basis",
            [("cracked", "Cracked concrete properties"), ("gross", "Uncracked gross section")],
            "cracked",
        )
    ],
    requires_project=False,
)
def stiffness_options(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the cracked stiffness factors of the code pack and what the project's analysis uses."""
    settings = load_settings(ctx)
    with in_force(ctx.root):
        opts = second_order.options_from_settings(settings)
        factors = code_context.cracked_factors()
    walls = factors.wall if opts.wallsCracked else factors.wall_uncracked
    own = opts.stiffness != "gross"
    cracked = values["mode"] == "cracked"
    rows = [
        {"element": name, "factor": f if cracked else 1.0, "project": f if own else 1.0}
        for name, f in (
            ("Columns", factors.column),
            ("Beams", factors.beam),
            ("Walls", walls),
            ("Slabs", factors.plate),
        )
    ]
    used = "gross sections" if not own else "cracked sections"
    if own and opts.crackedFor == "lateral":
        used += " for the lateral cases only"
    notes = [
        f"The project's analysis uses {used} (Project Settings, Analysis model).",
        f"The walls are taken as {'cracked' if opts.wallsCracked else 'uncracked'}.",
        "Cracked sections lengthen the periods and increase the drifts.",
    ]
    return result(
        summary={
            "selectedMode": values["mode"],
            "projectStiffnessSetting": "cracked" if own else "gross",
        },
        tables=[
            table(
                "Modal flexural stiffness modifiers",
                [
                    ("element", "Member"),
                    ("factor", "I_eff / Ig"),
                    ("project", "Project's analysis"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.ritzSettings",
    "Ritz Settings",
    part="fem",
    fields=[number("maxVectors", "Max Ritz vectors", 18, min=3, max=100)],
    requires_project=False,
)
def ritz_settings(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Configure load-dependent Ritz starting vectors and orthogonalization cycles."""
    rows = [
        {"parameter": "Starting load vectors", "value": "UX, UY, UZ ground acceleration"},
        {"parameter": "Max Ritz vectors", "value": str(int(values["maxVectors"]))},
        {"parameter": "Orthogonalization", "value": "Gram-Schmidt mass-orthonormal"},
    ]
    return result(
        summary={"maxRitzVectors": int(values["maxVectors"])},
        tables=[
            table(
                "Ritz vector extraction settings",
                [("parameter", "Setting"), ("value", "Value")],
                rows,
            )
        ],
        notes=[
            (
                "For comparison only: the analysis extracts the natural modes of the building, not "
                "Ritz vectors, and does not use these values. Mode Count has its modes."
            )
        ],
    )


@feature(
    "femDynamics.dampingAssignment",
    "Damping Assignment",
    part="fem",
    fields=[
        number("concreteDampingPct", "Concrete modal damping", 5.0, unit="%", min=0.5, max=20.0),
        number("steelDampingPct", "Steel modal damping", 2.0, unit="%", min=0.5, max=20.0),
    ],
    requires_project=False,
)
def damping_assignment(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Assign material-specific critical damping ratios for composite strain-energy weighting."""
    rows = [
        {"material": "Reinforced Concrete", "dampingPct": values["concreteDampingPct"]},
        {"material": "Structural Steel", "dampingPct": values["steelDampingPct"]},
    ]
    return result(
        summary={
            "concretePct": values["concreteDampingPct"],
            "steelPct": values["steelDampingPct"],
        },
        tables=[
            table(
                "Material damping schedule",
                [("material", "Material"), ("dampingPct", "ξ", "%")],
                rows,
            )
        ],
        notes=[
            "Composite modal damping weights each material's damping by modal strain energy.",
            (
                "For comparison only: the analysis takes one damping ratio for the whole building "
                "(Project Settings, Seismic), not these values."
            ),
        ],
    )


@feature(
    "femDynamics.timeStep",
    "Time Step",
    part="fem",
    fields=[
        number(
            "highestFreqHz",
            "Highest participating mode freq (0 = of the last analysis)",
            0.0,
            unit="Hz",
            min=0.0,
        ),
        number("stepsPerCycle", "Minimum steps per shortest period", 20, min=5, max=100),
    ],
    requires_project=False,
)
def time_step(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute maximum direct-integration time step Δt from highest mode period."""
    steps = int(values["stepsPerCycle"])
    notes = []
    if values["highestFreqHz"] > 0:
        t_min = 1.0 / values["highestFreqHz"]
    elif results_dir(ctx) is None:
        raise FeatureInputError("Enter the highest frequency, or run the analysis.")
    else:
        last = _modes(_response(ctx))[-1]
        t_min = last["period"]
        notes.append(f"The period of mode {last['mode']}, the highest of the last analysis.")
    dt_max = t_min / steps
    notes.append(f"Δt ≤ T_min / {steps}. The step must also be no longer than the record's own.")
    return result(
        summary={"shortestPeriodS": t_min, "recommendedDtS": dt_max},
        tables=[
            table(
                "Integration time-step criterion",
                [
                    ("tMinS", "T_min", "s"),
                    ("stepsPerCycle", "Steps/Cycle"),
                    ("recommendedDtS", "Max Δt", "s"),
                ],
                [{"tMinS": t_min, "stepsPerCycle": steps, "recommendedDtS": dt_max}],
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.integrationMethod",
    "Integration Method",
    part="fem",
    fields=[
        select(
            "scheme",
            "Time integration scheme",
            [
                ("NewmarkAvg", "Newmark Average Acceleration (γ=0.5, β=0.25)"),
                ("NewmarkLin", "Newmark Linear Acceleration (γ=0.5, β=1/6)"),
                ("HHT", "Hilber-Hughes-Taylor α=-0.05"),
            ],
            "NewmarkAvg",
        ),
    ],
    requires_project=False,
)
def integration_method(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate stability condition and algorithmic parameters for Newmark / HHT-α time stepping."""
    params = {
        "NewmarkAvg": (0.5, 0.25, "Unconditionally stable, zero numerical damping"),
        "NewmarkLin": (0.5, 1.0 / 6.0, "Conditionally stable (Δt/T_min <= 0.551)"),
        "HHT": (0.55, 0.275625, "Unconditionally stable with high-frequency numerical damping"),
    }
    gamma, beta, desc = params[values["scheme"]]
    rows = [{"scheme": values["scheme"], "gamma": gamma, "beta": beta, "stability": desc}]
    return result(
        summary={"scheme": values["scheme"], "gamma": gamma, "beta": beta},
        tables=[
            table(
                "Time-integration parameters",
                [("scheme", "Scheme"), ("gamma", "γ"), ("beta", "β"), ("stability", "Stability")],
                rows,
            )
        ],
        notes=[
            "Average acceleration (γ=0.5, β=0.25) is unconditionally stable for linear systems."
        ],
    )


@feature(
    "femDynamics.initialConditions",
    "Initial Conditions",
    part="fem",
    fields=[checkbox("startFromGravity", "Initialize from static gravity preload", True)],
    requires_project=False,
)
def initial_conditions(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Configure initial displacement/velocity state prior to dynamic transient integration."""
    rows = [
        {
            "state": "u(0)",
            "value": "Static gravity equilibrium (D + SD)"
            if values["startFromGravity"]
            else "Zero displacement",
        },
        {"state": "v(0)", "value": "Zero velocity (at rest)"},
    ]
    return result(
        summary={"startFromGravity": values["startFromGravity"]},
        tables=[
            table("Transient initial state", [("state", "Vector"), ("value", "Condition")], rows)
        ],
        notes=[
            (
                "The time histories of the analysis always start at rest under the dead loads "
                "(D + SD); their displacements are listed from that position."
            ),
            *(
                []
                if values["startFromGravity"]
                else ["Starting from zero is not used by the analysis."]
            ),
        ],
    )


@feature(
    "femDynamics.outputSteps",
    "Output Steps",
    part="fem",
    fields=[
        number("durationS", "Total record duration", 30.0, unit="s", min=1.0),
        number("dtS", "Solver Δt", 0.01, unit="s", min=0.0005),
        number("stride", "Write output every N steps", 2, min=1, max=50),
    ],
    requires_project=False,
)
def output_steps(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Calculate total integration steps and decimated HDF5 output frame count."""
    total_steps = round(values["durationS"] / values["dtS"])
    saved_frames = total_steps // int(values["stride"])
    rows = [
        {
            "totalSteps": total_steps,
            "stride": int(values["stride"]),
            "savedFrames": saved_frames,
            "outputDtS": values["dtS"] * int(values["stride"]),
        }
    ]
    return result(
        summary={"totalSteps": total_steps, "savedFrames": saved_frames},
        tables=[
            table(
                "Transient output decimation",
                [
                    ("totalSteps", "Solver Steps"),
                    ("stride", "Stride"),
                    ("savedFrames", "Saved Frames"),
                    ("outputDtS", "Output Δt", "s"),
                ],
                rows,
            )
        ],
        notes=["Output decimation balances storage footprint against peak capture fidelity."],
    )


@feature(
    "femDynamics.recordSelection",
    "Record Selection",
    part="fem",
    fields=[],
    requires_project=True,
)
def record_selection(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Identify control roof and base support nodes in 08 FEM/model.osmodel for history recording."""
    path, model = optional_osmodel(ctx)
    if model is None or path is None:
        raise FeatureInputError("Derive 08 FEM/model.osmodel first to select recording nodes.")
    nodes = [n for n in model.get("nodes", []) if len(n.get("coords", [])) >= 3]
    if not nodes:
        raise FeatureInputError("The analysis model has no nodes.")
    # The centre of a rigid floor is held in its own way: it is no support and no joint.
    centres = {c.get("retained_node") for c in model.get("mp_constraints", [])}
    z_max = max(float(n["coords"][2]) for n in nodes)
    names = result_tables._model(path).names
    groups = {
        "Roof": [n for n in nodes if abs(float(n["coords"][2]) - z_max) < 0.05],
        "Support": [n for n in nodes if any(n.get("restraint") or []) and n["id"] not in centres],
    }
    rows = [
        {
            "group": f"{group} centre" if n["id"] in centres else group,
            "node": int(n["id"]),
            "point": names.point(tuple(float(v) for v in n["coords"][:3])),
        }
        for group, found in groups.items()
        for n in sorted(found, key=lambda n: (n["id"] not in centres, n["id"]))
    ]
    notes = [
        (
            "The roof nodes show the top displacement; the supports the base shear and overturning. "
            "The program records every node of a time history: use these numbers to read one."
        )
    ]
    return result(
        summary={
            "roofNodes": len(groups["Roof"]),
            "baseNodes": len(groups["Support"]),
            "roofElevationM": z_max,
        },
        tables=[
            table(
                "Time-history output node sets",
                [("group", "Node Set"), ("node", "Node"), ("point", "Point")],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femDynamics.responseEnvelope",
    "Response Envelope",
    part="fem",
    fields=[],
    requires_project=True,
)
def response_envelope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the largest storey displacements of every earthquake and time history case."""
    resp = _response(ctx)
    rows = []
    for c in resp["cases"]:
        if not story_results.is_seismic(c):
            continue
        row: dict[str, Any] = {
            "case": c["label"],
            "method": "Response spectrum" if c["kind"] == "spectrum" else "Static",
        }
        for axis in ("Ux", "Uy"):
            found = [
                (lv[f"max{axis}Mm"], lv["name"])
                for lv in c["levels"]
                if lv.get(f"max{axis}Mm") is not None
            ]
            top = max(found, key=lambda f: abs(f[0]), default=(None, None))
            row |= {
                f"top{axis}Mm": top[0],
                f"level{axis}": top[1] if abs(top[0] or 0.0) > 1e-6 else None,
            }
        rows.append(row)
    for h in resp.get("histories") or []:
        moved = 1e3 * np.asarray(h["displacement"], dtype=float)
        row = {"case": h["label"], "method": "Time history"}
        for k, axis in enumerate(("Ux", "Uy")):
            i = int(np.argmax(np.abs(moved[:, k])))
            row |= {f"top{axis}Mm": float(moved[i, k]), f"level{axis}": f"Roof, {h['time'][i]:g} s"}
        rows.append(row)
    if not rows:
        raise FeatureInputError("The last analysis has no earthquake or time history cases.")
    summary: dict[str, Any] = {"cases": len(rows)}
    for axis in ("Ux", "Uy"):
        top = max(rows, key=lambda r: abs(r[f"top{axis}Mm"] or 0.0))
        summary |= {f"peak{axis}Mm": top[f"top{axis}Mm"], f"peak{axis}Case": top["case"]}
    return result(
        summary=summary,
        tables=[
            table(
                "Dynamic response envelope",
                [
                    ("case", "Case"),
                    ("method", "Method"),
                    ("topUxMm", "Largest Ux", "mm"),
                    ("levelUx", "at"),
                    ("topUyMm", "Largest Uy", "mm"),
                    ("levelUy", "at"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Elastic displacements of the unfactored cases. A response spectrum's act both ways. "
                "Envelope Plot has the envelope of the combinations."
            )
        ],
    )


def floor_curves(
    ctx: FeatureContext, damping: float
) -> tuple[_Modal, Any, np.ndarray, float, list[dict[str, Any]]]:
    """The floor acceleration spectra [g] of the modes of the last analysis by the code pack's
    direct method: the modal results, the pack's rule, the periods, the site's peak ground
    acceleration and per floor and direction ``level``, ``z``, ``direction`` and ``raw``."""
    modal = _modal(ctx)
    settings, site = _site(ctx)
    if not site.get("Z"):
        raise FeatureInputError("The site has no earthquake values (Project Settings).")
    with in_force(ctx.root):
        rule = fem_floor_spectra.table()
        if rule is None or rule.direct is None:
            raise FeatureInputError("The code pack in force has no direct method of floor spectra.")
        periods = np.asarray(fem_floor_spectra.periods_of(rule), dtype=float)
        structure = float(
            rule.direct.structureDamping
            or fem_floor_spectra._spectrum_damping(modal.project)
            or code_context.table("seismic").dampingCorrection.referenceDamping
        )
        ground = fem_floor_spectra._ground_spectrum(settings, periods, structure)
        pga = float(loads.design_acceleration(0.0, settings.site.siteClass, site["Z"], 1.0, 1.0))
        omegas, terms = fem_floor_spectra._modal_terms(modal.project, modal.results, modal.floors)
        own, _ = fem_floor_spectra._isolation_damping(modal.model_path, omegas, structure)
        found = [
            {
                "level": name,
                "z": z,
                "direction": "XY"[d],
                "raw": fem_floor_spectra.direct_floor_spectrum(
                    periods,
                    ground,
                    omegas,
                    terms[d][k],
                    structure,
                    damping,
                    rule.direct.duration,
                    rule.direct.iterations,
                    own,
                ),
            }
            for k, (name, z) in enumerate(modal.levels)
            if modal.floors[k]
            for d in (0, 1)
        ]
    if not found:
        raise FeatureInputError("The model has no floor with a mass.")
    return modal, rule, periods, pga, found


_DIRECT_NOTE = (
    "By the direct method of the code pack from the modes of the last analysis and the site's "
    "elastic spectrum (R = I = 1)."
)


@feature(
    "femDynamics.peakAcceleration",
    "Peak Acceleration",
    part="fem",
    fields=[
        number(
            "pgaG",
            "Peak ground acceleration PGA (0 = the site's)",
            0.0,
            unit="g",
            min=0.0,
            help="Another value scales the site's spectrum to it.",
        )
    ],
    requires_project=True,
)
def peak_acceleration(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Work out the peak acceleration of every floor in an earthquake from the building's modes."""
    _, _, _, site_pga, found = floor_curves(ctx, 0.05)
    pga = values["pgaG"] or site_pga
    factor = pga / site_pga
    floors: dict[tuple[str, float], dict[str, Any]] = {}
    for f in found:
        row = floors.setdefault((f["level"], f["z"]), {"level": f["level"], "zM": f["z"]})
        row[f"pfa{f['direction']}G"] = factor * float(f["raw"][0])
    rows = [
        {**r, "pfaG": max(r["pfaXG"], r["pfaYG"]), "ratio": max(r["pfaXG"], r["pfaYG"]) / pga}
        for r in floors.values()
    ]
    top = max(rows, key=lambda r: r["pfaG"])
    return result(
        summary={
            "pgaG": pga,
            "roofPfaG": rows[-1]["pfaG"],
            "largestPfaG": top["pfaG"],
            "atLevel": top["level"],
        },
        tables=[
            table(
                "Estimated peak floor acceleration profile",
                [
                    ("level", "Level"),
                    ("zM", "Elev", "m"),
                    ("pfaXG", "In X", "g"),
                    ("pfaYG", "In Y", "g"),
                    ("pfaG", "PFA", "g"),
                    ("ratio", "PFA / PGA"),
                ],
                rows,
            )
        ],
        notes=[
            _DIRECT_NOTE,
            (
                "The acceleration of the floor itself (its spectrum at zero period), elastic: a "
                "building that yields has less."
            ),
            *([f"The site's PGA is {site_pga:.4g} g."] if values["pgaG"] else []),
        ],
    )


@feature(
    "femDynamics.floorSpectra",
    "Floor Spectra",
    part="fem",
    fields=[
        number("componentDamping", "Nonstructural damping", 0.05, min=0.01, max=0.20),
        text("level", "Level", "", help="The floor whose curve is listed. Blank: the roof."),
    ],
    requires_project=False,
)
def floor_spectra(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Work out the acceleration spectra of the floors, for equipment that stands on them."""
    if results_dir(ctx) is None:
        return _floor_grid(ctx)
    damping = values["componentDamping"]
    _, rule, periods, pga, found = floor_curves(ctx, damping)
    share = float(rule.broadening)
    for f in found:
        f["sa"] = fem_floor_spectra.broaden(periods, f["raw"], share)
    wanted = values["level"].strip().lower()
    names = list(dict.fromkeys(f["level"] for f in found))
    level = next((n for n in names if n.lower() == wanted), None) if wanted else names[-1]
    if level is None:
        raise FeatureInputError(
            f"The model has no floor {values['level'].strip()!r}. Floors: {', '.join(names)}."
        )
    curves = {f["direction"]: f for f in found if f["level"] == level}
    floors = [
        {
            "level": f["level"],
            "zM": f["z"],
            "direction": f["direction"],
            "zpaG": float(f["raw"][0]),
            "peakG": float(f["sa"].max()),
            "peakPeriodS": float(periods[int(np.argmax(f["raw"]))]),
        }
        for f in found
    ]
    top = max(floors, key=lambda r: r["peakG"])
    return result(
        summary={
            "packTableLoaded": True,
            "periods": len(periods),
            "componentDamping": damping,
            "pgaG": pga,
            "largestSaG": top["peakG"],
            "atLevel": top["level"],
            "direction": top["direction"],
            "atPeriodS": top["peakPeriodS"],
        },
        tables=[
            table(
                "Floors",
                [
                    ("level", "Level"),
                    ("zM", "Elev", "m"),
                    ("direction", "Direction"),
                    ("zpaG", "Floor acceleration", "g"),
                    ("peakG", "Largest Sa", "g"),
                    ("peakPeriodS", "at T", "s"),
                ],
                floors,
            ),
            table(
                f"Floor spectrum of {level}",
                [
                    ("periodS", "T of the equipment", "s"),
                    ("saXG", "Sa in X", "g"),
                    ("saYG", "Sa in Y", "g"),
                ],
                [
                    {
                        "periodS": float(t),
                        "saXG": float(curves["X"]["sa"][i]),
                        "saYG": float(curves["Y"]["sa"][i]),
                    }
                    for i, t in enumerate(periods)
                ],
            ),
        ],
        notes=[
            _DIRECT_NOTE,
            (
                f"The peaks are broadened by ±{100 * share:g} % of the period for the uncertainty of "
                "the building's stiffness."
            ),
        ],
    )


def _floor_grid(ctx: FeatureContext) -> dict[str, Any]:
    """Without results: the periods and the broadening the code pack asks for."""
    with in_force(ctx.root):
        rule = fem_floor_spectra.table()
        if rule is None:
            raise FeatureInputError("The code pack in force does not cover floor spectra.")
        periods = fem_floor_spectra.periods_of(rule)
    rows = [{"periodS": float(t), "broadeningShare": float(rule.broadening)} for t in periods[:20]]
    return result(
        summary={"packTableLoaded": True, "periods": len(rows)},
        tables=[
            table(
                "Floor response spectrum period grid",
                [("periodS", "T_comp", "s"), ("broadeningShare", "Broadening")],
                rows,
            )
        ],
        notes=[
            (
                f"The first {len(rows)} of the {len(periods)} periods of the code pack. Run the "
                "analysis for the spectra of the floors."
            )
        ],
    )


@feature(
    "femDynamics.energyBalance",
    "Energy Balance",
    part="fem",
    fields=[
        number(
            "peakDispM", "Roof peak displacement (0 = of the last analysis)", 0.0, unit="m", min=0.0
        ),
        number(
            "baseShearKn", "Base shear at peak (0 = of the last analysis)", 0.0, unit="kN", min=0.0
        ),
        number("dampingRatio", "Effective viscous damping", 0.05, min=0.005, max=0.40),
    ],
    requires_project=False,
)
def energy_balance(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute elastic strain energy, single-cycle viscous damping energy, and total input energy."""
    disp, shear, source = values["peakDispM"], values["baseShearKn"], "Values entered"
    if not disp and not shear:
        if results_dir(ctx) is None:
            raise FeatureInputError(
                "Enter the roof displacement and the base shear, or run the analysis."
            )
        found = []
        for c in _response(ctx)["cases"]:
            if not story_results.is_seismic(c) or not c["levels"]:
                continue
            for axis in ("X", "Y"):
                v = next(
                    (lv[f"shear{axis}Kn"] for lv in c["levels"] if lv.get(f"shear{axis}Kn")), 0.0
                )
                u = c["levels"][-1].get(f"maxU{axis.lower()}Mm") or 0.0
                found.append((abs(v), 1e-3 * abs(u), f"{c['label']}, {axis}"))
        best = max(found, key=lambda f: f[0] * f[1], default=None)
        if best is None or best[0] * best[1] == 0:
            raise FeatureInputError("The last analysis has no earthquake cases. Enter the values.")
        shear, disp, source = best
    elif not disp or not shear:
        raise FeatureInputError("Enter both the roof displacement and the base shear, or neither.")
    u_strain = 0.5 * shear * disp
    e_damp = 2.0 * math.pi * values["dampingRatio"] * shear * disp
    e_total = u_strain + e_damp
    rows = [
        {"component": "Recoverable elastic strain energy Es", "energyKnm": u_strain},
        {"component": "Viscous damping dissipation Ed (1 cycle)", "energyKnm": e_damp},
        {"component": "Total input energy balance Ei", "energyKnm": e_total},
    ]
    return result(
        summary={
            "source": source,
            "roofDisplacementM": disp,
            "baseShearKn": shear,
            "strainEnergyKnm": u_strain,
            "dampingEnergyKnm": e_damp,
            "inputEnergyKnm": e_total,
        },
        tables=[
            table(
                "Dynamic energy balance",
                [("component", "Energy Term"), ("energyKnm", "Energy", "kN·m")],
                rows,
            )
        ],
        notes=[
            "Viscous loop energy per cycle Ed = 2π ξ K u² = 2π ξ V u.",
            (
                "An estimate that takes the building as one spring with the whole base shear at the "
                "roof: the forces act lower too, so the real strain energy is less."
            ),
        ],
    )


@feature(
    "femDynamics.dampingEstimate",
    "Damping Estimate",
    part="fem",
    fields=[
        number("amplitude0", "Initial amplitude A0", 12.0, min=0.01),
        number("amplitudeK", "Decayed amplitude Ak", 4.2, min=0.001),
        number("cycles", "Elapsed cycles k", 4, min=1, max=100),
    ],
    requires_project=False,
)
def damping_estimate(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Estimate effective structural damping ratio from ring-down response decay."""
    if values["amplitudeK"] >= values["amplitude0"]:
        raise FeatureInputError("Decayed amplitude Ak must be less than initial amplitude A0.")
    delta = math.log(values["amplitude0"] / values["amplitudeK"]) / values["cycles"]
    xi = delta / math.sqrt(4.0 * math.pi**2 + delta**2)
    rows = [{"cycles": int(values["cycles"]), "logDecrement": delta, "dampingPct": xi * 100.0}]
    return result(
        summary={"logDecrement": delta, "effectiveDampingRatio": xi, "dampingPct": xi * 100.0},
        tables=[
            table(
                "Effective damping estimate",
                [("cycles", "Cycles"), ("logDecrement", "δ"), ("dampingPct", "ξ_eff", "%")],
                rows,
            )
        ],
        notes=["Ring-down estimation from free-vibration decay envelope."],
    )
