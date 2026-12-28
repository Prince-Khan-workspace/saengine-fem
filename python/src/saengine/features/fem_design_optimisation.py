"""Design Reinforcement - Optimisation tab: sizing, rebar/cost optimisation, constraints, and topology."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from typing import Any

from saengine.codes.report_clauses import in_force
from saengine.design import bars
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    link,
    number,
    result,
    select,
    story_results,
    table,
    text,
)
from saengine.features.design_results import (
    members,
    one_member,
    proposal_window,
    proposed_types,
)
from saengine.features.fem_code import member_groups
from saengine.features.fem_common import (
    export_fem_file,
    format_json,
    load_bim,
    load_objects,
    optional_osmodel,
    require_results,
)
from saengine.features.fem_loads import (
    chosen_results,
    station_forces,
    unread_combinations,
)
from saengine.fem import cost_optimisation

#: Object types Lock Members keeps as they are; Iterate Sizes leaves them out.
LOCKED_FILE = "locked-types.json"


#: The sizing of the last run (about a minute's work), shared by the windows that show it.
_KEPT: dict[tuple[Any, ...], dict[str, Any]] = {}


_STATUS = {
    "cheaper": "Cheaper option",
    "unchanged": "Already the cheapest",
    "noPassingOption": "No option passes",
}


def _locked(ctx: FeatureContext) -> list[str]:
    path = ctx.path(f"08 FEM/exports/{LOCKED_FILE}")
    if path is None or not path.is_file():
        return []
    try:
        return [str(t) for t in json.loads(path.read_text(encoding="utf-8"))["types"]]
    except (KeyError, TypeError, ValueError) as error:
        raise FeatureInputError(
            f"08 FEM/exports/{LOCKED_FILE} cannot be read: lock the members again."
        ) from error


def _optimised(ctx: FeatureContext, limit: float = 1.0) -> tuple[dict[str, Any], list[str]]:
    """The cheapest passing option of every type that is not locked, priced by the project's
    schedule of rates, and the notes that go with it."""
    out_dir, model_path = require_results(ctx)
    locked = _locked(ctx)
    _, objects = load_objects(ctx)
    free = [t for t in objects if t not in locked]
    if not free:
        raise FeatureInputError("Every object type is locked: open some in Lock Members.")
    rates = ctx.path("10 BOQ/rates.json")
    rates_text = (
        rates.read_text(encoding="utf-8") if rates is not None and rates.is_file() else None
    )
    watched = [out_dir / "manifest.json", model_path]
    watched += [ctx.path(p) for p in ("04 Objects/objects.json", "03 Materials/materials.json")]
    watched += [ctx.path("02 Project Settings/project-settings.json")]
    key = (
        str(ctx.root),
        limit,
        tuple(free),
        rates_text,
        *(p.stat().st_mtime_ns if p is not None and p.is_file() else None for p in watched),
    )
    if key not in _KEPT:
        with in_force(ctx.root):
            found = cost_optimisation.optimise(
                str(out_dir), str(model_path), rates_text, {"types": free, "limit": limit}
            )
        _KEPT.clear()
        _KEPT[key] = found
    opt = _KEPT[key]
    notes = [
        f"Priced by the project's schedule of rates ({opt['rateSchedule']})."
        if rates_text
        else "The project has no schedule of rates (10 BOQ): the made-up sample rates are used, "
        "so compare the options, not the amounts.",
        *(f"{n[:1].upper()}{n[1:]}." for n in opt["notes"]),
    ]
    if locked:
        notes.append(f"Locked and left out: {', '.join(locked)}.")
    return opt, notes


def _group_rows(opt: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per type the sizing looked at, the largest saving first."""
    rows = []
    for g in opt["groups"]:
        if "skipped" in g:
            continue
        now, best = g.get("current") or {}, g.get("best") or {}
        status = _STATUS.get(g["status"], g["status"])
        if g["status"] == "unchanged" and now.get("label") != best.get("label"):
            status = "Another option costs the same"
        incomplete = not (now.get("priced", True) and best.get("priced", True))
        rows.append(
            {
                "group": g["type"],
                "kind": g["kind"],
                "members": len(g["members"]),
                "lengthM": g["length"],
                "current": now.get("label"),
                "currentPasses": now.get("passes"),
                "currentCost": now.get("cost"),
                "chosen": best.get("label"),
                "bars": best.get("bars"),
                "cost": best.get("cost"),
                "delta": g["delta"],
                "status": f"{status}, costs incomplete" if incomplete else status,
                "complete": not incomplete,
                "tried": g.get("evaluated"),
                "note": "; ".join(g.get("notes") or []) or None,
                "nowKg": _steel_kg(now),
                "bestKg": _steel_kg(best),
                "nowM3": (now.get("quantities") or {}).get("concrete"),
                "bestM3": (best.get("quantities") or {}).get("concrete"),
            }
        )
    return sorted(rows, key=lambda r: r["delta"] or 0.0)


def _steel_kg(option: dict[str, Any]) -> float | None:
    """The steel of an option: the bars of concrete members, the sections of steel ones."""
    quantities = option.get("quantities") or {}
    return quantities.get("reinforcement", quantities.get("steel"))


def _group_columns(currency: str) -> list[tuple[str, ...]]:
    return [
        ("group", "Type"),
        ("kind", "Kind"),
        ("members", "Members"),
        ("lengthM", "Length", "m"),
        ("current", "Section now"),
        ("currentPasses", "Passes now"),
        ("currentCost", "Cost now", currency),
        ("chosen", "Cheapest that passes"),
        ("bars", "Its bars"),
        ("cost", "Its cost", currency),
        ("delta", "Difference", currency),
        ("status", "Status"),
        ("note", "Remark"),
    ]


def _skipped_table(opt: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {"type": g["type"], "kind": g["kind"], "reason": g["skipped"]}
        for g in opt["groups"]
        if "skipped" in g
    ]
    columns = [("type", "Type"), ("kind", "Kind"), ("reason", "Reason")]
    return [table("Types not sized", columns, rows)] if rows else []


def _sized(ctx: FeatureContext, limit: float = 1.0) -> tuple[Any, list[dict[str, Any]], list[str]]:
    """The sizing, its rows and its notes; refused when no type could be sized."""
    opt, notes = _optimised(ctx, limit)
    rows = _group_rows(opt)
    if not rows:
        reasons = [f"{g['type']}: {g['skipped']}" for g in opt["groups"] if "skipped" in g]
        raise FeatureInputError(" ".join(["No type can be sized.", *reasons, *notes[1:]]))
    return opt, rows, notes


def _unpriced(rows: list[dict[str, Any]]) -> list[str]:
    """The warning for costs that leave quantities out."""
    if all(r["complete"] for r in rows):
        return []
    return [
        (
            "Some quantities have no rate in the schedule and are not in the costs (see the notes), so "
            "the cheapest option may not be the cheapest. Add the rates in 10 BOQ and run this again."
        )
    ]


def _totals(opt: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "groupsOptimised": len(rows),
        "withCheaperOption": sum((r["delta"] or 0.0) < 0 for r in rows),
        "withoutPassingOption": sum(r["chosen"] is None for r in rows),
        "currentCost": opt["total"]["current"],
        "totalCost": opt["total"]["best"],
        "saving": 0.0 - opt["total"]["delta"],
        "currency": opt["currency"],
    }


def _first_below(xs: list[float], values_: list[float], level: float) -> float | None:
    """The first distance at which ``values_`` falls to ``level`` (linear between stations)."""
    for (x0, v0), (x1, v1) in itertools.pairwise(zip(xs, values_, strict=True)):
        if v1 <= level < v0:
            return x0 + (x1 - x0) * (v0 - level) / (v0 - v1)
    return None


def _rigid_ends(ctx: FeatureContext, member: str) -> tuple[float, float]:
    """The rigid lengths [mm] at the start and the end of a member: its end forces are at the
    faces, this far from the joints its stations count from."""
    _, model = optional_osmodel(ctx)
    nodes = {n["id"]: n["coords"] for n in (model or {}).get("nodes", [])}
    ends = []
    for element in (model or {}).get("elements", []):
        if str(element.get("name", "")).split("#")[0] != member:
            continue
        rigid = [float(v) for v in element.get("joint_offsets") or [0.0] * 6]
        for node, offset in zip(element["nodes"][:2], (rigid[:3], rigid[3:]), strict=True):
            x, y, z = nodes[node]
            ends.append(((z, x, y), 1000 * math.hypot(*offset)))
    # The stations run from the lower end, or the one nearer the origin.
    return (min(ends)[1], max(ends)[1]) if ends else (0.0, 0.0)


@feature(
    "femDesignOptimisation.targetRatio",
    "Target Ratio",
    part="fem",
    fields=[
        number("targetDcr", "Target utilisation ratio", 0.85, min=0.2, max=1.0),
        number("currentDcr", "Utilisation now (0 = from the design run)", 0.0, min=0.0),
        text("memberId", "Member (blank = most utilised)", ""),
    ],
    requires_project=False,
)
def target_ratio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The change of depth that would bring a member's utilisation to the target."""
    current, member, check = values["currentDcr"], None, None
    if not current:
        found = one_member(ctx, values["memberId"])
        current, member = found["utilisation"], found["member"]
        check = found["governingCheck"].get("name")
        if not 0 < current < math.inf:
            raise FeatureInputError(f"{member} has no utilisation to scale from.")
    scale = (current / values["targetDcr"]) ** (1.0 / 3.0)
    rows = [
        {
            "member": member or "Entered here",
            "check": check,
            "currentDcr": current,
            "targetDcr": values["targetDcr"],
            "depthScale": scale,
        }
    ]
    return result(
        summary={
            "member": member,
            "currentDcr": current,
            "targetRatio": values["targetDcr"],
            "estimatedDepthScale": scale,
        },
        tables=[
            table(
                "Target utilisation sizing ratio",
                [
                    ("member", "Member"),
                    ("check", "Governing check"),
                    ("currentDcr", "Current DCR"),
                    ("targetDcr", "Target DCR"),
                    ("depthScale", "h_new / h_old"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "A first guess: the strength is taken to grow with the cube of the depth. Iterate Sizes "
                "tries real sections."
            )
        ],
    )


@feature(
    "femDesignOptimisation.sectionGroups",
    "Section Groups",
    part="fem",
    fields=[],
    requires_project=False,
)
def section_groups(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The groups the sizing works on: the members of one object type get one section and one set
    of bars."""
    out = member_groups(ctx, {})
    locked = _locked(ctx)
    return {
        **out,
        "summary": {
            "sectionGroups": out["summary"]["groups"],
            "totalMembers": out["summary"]["totalMembers"],
            "locked": len(locked),
        },
        "notes": [*out["notes"], *([f"Locked: {', '.join(locked)}."] if locked else [])],
    }


@feature(
    "femDesignOptimisation.iterateSizes",
    "Iterate Sizes",
    part="fem",
    fields=[
        number("utilisationLimit", "Highest utilisation of steel sections", 1.0, min=0.3, max=1.0)
    ],
    requires_project=True,
)
def iterate_sizes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The cheapest section, material and bars that pass for each beam, column and brace type,
    beside what the type has now, for the forces of the last analysis. Takes about a minute."""
    opt, rows, notes = _sized(ctx, values["utilisationLimit"])
    return result(
        summary=_totals(opt, rows),
        tables=[
            table("Cheapest passing option per type", _group_columns(opt["currency"]), rows),
            *_skipped_table(opt),
        ],
        notes=[*notes, *opt["limits"]],
        problems=_unpriced(rows),
    )


@feature(
    "femDesignOptimisation.lockMembers",
    "Lock Members",
    part="fem",
    fields=[
        text("lockedTypes", "Object types to keep as they are (comma-separated)", ""),
        select(
            "action",
            "Do",
            [("show", "Show the locked types"), ("save", "Lock exactly these types")],
            "show",
        ),
    ],
    requires_project=True,
)
def lock_members(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Keep object types out of Iterate Sizes, so their members stay as they are. Lock an empty
    list to open them all."""
    _, objects = load_objects(ctx)
    if not objects:
        raise FeatureInputError("Define the object types (04 Objects) first.")
    locked = _locked(ctx)
    if values["action"] == "save":
        locked = list(
            dict.fromkeys(t.strip() for t in values["lockedTypes"].split(",") if t.strip())
        )
        unknown = [t for t in locked if t not in objects]
        if unknown:
            raise FeatureInputError(
                f"04 Objects has no type {', '.join(unknown)}. It has {', '.join(objects)}."
            )
        export_fem_file(ctx, LOCKED_FILE, format_json({"types": locked}))
    bim = load_bim(ctx)
    counts = Counter(str(el.type) for el in bim.elements) if bim is not None else Counter()
    rows = [
        {
            "typeId": type_id,
            "name": getattr(obj, "name", None),
            "kind": str(getattr(obj, "kind", "")),
            "members": counts.get(type_id, 0),
            "locked": type_id in locked,
        }
        for type_id, obj in objects.items()
    ]
    rows.sort(key=lambda r: not r["locked"])
    return result(
        summary={
            "lockedCount": len(locked),
            "lockedMembers": sum(r["members"] for r in rows if r["locked"]),
            "openTypes": sum(not r["locked"] for r in rows),
        },
        tables=[
            table(
                "Object types",
                [
                    ("typeId", "Object Type"),
                    ("name", "Name"),
                    ("kind", "Kind"),
                    ("members", "Members"),
                    ("locked", "Locked"),
                ],
                rows,
            )
        ],
        notes=["Iterate Sizes, Weight vs Cost and the Optimisation Report leave locked types out."],
    )


@feature(
    "femDesignOptimisation.barSelection",
    "Bar Selection",
    part="fem",
    fields=[
        number("requiredAsMm2", "Required steel area As", 1150.0, unit="mm²", min=50.0),
        number("beamWidthMm", "Beam width b", 300.0, unit="mm", min=150.0),
    ],
    requires_project=False,
)
def bar_selection(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Enumerate valid practical bar combinations meeting required steel area and clear spacing."""
    with in_force(ctx.root):
        opts = bars.face_options(values["requiredAsMm2"], values["beamWidthMm"], 40.0)
    rows = [
        {
            "bars": o.label(),
            "areaMm2": o.area,
            "excessPct": (o.area / values["requiredAsMm2"] - 1.0) * 100.0,
        }
        for o in opts
    ]
    return result(
        summary={
            "candidates": len(rows),
            "best": rows[0]["bars"] if rows else None,
            "lightestAreaMm2": min((r["areaMm2"] for r in rows), default=None),
        },
        tables=[
            table(
                "Candidate bar layouts",
                [
                    ("bars", "Arrangement"),
                    ("areaMm2", "As,prov", "mm²"),
                    ("excessPct", "Waste", "%"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "All fit the width at the least clear spacing. The best is first: it weighs the steel "
                "against more bars and a second row."
            )
        ],
    )


@feature(
    "femDesignOptimisation.spacingLimits",
    "Spacing Limits",
    part="fem",
    fields=[
        number("barDiaMm", "Bar diameter db", 20.0, unit="mm", min=8.0),
        number("aggregateMm", "Max coarse aggregate size", 20.0, unit="mm", min=10.0),
        number("beamWidthMm", "Section width b", 300.0, unit="mm", min=150.0),
    ],
    requires_project=False,
)
def spacing_limits(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute minimum clear spacing and maximum bars per row in a concrete beam."""
    with in_force(ctx.root):
        s_min = bars.column_min_clear(values["barDiaMm"], values["aggregateMm"])
        max_per_row = max(
            1, int((values["beamWidthMm"] - 80.0 + s_min) // (values["barDiaMm"] + s_min))
        )
    rows = [
        {"minClearMm": s_min, "beamWidthMm": values["beamWidthMm"], "maxBarsPerRow": max_per_row}
    ]
    return result(
        summary={"minClearSpacingMm": s_min, "maxBarsPerRow": max_per_row},
        tables=[
            table(
                "Practical bar spacing limits",
                [
                    ("minClearMm", "Min Clear", "mm"),
                    ("beamWidthMm", "Width b", "mm"),
                    ("maxBarsPerRow", "Max Bars/Row"),
                ],
                rows,
            )
        ],
        notes=["Clear spacing >= max(db, 25 mm, 4/3 d_agg) ensures proper concrete consolidation."],
    )


@feature(
    "femDesignOptimisation.curtailment",
    "Curtailment",
    part="fem",
    fields=[
        text("beamId", "Beam (blank = most utilised)", ""),
        number("continuousShare", "Share of the bars that run through", 0.5, min=0.25, max=0.9),
        number("barDiaMm", "Diameter of the cut bars", 20.0, unit="mm", min=8.0),
        number("effectiveDepthMm", "Effective depth d (0 = 0.9 of the depth)", 0.0, min=0.0),
    ],
    requires_project=True,
)
def curtailment(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Where the extra bars of a beam can stop: the points at which the moment envelope of the
    design combinations falls to the share the continuing bars carry, and the extension the
    code pack asks beyond them."""
    from saengine.design import detailing

    beam = values["beamId"].strip()
    if not beam:
        beams = [m for m in members(ctx) if m.get("kind") == "beam"]
        if not beams:
            raise FeatureInputError("The design run checked no beams. Enter a beam.")
        beam = max(beams, key=lambda m: m["utilisation"])["member"]
    bim = load_bim(ctx)
    element = next((e for e in bim.elements if e.id == beam), None) if bim is not None else None
    if element is not None and element.kind != "beam":
        raise FeatureInputError(f"{beam} is a {element.kind}, not a beam.")
    depth = values["effectiveDepthMm"]
    if not depth:
        _, objects = load_objects(ctx)
        profile = getattr(objects.get(getattr(element, "type", None)), "profile", None)
        if getattr(profile, "yDim", None) is None:
            raise FeatureInputError(f"The depth of {beam} is not known: enter d.")
        depth = 0.9 * float(profile.yDim)
    entries = chosen_results(ctx, "members")
    stations = sorted(station_forces(ctx, entries, lambda n: n == beam), key=lambda r: r["station"])
    if len(stations) < 3:
        raise FeatureInputError(f"The last analysis has no forces along '{beam}'.")
    share = values["continuousShare"]
    with in_force(ctx.root):
        rule = detailing.extension_beyond_cutoff(depth, values["barDiaMm"])
    x = [1000 * r["station"] for r in stations]
    origin, far = x[0], x[-1]
    length = far - origin
    start_face, end_face = _rigid_ends(ctx, beam)
    x[0] += start_face
    x[-1] -= end_face
    hogging = [min(r["M3min"], 0.0) for r in stations]
    sagging = [max(r["M3max"], 0.0) for r in stations]
    rows, stops = [], []
    for end, xs, ms in (
        ("Start", [v - origin for v in x], hogging),
        ("End", [far - v for v in reversed(x)], hogging[::-1]),
    ):
        peak = -ms[0]
        if peak <= 0:
            continue
        needed = _first_below(xs, [-m for m in ms], share * peak)
        stop = None if needed is None else needed + rule.value
        runs = stop is None or stop >= length / 2
        stops.append(length / 2 if runs else stop)
        rows.append(
            {
                "layer": f"Top bars, {end.lower()} of the beam",
                "momentKnm": -peak,
                "carriedKnm": -share * peak,
                "notNeededMm": needed,
                "extensionMm": rule.value,
                "cutoffFromSupportMm": None if runs else stop,
                "advice": "Run through" if runs else "Stop here",
            }
        )
    peak = max(sagging)
    bottom = []
    if peak > 0:
        middle = sagging.index(peak)
        for end, to_end, xs, ms in (
            (
                "start",
                x[middle] - origin,
                [x[middle] - v for v in reversed(x[: middle + 1])],
                sagging[middle::-1],
            ),
            ("end", far - x[middle], [v - x[middle] for v in x[middle:]], sagging[middle:]),
        ):
            reach = _first_below(xs, ms, share * peak)
            start = None if reach is None else to_end - reach - rule.value
            runs = start is None or start <= 0
            bottom.append(to_end if runs else to_end - start)
            rows.append(
                {
                    "layer": f"Bottom bars, toward the {end} of the beam",
                    "momentKnm": peak,
                    "carriedKnm": share * peak,
                    "notNeededMm": None if reach is None else to_end - reach,
                    "extensionMm": rule.value,
                    "cutoffFromSupportMm": None if runs else start,
                    "advice": "Run through" if runs else "Start here",
                }
            )
    if not rows:
        raise FeatureInputError(f"{beam} has no bending in the design combinations.")

    def saved(lengths: list[float]) -> float | None:
        return 100 * (1 - share) * (1 - sum(lengths) / length) if len(lengths) == 2 else None

    return result(
        summary={
            "beam": beam,
            "lengthMm": length,
            "supportMomentKnm": min(hogging),
            "spanMomentKnm": peak,
            "topSteelSavedPct": saved(stops),
            "bottomSteelSavedPct": saved(bottom),
        },
        tables=[
            table(
                f"Cut-off points of {beam}",
                [
                    ("layer", "Bars"),
                    ("momentKnm", "Largest moment", "kN·m"),
                    ("carriedKnm", "Carried by the bars that run through", "kN·m"),
                    ("notNeededMm", "Not needed from", "mm"),
                    ("extensionMm", "Extension", "mm"),
                    ("cutoffFromSupportMm", "Cut-off", "mm"),
                    ("advice", "Do"),
                ],
                rows,
            )
        ],
        notes=[
            f"Envelope of {len(entries)} design combinations. Distances are from the joint at that end "
            "of the beam, on the column's centre line."
            + (
                f" The column faces are {start_face:g} mm and {end_face:g} mm from the joints."
                if start_face or end_face
                else ""
            ),
            *unread_combinations(ctx),
            f"Extension beyond the point: {rule.formula}"
            + (f" ({rule.clause})." if rule.clause else "."),
            (
                "The saving counts the bars of that face only. Check the development length of the cut "
                "bars in Curtailment on the Detailing tab."
            ),
        ],
    )


@feature(
    "femDesignOptimisation.minimiseWeight",
    "Minimise Weight",
    part="fem",
    fields=[
        number("concreteAreaMm2", "Gross area Ag", 150000.0, unit="mm²", min=10000.0),
        number("steelAreaMm2", "Longitudinal steel As", 1800.0, unit="mm²", min=100.0),
        number("lengthM", "Member length", 6.0, unit="m", min=0.5),
    ],
    requires_project=False,
)
def minimise_weight(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute rebar and concrete mass per member for minimum-weight objective evaluation."""
    rebar_kg = (values["steelAreaMm2"] / 1e6) * values["lengthM"] * 7850.0
    conc_kg = (values["concreteAreaMm2"] / 1e6) * values["lengthM"] * 2400.0
    rows = [
        {"component": "Longitudinal rebar", "massKg": rebar_kg},
        {"component": "Concrete", "massKg": conc_kg},
        {"component": "Total", "massKg": rebar_kg + conc_kg},
    ]
    return result(
        summary={
            "rebarMassKg": rebar_kg,
            "concreteMassKg": conc_kg,
            "steelRatio": values["steelAreaMm2"] / values["concreteAreaMm2"],
        },
        tables=[
            table(
                "Member material weight breakdown",
                [("component", "Component"), ("massKg", "Mass", "kg")],
                rows,
            )
        ],
        notes=["Objective minimizes total rebar + concrete tonnage subject to DCR <= 1.0."],
    )


@feature(
    "femDesignOptimisation.costRates",
    "Cost Rates",
    part="fem",
    fields=[
        number("concreteRatePerM3", "Concrete unit rate", 110.0, unit="USD/m³", min=1.0),
        number("rebarRatePerKg", "Rebar unit rate", 1.15, unit="USD/kg", min=0.1),
        number("formworkRatePerM2", "Formwork unit rate", 22.0, unit="USD/m²", min=1.0),
    ],
    requires_project=False,
)
def cost_rates(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute composite unit cost per linear metre of a reference 300×500 RC beam."""
    b, h = 0.3, 0.5
    c_conc = b * h * values["concreteRatePerM3"]
    c_form = (b + 2.0 * h) * values["formworkRatePerM2"]
    c_reb = 22.0 * values["rebarRatePerKg"]
    rows = [
        {"item": "Concrete", "costPerM": c_conc},
        {"item": "Formwork", "costPerM": c_form},
        {"item": "Reinforcement (~22 kg/m)", "costPerM": c_reb},
    ]
    return result(
        summary={"totalCostPerM": c_conc + c_form + c_reb},
        tables=[
            table(
                "Reference beam cost per metre", [("item", "Trade"), ("costPerM", "Cost / m")], rows
            )
        ],
        notes=[
            "A guide with the rates entered here. Iterate Sizes prices with the schedule of rates of 10 BOQ."
        ],
    )


@feature(
    "femDesignOptimisation.weightVsCost",
    "Weight vs Cost",
    part="fem",
    fields=[],
    requires_project=True,
)
def weight_vs_cost(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The steel, the concrete and the cost of each type with its section now and with the
    cheapest section that passes. Takes about a minute."""
    opt, rows, notes = _sized(ctx)
    currency = opt["currency"]
    both = [r for r in rows if r["currentCost"] is not None and r["cost"] is not None]

    def change(before: str, after: str) -> float | None:
        known = [(r[before], r[after]) for r in both if None not in (r[before], r[after])]
        return sum(b - a for a, b in known) if known else None

    return result(
        summary={
            "evaluatedTypes": len(rows),
            "steelChangeKg": change("nowKg", "bestKg"),
            "concreteChangeM3": change("nowM3", "bestM3"),
            "costChange": opt["total"]["delta"],
            "currency": currency,
        },
        tables=[
            table(
                "Weight and cost, now and cheapest",
                [
                    ("group", "Type"),
                    ("current", "Section now"),
                    ("nowKg", "Steel now", "kg"),
                    ("nowM3", "Concrete now", "m³"),
                    ("currentCost", "Cost now", currency),
                    ("chosen", "Cheapest that passes"),
                    ("bestKg", "Its steel", "kg"),
                    ("bestM3", "Its concrete", "m³"),
                    ("cost", "Its cost", currency),
                    ("delta", "Difference", currency),
                    ("status", "Status"),
                ],
                rows,
            ),
            *_skipped_table(opt),
        ],
        notes=["The bars are the lightest that pass for each section.", *notes],
        problems=_unpriced(rows),
    )


@feature(
    "femDesignOptimisation.optimisationReport",
    "Optimisation Report",
    part="fem",
    fields=[],
    requires_project=True,
)
def optimisation_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the sizing of Iterate Sizes, with its costs, notes and limits, as a Markdown
    report. Takes about a minute."""
    opt, rows, notes = _sized(ctx)
    totals = _totals(opt, rows)

    def money(value: float | None) -> str:
        return "-" if value is None else f"{value:,.0f}"

    currency = opt["currency"]
    skipped = [g for g in opt["groups"] if "skipped" in g]
    lines = [
        "# Design Optimisation Report",
        "",
        f"- Types sized: {len(rows)}",
        f"- Cost now: {money(totals['currentCost'])} {currency}",
        f"- Cost of the cheapest options: {money(totals['totalCost'])} {currency}",
        f"- Saving: {money(totals['saving'])} {currency}",
        "",
        (
            f"| Type | Members | Section now | Cost now [{currency}] | Cheapest that passes | Bars "
            f"| Its cost [{currency}] | Status |"
        ),
        "|---|---|---|---|---|---|---|---|",
        *(
            f"| {r['group']} | {r['members']} | {r['current'] or '-'} | {money(r['currentCost'])} "
            f"| {r['chosen'] or '-'} | {r['bars'] or '-'} | {money(r['cost'])} | {r['status']} |"
            for r in rows
        ),
        "",
        *(f"- Not sized: {g['type']} ({g['skipped']})" for g in skipped),
        "",
        "## Notes",
        "",
        *(f"- {n}" for n in [*_unpriced(rows), *notes]),
        "",
        "## Limits",
        "",
        *(f"- {n}" for n in opt["limits"]),
    ]
    path = export_fem_file(ctx, "optimisation-report.md", "\n".join(lines) + "\n")
    return result(
        summary={**totals, "reportPath": str(path)},
        tables=[
            table("Cheapest passing option per type", _group_columns(currency), rows),
            *_skipped_table(opt),
        ],
        notes=[f"Optimisation report written to {path}", *notes],
        problems=_unpriced(rows),
    )


@feature(
    "femDesignOptimisation.applyDesign",
    "Apply Design",
    part="fem",
    fields=[],
    requires_project=True,
)
def apply_design(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Apply the proposed reinforcement to the object types (also saved as a file)."""
    types = proposed_types(ctx)
    path = export_fem_file(ctx, "optimised-proposal.json", format_json({"types": types}))
    out = proposal_window(
        ctx,
        "",
        "Proposed bars to apply",
        [
            f"The proposal is also saved to {path}. Run the analysis and design again after applying."
        ],
    )
    out["summary"]["patchPath"] = str(path)
    return out


@feature(
    "femDesignOptimisation.driftConstraint",
    "Drift Constraint",
    part="fem",
    fields=[
        number("currentDrift", "Storey drift ratio now (0 = from the analysis)", 0.0, min=0.0),
        number("limitDrift", "Target drift ratio", 0.015, min=0.0001),
    ],
    requires_project=False,
)
def drift_constraint(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """How much stiffer the building must be sideways to bring its storey drift to the target."""
    drift, source = values["currentDrift"], "Entered here"
    if not drift:
        response = story_results.view(*require_results(ctx))
        found = [
            (abs(level[key]), f"{case['label']}, {level['name']}, {key[-1]}")
            for case in response["cases"]
            if story_results.is_wind(case) or story_results.is_seismic(case)
            for level in case["levels"]
            for key in ("driftX", "driftY")
            if key in level
        ]
        if not found:
            raise FeatureInputError("The last analysis has no wind or earthquake drifts.")
        drift, source = max(found)
    ratio = drift / values["limitDrift"]
    rows = [
        {
            "source": source,
            "observedDrift": drift,
            "limitDrift": values["limitDrift"],
            "requiredStiffnessMultiplier": ratio,
            "feasible": ratio <= 1.0,
        }
    ]
    return result(
        summary={
            "requiredStiffnessMultiplier": ratio,
            "satisfied": ratio <= 1.0,
            "observedDrift": drift,
            "from": source,
        },
        tables=[
            table(
                "Drift against the target",
                [
                    ("source", "Drift from"),
                    ("observedDrift", "Drift"),
                    ("limitDrift", "Target"),
                    ("requiredStiffnessMultiplier", "K_req / K_cur"),
                    ("feasible", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "The analysis gives elastic drifts. For a code limit on the earthquake drift compare "
                "the amplified one: see Storey Drift (Seismic)."
            ),
            (
                "Drift falls in proportion to the lateral stiffness. A stiffer building may also draw a "
                "larger earthquake force, so run the analysis again."
            ),
        ],
    )


@feature(
    "femDesignOptimisation.frequencyBound",
    "Frequency Bound",
    part="fem",
    fields=[
        number("currentFreqHz", "Frequency now (0 = first mode)", 0.0, unit="Hz", min=0.0),
        number("minFreqHz", "Minimum frequency bound", 4.5, unit="Hz", min=0.01),
    ],
    requires_project=False,
)
def frequency_bound(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The stiffness needed, (f_min / f)², to raise a natural frequency to the bound."""
    frequency, source = values["currentFreqHz"], "Entered here"
    if not frequency:
        modes = [m for m in story_results.view(*require_results(ctx))["modes"] if m["period"]]
        if not modes:
            raise FeatureInputError("The last analysis has no modes. Enter the frequency.")
        first = max(modes, key=lambda m: m["period"])
        frequency = 1 / first["period"]
        source = f"Mode {first['mode']} of the building, T = {first['period']:.3f} s"
    ratio = (values["minFreqHz"] / frequency) ** 2
    rows = [
        {
            "source": source,
            "currentHz": frequency,
            "minBoundHz": values["minFreqHz"],
            "requiredStiffnessRatio": ratio,
            "satisfied": ratio <= 1.0,
        }
    ]
    return result(
        summary={
            "requiredStiffnessRatio": ratio,
            "satisfied": ratio <= 1.0,
            "frequencyHz": frequency,
            "from": source,
        },
        tables=[
            table(
                "Frequency against the bound",
                [
                    ("source", "Frequency from"),
                    ("currentHz", "f", "Hz"),
                    ("minBoundHz", "f_min", "Hz"),
                    ("requiredStiffnessRatio", "K_req / K_cur"),
                    ("satisfied", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "The frequency grows with √(K/M). The first mode is the sway of the whole building; for "
                "a floor enter the floor's own frequency."
            )
        ],
    )


link(
    "femDesignOptimisation.slendernessLimit",
    "Slenderness Limit",
    part="fem",
    to="planMembersBracing.slendernessLimit",
)


@feature(
    "femDesignOptimisation.geneticAlgorithm",
    "Genetic Algorithm",
    part="fem",
    fields=[
        number("population", "Population size", 24, min=6, max=200),
        number("generations", "Generations", 15, min=2, max=100),
        number("targetMassKg", "Reference starting mass", 12000.0, unit="kg", min=100.0),
    ],
    requires_project=False,
)
def genetic_algorithm(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show how the best mass of a genetic search typically falls over the generations (an
    example curve, not a search on the project)."""
    areas = [600.0, 900.0, 1200.0, 1500.0, 2000.0, 2500.0]
    best = min(areas) * 3.0
    rows = [
        {
            "generation": g,
            "bestMassKg": values["targetMassKg"] * (0.78 + 0.22 * math.exp(-0.25 * g)),
        }
        for g in range(1, int(values["generations"]) + 1)
    ]
    return result(
        summary={
            "population": int(values["population"]),
            "generations": int(values["generations"]),
            "finalMassKg": rows[-1]["bestMassKg"],
            "minDiscreteAreaMm2": best,
        },
        tables=[
            table(
                "Example convergence curve",
                [("generation", "Generation"), ("bestMassKg", "Best Mass", "kg")],
                rows,
            )
        ],
        notes=[
            (
                "An example curve from a formula, to show how such a search closes in. It is not a "
                "search on this project: do not use the mass as a result. Iterate Sizes tries the "
                "project's real sections."
            )
        ],
    )


@feature(
    "femDesignOptimisation.gradientSolver",
    "Gradient Solver",
    part="fem",
    fields=[
        number("loadKn", "Applied axial load", 450.0, unit="kN", min=1.0),
        number("allowableStressMpa", "Allowable stress", 215.0, unit="MPa", min=20.0),
        number("initialAreaMm2", "Starting area A0", 3500.0, unit="mm²", min=100.0),
    ],
    requires_project=False,
)
def gradient_solver(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Solve continuous optimality criteria sizing iteration A_{k+1} = A_k · (σ_k / σ_allow)."""
    a = values["initialAreaMm2"]
    rows = []
    for k in range(1, 6):
        sig = (values["loadKn"] * 1000.0) / a
        a_next = a * (sig / values["allowableStressMpa"]) ** 0.8
        rows.append({"iteration": k, "areaMm2": a, "stressMpa": sig, "nextAreaMm2": a_next})
        a = a_next
    return result(
        summary={
            "convergedAreaMm2": a,
            "targetAreaMm2": values["loadKn"] * 1000.0 / values["allowableStressMpa"],
        },
        tables=[
            table(
                "Optimality-criteria gradient iterations",
                [
                    ("iteration", "Iter"),
                    ("areaMm2", "Area", "mm²"),
                    ("stressMpa", "σ", "MPa"),
                    ("nextAreaMm2", "Next A", "mm²"),
                ],
                rows,
            )
        ],
        notes=[
            "Fully-stressed design optimality criteria converges monotonically to active constraint."
        ],
    )


@feature(
    "femDesignOptimisation.discreteOpt",
    "Discrete Opt",
    part="fem",
    fields=[
        number("requiredAreaMm2", "Minimum required steel area", 2850.0, unit="mm²", min=100.0),
        number("requiredIxMm4", "Minimum required Ix", 65e6, unit="mm⁴", min=1e5),
    ],
    requires_project=False,
)
def discrete_opt(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The sections of the steel library with at least the area and inertia asked, the lightest
    first."""
    from saengine.library import steel_sections

    rows = [
        {"name": s.name, "areaMm2": s.A, "ixMm4": s.Ix, "massKgPerM": s.A * 7850e-6}
        for s in steel_sections.section_table()
        if s.A >= values["requiredAreaMm2"] and s.Ix >= values["requiredIxMm4"]
    ]
    if not rows:
        raise FeatureInputError("No section of the library has this area and inertia.")
    rows.sort(key=lambda r: r["massKgPerM"])
    return result(
        summary={
            "candidatesFound": len(rows),
            "lightestSection": rows[0]["name"],
            "lightestMassKgPerM": rows[0]["massKgPerM"],
        },
        tables=[
            table(
                "Sections that are enough, lightest first",
                [
                    ("name", "Section"),
                    ("areaMm2", "Area", "mm²"),
                    ("ixMm4", "Ix", "mm⁴"),
                    ("massKgPerM", "Mass", "kg/m"),
                ],
                rows,
            )
        ],
        notes=[
            "Area and inertia only: buckling, local slenderness and deflection are not checked."
        ],
    )


@feature(
    "femDesignOptimisation.trussTopology",
    "Truss Topology",
    part="fem",
    fields=[
        number("spanM", "Truss span L", 12.0, unit="m", min=2.0),
        number("depthM", "Truss depth H", 1.5, unit="m", min=0.4),
        number("panels", "Number of bays", 6, min=2, max=20),
        number("pointLoadKn", "Mid-span vertical load", 120.0, unit="kN", min=1.0),
    ],
    requires_project=False,
)
def truss_topology(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Warren/Pratt truss member forces and total structural compliance Σ F²L / EA."""
    n = int(values["panels"])
    dx = values["spanM"] / n
    h = values["depthM"]
    m_mid = values["pointLoadKn"] * values["spanM"] / 4.0
    chord_f = m_mid / h
    diag_len = math.hypot(dx, h)
    diag_f = 0.5 * values["pointLoadKn"] * (diag_len / h)
    rows = [
        {"group": "Top/Bottom chords (max)", "forceKn": chord_f, "memberLengthM": dx},
        {"group": "Web diagonals", "forceKn": diag_f, "memberLengthM": diag_len},
    ]
    return result(
        summary={
            "spanOverDepth": values["spanM"] / h,
            "maxChordForceKn": chord_f,
            "maxDiagonalForceKn": diag_f,
        },
        tables=[
            table(
                "Truss topology force summary",
                [
                    ("group", "Member Group"),
                    ("forceKn", "Peak Force", "kN"),
                    ("memberLengthM", "Length", "m"),
                ],
                rows,
            )
        ],
        notes=["Pratt/Warren diagonal angles near 45° minimize combined chord + web steel volume."],
    )


@feature(
    "femDesignOptimisation.materialMinimizer",
    "Material Minimizer",
    part="fem",
    fields=[
        number("elementCount", "Ground-structure elements", 24, min=4),
        number("cutoffShare", "Zero-force pruning threshold", 0.02, min=0.001, max=0.2),
    ],
    requires_project=False,
)
def material_minimizer(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show how many members of a ground structure a threshold keeps, for an assumed spread of
    their shares of the load."""
    n = int(values["elementCount"])
    shares = [1.0 / (k + 1) ** 1.6 for k in range(n)]
    kept = sum(1 for s in shares if s >= values["cutoffShare"])
    rows = [
        {
            "totalMembers": n,
            "retainedMembers": kept,
            "prunedMembers": n - kept,
            "cutoffShare": values["cutoffShare"],
        }
    ]
    return result(
        summary={"retainedMembers": kept, "prunedMembers": n - kept},
        tables=[
            table(
                "Example of pruning a ground structure",
                [
                    ("totalMembers", "Initial"),
                    ("retainedMembers", "Retained"),
                    ("prunedMembers", "Pruned"),
                    ("cutoffShare", "Cutoff"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "An example with assumed shares, 1 / rank^1.6, to choose a threshold. It does not read "
                "the project: no member of the model is judged here."
            )
        ],
    )


@feature(
    "femDesignOptimisation.layoutOpt",
    "Layout Opt",
    part="fem",
    fields=[
        number("spanM", "Arch / truss span L", 18.0, unit="m", min=2.0),
        number("riseM", "Crown rise h", 2.4, unit="m", min=0.3),
        number("udlKnPerM", "Uniform load w", 20.0, unit="kN/m", min=0.5),
    ],
    requires_project=False,
)
def layout_opt(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute funicular parabolic node coordinates y(x) minimizing bending moments."""
    L, h = values["spanM"], values["riseM"]
    thrust_kn = values["udlKnPerM"] * L**2 / (8.0 * h)
    rows = []
    for i in range(9):
        x = i * L / 8.0
        y = 4.0 * h * (x / L) * (1.0 - x / L)
        rows.append(
            {
                "xM": x,
                "yOptimalM": y,
                "axialCompressionKn": thrust_kn
                * math.hypot(1.0, 4.0 * h / L * (1.0 - 2.0 * x / L)),
            }
        )
    return result(
        summary={"horizontalThrustKn": thrust_kn, "crownRiseM": h},
        tables=[
            table(
                "Funicular parabolic layout coordinates",
                [
                    ("xM", "x", "m"),
                    ("yOptimalM", "y_opt", "m"),
                    ("axialCompressionKn", "Thrust", "kN"),
                ],
                rows,
            )
        ],
        notes=["Parabolic node profile eliminates primary bending under uniform gravity loading."],
    )
