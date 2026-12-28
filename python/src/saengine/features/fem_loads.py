"""FEM Model - Loads tab: load cases, patterns, combinations, envelopes, gravity/lateral loads, and balance audits."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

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
    text,
)
from saengine.features import table_results as tr
from saengine.features.fem_common import (
    combination_pairs,
    load_bim,
    load_materials,
    load_objects,
    load_settings,
    optional_osmodel,
    require_results,
    seismic_site,
    wind_site,
)
from saengine.fem import result_tables
from saengine.structural import combinations as fem_combos
from saengine.structural import loads as fem_loads
from saengine.structural import notional_loads as fem_notional
from saengine.structural import snow_load, thermal

#: The member force components of the result tables, with their units.
FORCES = {"P": "kN", "V2": "kN", "V3": "kN", "T": "kN·m", "M2": "kN·m", "M3": "kN·m"}


def station_forces(
    ctx: FeatureContext, entries: list[dict[str, Any]], names: Callable[[str], bool]
) -> list[dict[str, Any]]:
    """The least and greatest forces at each station of the members ``names`` accepts, over the
    results in ``entries``: rows ``{"member", "station", "Pmin", "Pmax", ... "M3max"}``."""
    stations: dict[tuple[str, float], dict[str, Any]] = {}
    for entry in entries:
        forces = tr.read(ctx, entry, "members")
        signed = forces.has("M3min")
        forces.need("Member", "Station", *(f"{f}min" if signed else f for f in FORCES))
        for row in forces.rows:
            name = str(row["Member"])
            if not names(name):
                continue
            record = stations.setdefault(
                (name, row["Station"]), {"member": name, "station": row["Station"]}
            )
            for force in FORCES:
                low = row[f"{force}min"] if signed else row[force]
                high = row[f"{force}max"] if signed else row[force]
                record[f"{force}min"] = min(record.get(f"{force}min", low), low)
                record[f"{force}max"] = max(record.get(f"{force}max", high), high)
    return list(stations.values())


def chosen_results(ctx: FeatureContext, table_id: str, case: str = "") -> list[dict[str, Any]]:
    """The results a window reads: the one called ``case``, or every design combination, the
    response spectrum ones included, when it is blank."""
    found = tr.entries(ctx, table_id)
    if case.strip():
        return [tr.choose(found, case)]
    chosen = [e for e in found if e["group"] in ("combination", "spectrum")]
    if not chosen:
        raise FeatureInputError(
            "The last analysis has no design combinations. Enter a load case instead."
        )
    return chosen


def unread_combinations(ctx: FeatureContext, case: str = "") -> list[str]:
    """The note on the combinations the design run forms itself (live load arrangements, wind
    from two directions or with torsion), which the result tables do not have. None when one
    ``case`` is asked for."""
    if case.strip():
        return []
    return result_tables.unread_combinations(
        tr.code(e) for e in tr.entries(ctx, "members") if e["group"] == "case"
    )


def force_extremes(
    ctx: FeatureContext, case: str = "", member: str = "", forces: tuple[str, ...] = tuple(FORCES)
) -> tuple[list[dict[str, Any]], list[str]]:
    """The least and greatest ``forces`` of each member with the station and the result that
    give them: rows ``{"member", "M3min", "M3minAt", "M3minBy", "M3max", ...}``, and the
    results read. A blank ``case``: every design combination, with both sides of the response
    spectrum ones (the engine's envelope table leaves those out). ``member``: only that one."""
    chosen = chosen_results(ctx, "members", case)
    wanted = member.strip()
    extremes: dict[str, dict[str, Any]] = {}
    for entry in chosen:
        forces_table = tr.read(ctx, entry, "members")
        signed = forces_table.has(f"{forces[0]}min")
        sides = {s: [(f, f + s if signed else f) for f in forces] for s in ("min", "max")}
        forces_table.need("Member", "Station", *(c for pairs in sides.values() for _, c in pairs))
        for row in forces_table.rows:
            name = str(row["Member"])
            if wanted and name != wanted:
                continue
            record = extremes.setdefault(name, {"member": name})
            for side, pairs in sides.items():
                for force, column in pairs:
                    value, key = float(row[column]), force + side
                    if key not in record or (
                        value < record[key] if side == "min" else value > record[key]
                    ):
                        record[key] = value
                        record[key + "At"] = row["Station"]
                        record[key + "By"] = tr.code(entry)
    if not extremes:
        raise FeatureInputError(f"The last analysis has no member called '{wanted}'.")
    return list(extremes.values()), [tr.code(e) for e in chosen]


def governing(row: dict[str, Any], force: str) -> dict[str, Any]:
    """The larger side of a :func:`force_extremes` row: ``value``, ``at``, ``by``."""
    side = "max" if abs(row[force + "max"]) >= abs(row[force + "min"]) else "min"
    key = force + side
    return {"value": row[key], "at": row[key + "At"], "by": row[key + "By"]}


def applied_resultants(model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The total load of each pattern in global axes [kN]: ``nodal`` and ``member`` (X, Y, Z;
    a member load is its intensity times the loaded length, turned from the member's axes) and
    ``up`` / ``side`` (the sums of the upward and the sideways parts of the single loads)."""
    from saengine.structural.results import _elements

    offsets = {e["id"]: e.get("joint_offsets") for e in model.get("elements", [])}
    nodes = {n["id"]: n["coords"] for n in model.get("nodes", [])}
    frames = {}
    # The engine's own axes; older models write the element type in another case.
    known = [{**e, "type": "ElasticBeamColumn"} for e in model.get("elements", [])]
    for e in _elements({**model, "elements": known}):
        rigid = [float(v) for v in offsets.get(e.id) or [0.0] * 6]
        start = [float(c) + d for c, d in zip(nodes[e.i], rigid[:3], strict=True)]
        end = [float(c) + d for c, d in zip(nodes[e.j], rigid[3:], strict=True)]
        # The rigid ends carry no load: the analysis loads the length between them.
        frames[e.id] = (e.axes, math.dist(start, end))
    out: dict[str, dict[str, Any]] = {}
    for pattern in model.get("load_patterns", []):
        nodal, member, up, side = [0.0] * 3, [0.0] * 3, 0.0, 0.0
        loads = [
            (nodal, (load.get("forces") or [])[:3]) for load in pattern.get("nodal_loads") or []
        ]
        lost = 0
        for load in pattern.get("element_loads") or []:
            if load.get("element_id") not in frames:
                lost += 1
                continue
            axes, length = frames[load["element_id"]]
            local = [float(load.get(k) or 0.0) * length for k in ("wx", "wy", "wz")]
            loads.append(
                (member, [sum(float(axes[r][c]) * local[r] for r in range(3)) for c in range(3)])
            )
        for total, force in loads:
            if len(force) < 3:
                continue
            for axis in range(3):
                total[axis] += float(force[axis]) / 1000
            up += max(float(force[2]), 0.0) / 1000
            side += math.hypot(float(force[0]), float(force[1])) / 1000
        out[str(pattern.get("name", ""))] = {
            "nodal": nodal,
            "member": member,
            "total": [a + b for a, b in zip(nodal, member, strict=True)],
            "up": up,
            "side": side,
            "notCounted": lost,
        }
    return out


def _case_loads(ctx: FeatureContext) -> dict[str, dict[str, Any]]:
    """:func:`applied_resultants` per static case code: the sum of the case's patterns."""
    _, model = optional_osmodel(ctx)
    if model is None:
        raise FeatureInputError("Derive 08 FEM/model.osmodel first to read the applied loads.")
    patterns = applied_resultants(model)
    names = {p.get("id"): str(p.get("name", "")) for p in model.get("load_patterns", [])}
    out = {}
    for analysis in model.get("analyses", []):
        used = [patterns[names[i]] for i in analysis.get("pattern_ids") or [] if i in names]
        if not used:
            continue
        code = str(analysis.get("name", "")).split(":")[0].strip().upper()
        out[code] = {
            **{
                k: [sum(p[k][i] for p in used) for i in range(3)]
                for k in ("nodal", "member", "total")
            },
            "notCounted": sum(p["notCounted"] for p in used),
        }
    return out


@feature(
    "femLoads.loadCases",
    "Load Cases",
    part="fem",
    fields=[text("filterKind", "Case type or name filter (blank = all)", "")],
    requires_project=False,
)
def load_cases(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The load cases of the analysis model, with the load patterns each one applies."""
    _, model = optional_osmodel(ctx)
    if not (model and model.get("analyses")):
        raise FeatureInputError("Derive the analysis model first: it has the load cases.")
    names = {p.get("id"): str(p.get("name", "")) for p in model.get("load_patterns", [])}
    filt = values["filterKind"].strip().lower()
    rows = [
        {
            "id": a.get("id"),
            "name": str(a.get("name", "")),
            "type": str(a.get("type", "Static")),
            "patterns": ", ".join(names.get(i, str(i)) for i in a.get("pattern_ids") or []),
        }
        for a in model["analyses"]
        if filt in str(a.get("type", "")).lower() or filt in str(a.get("name", "")).lower()
    ]
    return result(
        summary={
            "caseCount": len(rows),
            "casesInModel": len(model["analyses"]),
            "static": sum(1 for r in rows if r["type"] == "Static"),
        },
        tables=[
            table(
                "Load cases",
                [
                    ("id", "ID"),
                    ("name", "Name"),
                    ("type", "Analysis Type"),
                    ("patterns", "Patterns"),
                ],
                rows,
            )
        ],
        notes=[] if rows else [f"No load case has '{values['filterKind'].strip()}' in its name."],
    )


@feature(
    "femLoads.loadPatterns",
    "Load Patterns",
    part="fem",
    fields=[],
    requires_project=False,
)
def load_patterns(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The load patterns of the analysis model: how many loads each has and what they add up to."""
    _, model = optional_osmodel(ctx)
    if not (model and model.get("load_patterns")):
        raise FeatureInputError("Derive the analysis model first: it has the load patterns.")
    totals = applied_resultants(model)
    rows = []
    for p in model["load_patterns"]:
        total = totals[str(p.get("name", ""))]["total"]
        rows.append(
            {
                "id": p.get("id"),
                "name": str(p.get("name", "")),
                "nodalLoads": len(p.get("nodal_loads") or []),
                "elementLoads": len(p.get("element_loads") or []),
                "fxKn": total[0],
                "fyKn": total[1],
                "fzKn": total[2],
            }
        )
    empty = [r["name"] for r in rows if not r["nodalLoads"] and not r["elementLoads"]]
    return result(
        summary={
            "patternCount": len(rows),
            "totalNodal": sum(r["nodalLoads"] for r in rows),
            "totalElement": sum(r["elementLoads"] for r in rows),
        },
        tables=[
            table(
                "Load patterns",
                [
                    ("id", "ID"),
                    ("name", "Pattern"),
                    ("nodalLoads", "Nodal loads"),
                    ("elementLoads", "Member loads"),
                    ("fxKn", "Total Fx", "kN"),
                    ("fyKn", "Total Fy", "kN"),
                    ("fzKn", "Total Fz", "kN"),
                ],
                rows,
            )
        ],
        notes=["Totals in global axes, Z up: a gravity load is negative."]
        + ([f"No loads in: {', '.join(empty)}."] if empty else []),
    )


def _polygon_area_mm2(points: Any) -> float:
    pts = [(float(p[0]), float(p[1])) for p in points]
    return (
        abs(
            sum(
                pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                for i in range(len(pts))
            )
        )
        / 2
    )


@feature(
    "femLoads.selfWeight",
    "Self Weight",
    part="fem",
    fields=[
        number("deadMultiplier", "Dead case self-weight multiplier", 1.0, min=0.0, max=2.0),
        number(
            "reinforcementPercent",
            "Main reinforcement (for the code's RC unit weight)",
            1.0,
            unit="%",
            min=0.0,
            max=8.0,
        ),
        checkbox("deductOverlap", "Deduct the beam-slab overlap", True),
    ],
    requires_project=True,
)
def self_weight(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Self-weight of the building model's columns, beams, walls and slabs: each element's
    volume times its material's unit weight (density × g, what the analysis applies), beside
    the code pack's nominal unit weight for the material; the beam-slab overlap deducted on
    request; patterns that add the self-weight a second time flagged."""
    from saengine.design.slab_systems import weight_thickness
    from saengine.fem import load_checks as lc
    from saengine.fem.derive import G
    from saengine.library.sections import section_properties

    bim = load_bim(ctx)
    if bim is None or not getattr(bim, "elements", None):
        raise FeatureInputError("Generate the building model (06 BIM) first.")
    _, objs = load_objects(ctx)
    _, materials = load_materials(ctx)
    mult = values["deadMultiplier"]
    gamma_rc, rc_why = lc.concrete_weight(values["reinforcementPercent"])
    pack_gamma = {
        "concrete": gamma_rc,
        "steel": lc.steel_weight(),
        "aluminium": lc.aluminium_weight(),
    }
    slab_t: dict[int, float] = {}
    for el in bim.elements:
        if el.kind == "slab" and el.type in objs:
            t = weight_thickness(objs[el.type])
            level = round(float(el.elevation))
            slab_t[level] = min(slab_t.get(level, t), t)
    rows, totals, problems, notes = [], {}, [], []
    total = model_total = 0.0
    for el in bim.elements:
        if el.kind not in ("column", "beam", "wall", "slab"):
            continue
        otype = objs.get(el.type)
        material = materials.get(getattr(otype, "material", "")) if otype else None
        if otype is None or material is None:
            problems.append(f"{el.id}: no object type or material; not counted")
            continue
        category = getattr(material.category, "value", str(material.category))
        density = material.mechanical.density if material.mechanical else None
        gamma_model = float(density) * G / 1000 if density else None
        gamma_pack = pack_gamma.get(category)
        gamma = gamma_model if gamma_model is not None else gamma_pack
        if gamma is None:
            problems.append(f"{el.id}: {material.id} has no density and the pack no unit weight")
            continue
        overlap = 0.0
        try:
            if el.kind in ("column", "beam"):
                area = section_properties(otype.profile).area / 1e6
                if el.kind == "column":
                    length = (float(el.top) - float(el.bottom)) / 1000
                else:
                    length = math.dist(el.start, el.end) / 1000
                    t = slab_t.get(round(float(el.elevation)))
                    if values["deductOverlap"] and t:
                        width = float(otype.profile.xDim) / 1000
                        overlap = width * t / 1000 * length
                volume = area * length
            elif el.kind == "wall":
                volume = (
                    float(otype.thickness)
                    / 1000
                    * math.dist(el.start, el.end)
                    / 1000
                    * (float(el.top) - float(el.bottom))
                    / 1000
                )
            else:
                volume = weight_thickness(otype) / 1000 * _polygon_area_mm2(el.boundary) / 1e6
        except (AttributeError, TypeError, ValueError):
            problems.append(f"{el.id}: its section has no dimensions; not counted")
            continue
        net = max(volume - overlap, 0.0)
        weight = gamma * net * mult
        total += weight
        model_total += gamma * volume * mult
        totals[el.kind] = totals.get(el.kind, 0.0) + weight
        rows.append(
            {
                "id": el.id,
                "kind": el.kind,
                "material": material.id,
                "gammaModel": gamma_model,
                "gammaPack": gamma_pack,
                "volumeM3": net,
                "weightKn": weight,
            }
        )
        if gamma_model is not None and gamma_pack and abs(gamma_model / gamma_pack - 1) > 0.05:
            notes.append(
                f"{material.id}: density × g = {gamma_model:.2f} kN/m³ differs from the code "
                f"pack's {gamma_pack:.2f} kN/m³ by more than 5 %"
            )
    if not rows:
        raise FeatureInputError("No column, beam, wall or slab with a section and a material.")
    settings = load_settings(ctx)
    doubled = [
        p.id
        for p in getattr(settings, "loadPatterns", [])
        if p.selfWeight and p.type in ("Dead", "SuperDead")
    ]
    if doubled:
        problems.append(
            "Self-weight counted twice: pattern(s) "
            + ", ".join(doubled)
            + " carry a self-weight multiplier and combine with D, which already has it"
        )
    notes.append(f"Code pack unit weight of reinforced concrete: {rc_why}")
    if values["deductOverlap"]:
        notes.append(
            "Overlap: the beams' width × the slab's thickness at their level is deducted here; "
            f"without it the sections weigh {model_total:.1f} kN."
        )
    return result(
        summary={
            "estimatedSelfWeightKn": total,
            "modelSelfWeightKn": model_total,
            "elements": len(rows),
            "columnsKn": totals.get("column", 0.0),
            "beamsKn": totals.get("beam", 0.0),
            "wallsKn": totals.get("wall", 0.0),
            "slabsKn": totals.get("slab", 0.0),
            "packConcreteKnM3": gamma_rc,
        },
        tables=[
            table(
                "Self-weight by element",
                [
                    ("id", "Element"),
                    ("kind", "Kind"),
                    ("material", "Material"),
                    ("gammaModel", "γ model (ρ g)", "kN/m³"),
                    ("gammaPack", "γ code pack", "kN/m³"),
                    ("volumeM3", "Volume", "m³"),
                    ("weightKn", "Weight", "kN"),
                ],
                rows,
            )
        ],
        notes=sorted(set(notes), key=notes.index),
        problems=problems,
    )


@feature(
    "femLoads.combinations",
    "Combinations",
    part="fem",
    fields=[
        select(
            "category",
            "Combination set",
            [
                ("all", "All combinations"),
                ("strength", "Strength ULS"),
                ("service", "Service SLS"),
                ("allowable", "Allowable ASD"),
            ],
            "all",
        )
    ],
    requires_project=False,
)
def combinations(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Build strength, serviceability, and allowable load combinations from the active code pack."""
    settings = load_settings(ctx)
    _, model = optional_osmodel(ctx)
    present = (
        fem_combos.model_cases(model) if model else {"D", "SD", "L", "Lr", "WX", "WY", "EX", "EY"}
    )
    with in_force(ctx.root):
        strength = fem_combos.strength_combinations(present)
        service = fem_combos.service_combinations(present)
        allowable = fem_combos.allowable_combinations(present)
        design = fem_combos.design_combinations(settings, present)
    cat = values["category"]
    rows = []
    groups = [("Strength", strength), ("Service", service), ("Allowable", allowable)]
    for lbl, grp in groups:
        if cat != "all" and cat not in lbl.lower():
            continue
        for name, factors in combination_pairs(grp):
            rows.append(
                {
                    "kind": lbl,
                    "name": str(name),
                    "factors": ", ".join(f"{v:g}{k}" for k, v in factors.items()),
                }
            )
    return result(
        summary={
            "combinationCount": len(rows),
            "designCombinations": len(design),
            "presentCases": ", ".join(sorted(present)),
        },
        tables=[
            table(
                "Load combinations",
                [("kind", "Category"), ("name", "Name"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=["Generated via saengine.structural.combinations under the active code pack."],
    )


@feature(
    "femLoads.envelopes",
    "Envelopes",
    part="fem",
    fields=[
        select(
            "component",
            "Force component",
            [
                ("M3", "Major moment M3"),
                ("V2", "Major shear V2"),
                ("P", "Axial force P"),
                ("M2", "Minor moment M2"),
                ("V3", "Minor shear V3"),
                ("T", "Torsion T"),
            ],
            "M3",
        ),
        text("memberId", "Member (blank = every member)", ""),
        text("caseCode", "Case or combination (blank = all design combinations)", ""),
    ],
    requires_project=True,
)
def envelopes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The least and greatest force of each member over the design combinations, with the
    station and the combination that give them."""
    comp = values["component"]
    found, names = force_extremes(ctx, values["caseCode"], values["memberId"], (comp,))
    unit = FORCES[comp]
    rows = [
        {
            "member": r["member"],
            "maxVal": r[f"{comp}max"],
            "maxAt": r[f"{comp}maxAt"],
            "maxCase": r[f"{comp}maxBy"],
            "minVal": r[f"{comp}min"],
            "minAt": r[f"{comp}minAt"],
            "minCase": r[f"{comp}minBy"],
        }
        for r in found
    ]
    rows.sort(key=lambda r: -max(abs(r["maxVal"]), abs(r["minVal"])))
    top = governing(next(r for r in found if r["member"] == rows[0]["member"]), comp)
    return result(
        summary={
            "component": f"{comp} [{unit}]",
            "casesEnveloped": len(names),
            "membersEnveloped": len(rows),
            "largest": top["value"],
            "governingMember": rows[0]["member"],
            "governingStationM": top["at"],
            "governingCase": top["by"],
        },
        tables=[
            table(
                f"Force envelope ({comp})",
                [
                    ("member", "Member"),
                    ("maxVal", "Max", unit),
                    ("maxAt", "Max at", "m"),
                    ("maxCase", "Max from"),
                    ("minVal", "Min", unit),
                    ("minAt", "Min at", "m"),
                    ("minCase", "Min from"),
                ],
                rows,
            )
        ],
        notes=[
            "Tension and sagging are positive. The largest force is listed first.",
            f"Read from: {names[0]}."
            if len(names) == 1
            else f"{len(names)} design combinations, with both signs of the response spectrum "
            "ones.",
            *unread_combinations(ctx, values["caseCode"]),
        ],
    )


@feature(
    "femLoads.combinationGenerator",
    "Combination Generator",
    part="fem",
    fields=[
        checkbox("includeWind", "Include wind cases (WX, WY)", True),
        checkbox("includeSeismic", "Include seismic cases (EX, EY)", True),
        checkbox("includeThermal", "Include thermal case (T)", False),
    ],
    requires_project=False,
)
def combination_generator(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate automatic strength and serviceability combinations from the code pack rules."""
    present = {"D", "SD", "L", "Lr"}
    if values["includeWind"]:
        present.update({"WX", "WY"})
    if values["includeSeismic"]:
        present.update({"EX", "EY"})
    if values["includeThermal"]:
        present.add("T")
    with in_force(ctx.root):
        strength = fem_combos.strength_combinations(present)
        service = fem_combos.service_combinations(present)
    rows = [
        {"group": "Strength", "name": n, "equation": " + ".join(f"{f:g}{c}" for c, f in d.items())}
        for n, d in combination_pairs(strength)
    ]
    rows += [
        {"group": "Service", "name": n, "equation": " + ".join(f"{f:g}{c}" for c, f in d.items())}
        for n, d in combination_pairs(service)
    ]
    return result(
        summary={
            "strengthCount": len(strength),
            "serviceCount": len(service),
            "totalGenerated": len(rows),
        },
        tables=[
            table(
                "Generated code combinations",
                [("group", "Group"), ("name", "ID"), ("equation", "Combination")],
                rows,
            )
        ],
        notes=[
            "Generated from the active code pack's combination matrix for selected active load types."
        ],
    )


@feature(
    "femLoads.areaLoads",
    "Area Loads",
    part="fem",
    fields=[
        number("lxM", "Panel short span lx", 5.0, unit="m", min=0.5),
        number("lyM", "Panel long span ly", 6.0, unit="m", min=0.5),
        number("pressureKpa", "Uniform area pressure", 4.5, unit="kPa", min=0.0),
    ],
    requires_project=False,
)
def area_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Distribute two-way shell/slab area pressure to edge beams by yield-line tributary shapes."""
    lx, ly, q = values["lxM"], values["lyM"], values["pressureKpa"]
    if ly < lx:
        lx, ly = ly, lx
    total_kn = q * lx * ly
    w_short_peak = q * lx / 2.0
    w_long_eq = q * lx / 3.0 * (3.0 - (lx / ly) ** 2) / 2.0
    w_short_eq = q * lx / 3.0
    rows = [
        {
            "edge": "Long edge (trapezoid)",
            "spanM": ly,
            "peakKnPerM": w_short_peak,
            "equivKnPerM": w_long_eq,
        },
        {
            "edge": "Short edge (triangle)",
            "spanM": lx,
            "peakKnPerM": w_short_peak,
            "equivKnPerM": w_short_eq,
        },
    ]
    return result(
        summary={
            "areaM2": lx * ly,
            "totalLoadKn": total_kn,
            "longEdgeEquivKnPerM": w_long_eq,
            "shortEdgeEquivKnPerM": w_short_eq,
        },
        tables=[
            table(
                "Two-way yield-line edge load distribution",
                [
                    ("edge", "Edge"),
                    ("spanM", "Span", "m"),
                    ("peakKnPerM", "Peak", "kN/m"),
                    ("equivKnPerM", "UDL Equiv.", "kN/m"),
                ],
                rows,
            )
        ],
        notes=[
            "45-degree yield-line tributary areas convert uniform area pressure to equivalent beam UDLs."
        ],
    )


@feature(
    "femLoads.lineLoads",
    "Line Loads",
    part="fem",
    fields=[
        number("spanM", "Member span L", 6.0, unit="m", min=0.5),
        number("wStartKnPerM", "Start intensity w1", 12.0, unit="kN/m"),
        number("wEndKnPerM", "End intensity w2", 18.0, unit="kN/m"),
    ],
    requires_project=False,
)
def line_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute resultant force, centroid, and fixed-end moments for a trapezoidal member line load."""
    L, w1, w2 = values["spanM"], values["wStartKnPerM"], values["wEndKnPerM"]
    total = 0.5 * (w1 + w2) * L
    fem_i = L**2 * (3 * w1 + 2 * w2) / 60.0
    fem_j = L**2 * (2 * w1 + 3 * w2) / 60.0
    v_i = L * (7 * w1 + 3 * w2) / 20.0
    v_j = total - v_i
    rows = [
        {"end": "i (start)", "shearKn": v_i, "fixedEndMomentKnm": fem_i},
        {"end": "j (end)", "shearKn": v_j, "fixedEndMomentKnm": -fem_j},
    ]
    return result(
        summary={"totalForceKn": total, "femIKnm": fem_i, "femJKnm": fem_j},
        tables=[
            table(
                "Trapezoidal line load fixed-end actions",
                [
                    ("end", "End"),
                    ("shearKn", "Fixed Shear", "kN"),
                    ("fixedEndMomentKnm", "Fixed Moment", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Exact Euler-Bernoulli fixed-end forces for linear distributed load from w1 to w2."],
    )


@feature(
    "femLoads.pointLoads",
    "Point Loads",
    part="fem",
    fields=[
        number("spanM", "Member span L", 6.0, unit="m", min=0.5),
        number("loadKn", "Point load P", 50.0, unit="kN"),
        number("offsetRatio", "Position ratio a/L", 0.35, min=0.01, max=0.99),
    ],
    requires_project=False,
)
def point_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute fixed-end shears, fixed-end moments, and simple-span peak moment for a point load."""
    L, P, xi = values["spanM"], values["loadKn"], values["offsetRatio"]
    a = xi * L
    b = L - a
    fem_i = P * a * b**2 / L**2
    fem_j = P * a**2 * b / L**2
    ra = P * b**2 * (3 * a + b) / L**3
    rb = P - ra
    rows = [
        {"end": "Left support (i)", "reactionKn": ra, "fixedEndMomentKnm": fem_i},
        {"end": "Right support (j)", "reactionKn": rb, "fixedEndMomentKnm": -fem_j},
    ]
    return result(
        summary={"simpleMomentKnm": P * a * b / L, "femIKnm": fem_i, "femJKnm": fem_j},
        tables=[
            table(
                "Point load fixed-end reactions",
                [
                    ("end", "Support"),
                    ("reactionKn", "Reaction", "kN"),
                    ("fixedEndMomentKnm", "FEM", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Computes exact fixed-end actions for an interior point load at a = (a/L)·L."],
    )


@feature(
    "femLoads.temperatureLoads",
    "Temperature Loads",
    part="fem",
    fields=[
        number("uniformDeltaC", "Uniform temperature change ΔT", 25.0, unit="°C"),
        number("gradientC", "Through-thickness gradient ΔTg", 10.0, unit="°C"),
        number("thicknessMm", "Slab/member depth", 200.0, unit="mm", min=50.0),
        number("eMpa", "Elastic modulus E", 25000.0, unit="MPa", min=1000.0),
        number("alphaPerC", "Thermal expansion α", 1e-5, unit="1/°C", min=1e-7),
    ],
    requires_project=False,
)
def temperature_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate restrained plate thermal axial/moment resultants and thermal load combinations."""
    with in_force(ctx.root):
        nt_n_m, mt_nm_m = thermal.plate_thermal_resultants(
            values["eMpa"] * 1e6,
            0.2,
            values["thicknessMm"] / 1000.0,
            values["alphaPerC"],
            values["uniformDeltaC"],
            values["gradientC"],
        )
        nt, mt = nt_n_m / 1000.0, mt_nm_m / 1000.0
        str_combos = thermal.strength_combinations_with_t()
    rows = [
        {"combo": name, "factors": ", ".join(f"{v:g}{k}" for k, v in fac.items())}
        for name, fac in str_combos
    ]
    return result(
        summary={
            "axialResultantKnPerM": nt,
            "momentResultantKnmPerM": mt,
            "thermalCombos": len(rows),
        },
        tables=[
            table(
                "Strength combinations with thermal action T",
                [("combo", "Combination"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=[
            "Restrained shell thermal resultants NT = E t α ΔT / (1 - ν) and MT = E t² α ΔTg / (12 (1 - ν))."
        ],
    )


@feature(
    "femLoads.movingLoads",
    "Moving Loads",
    part="fem",
    fields=[
        number("spanM", "Girder / runway span", 12.0, unit="m", min=1.0),
        number("wheelLoadKn", "Single wheel load", 65.0, unit="kN", min=0.1),
        number("wheelBaseM", "Axle / wheel spacing", 2.4, unit="m", min=0.2),
        number("wheels", "Number of wheels", 2, min=1, max=6),
    ],
    requires_project=False,
)
def moving_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute governing moving-load maximum bending moment, shear, and support reaction."""
    from saengine.fem import cranes

    span = values["spanM"]
    w = values["wheelLoadKn"]
    wb = values["wheelBaseM"]
    n_w = int(values["wheels"])
    m_max = cranes.max_moment(w, n_w, wb, span)
    v_max = cranes.max_shear(w, n_w, wb, span)
    r_max = cranes.max_reaction(w, n_w, wb, span)
    rows = [
        {"response": "Max positive bending moment", "value": m_max, "unit": "kN·m"},
        {"response": "Max end shear", "value": v_max, "unit": "kN"},
        {"response": "Max interior support reaction (2 equal spans)", "value": r_max, "unit": "kN"},
    ]
    return result(
        summary={"maxMomentKnm": m_max, "maxShearKn": v_max, "maxReactionKn": r_max},
        tables=[
            table(
                "Moving wheel train envelope",
                [("response", "Response"), ("value", "Peak Value"), ("unit", "Unit")],
                rows,
            )
        ],
        notes=["Evaluated across all wheel positions along the span using saengine.fem.cranes."],
    )


@feature(
    "femLoads.influenceLines",
    "Influence Lines",
    part="fem",
    fields=[
        number("spanM", "Beam span L", 10.0, unit="m", min=1.0),
        number("sectionRatio", "Section x/L for bending/shear", 0.5, min=0.05, max=0.95),
    ],
    requires_project=False,
)
def influence_lines(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate unit-load influence line ordinates for reaction, shear, and bending moment."""
    L = values["spanM"]
    x_sec = values["sectionRatio"] * L
    rows = []
    for i in range(11):
        xp = i * L / 10.0
        ra = 1.0 - xp / L
        m_ord = xp * (1.0 - x_sec / L) if xp <= x_sec else x_sec * (1.0 - xp / L)
        v_ord = -xp / L if xp < x_sec else (1.0 - xp / L)
        rows.append({"xM": xp, "ra": ra, "shear": v_ord, "momentM": m_ord})
    return result(
        summary={
            "spanM": L,
            "sectionXM": x_sec,
            "peakMomentOrdinateM": x_sec * (1.0 - values["sectionRatio"]),
        },
        tables=[
            table(
                f"Simply supported influence ordinates at x = {x_sec:.2f} m",
                [
                    ("xM", "Load x", "m"),
                    ("ra", "IL(RA)"),
                    ("shear", "IL(V)"),
                    ("momentM", "IL(M)", "m"),
                ],
                rows,
            )
        ],
        notes=["Müller-Breslau ordinates for a unit vertical moving load across the span."],
    )


@feature(
    "femLoads.notionalLoads",
    "Notional Loads",
    part="fem",
    fields=[
        select(
            "method",
            "Notional load method",
            [
                ("directAnalysis", "Direct Analysis (0.002 Yi)"),
                ("sway", "Sway imperfection (αh αm)"),
            ],
            "directAnalysis",
        ),
        number("gravityLoadKn", "Storey gravity load Yi", 2500.0, unit="kN", min=0.0),
        number("heightM", "Building height", 12.0, unit="m", min=3.0),
    ],
    requires_project=False,
)
def notional_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute notional horizontal stability load coefficient and storey notional force."""
    with in_force(ctx.root):
        if values["method"] == "sway":
            coeff = fem_notional.sway_coefficient(values["heightM"])
        else:
            coeff = fem_notional.coefficient(values["method"], height=values["heightM"])
    n_force = coeff * values["gravityLoadKn"]
    rows = [
        {
            "method": values["method"],
            "coefficient": coeff,
            "gravityKn": values["gravityLoadKn"],
            "notionalKn": n_force,
        }
    ]
    return result(
        summary={"coefficient": coeff, "notionalForceKn": n_force},
        tables=[
            table(
                "Notional horizontal load",
                [
                    ("method", "Method"),
                    ("coefficient", "Ni/Yi"),
                    ("gravityKn", "Yi", "kN"),
                    ("notionalKn", "Ni", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "Applied orthogonally in gravity-only and lateral load combinations per active code pack."
        ],
    )


@feature(
    "femLoads.windPressureLoads",
    "Wind Pressure Loads",
    part="fem",
    fields=[
        number("heightM", "Roof height", 15.0, unit="m", min=3.0),
        number("widthM", "Building width", 18.0, unit="m", min=2.0),
        number("depthM", "Building depth", 12.0, unit="m", min=2.0),
    ],
    requires_project=False,
)
def wind_pressure_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The design wind pressures on the walls and the roof zones of a building at the site."""
    settings = load_settings(ctx)
    vb, imp, exp = wind_site(settings)
    with in_force(ctx.root):
        qz = fem_loads.velocity_pressure(values["heightM"], vb, exp, imp)
        gf = fem_loads.gust_factor(values["heightM"], exp)
        mwfrs = fem_loads.building_mwfrs_pressures(
            values["heightM"], values["depthM"], values["widthM"], vb, exp, imp
        )
    rows = [
        {
            "zone": s["surface"],
            "fromM": s["from_m"],
            "toM": s["to_m"],
            "cp": s["Cp"],
            "suctionInsideKpa": s["pPos_kPa"],
            "pressureInsideKpa": s["pNeg_kPa"],
        }
        for s in (mwfrs or {}).get("surfaces", [])
    ]
    summary = {"qzRoofKpa": qz, "gustFactor": gf, "windSpeedMS": vb, "exposure": exp}
    if mwfrs:
        summary["internalCoefficient"] = mwfrs["GCpi"]
    return result(
        summary=summary,
        tables=[
            table(
                "Wind pressures on the surfaces",
                [
                    ("zone", "Surface"),
                    ("fromM", "From windward edge", "m"),
                    ("toM", "To", "m"),
                    ("cp", "Cp"),
                    ("suctionInsideKpa", "p with suction inside", "kPa"),
                    ("pressureInsideKpa", "p with pressure inside", "kPa"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Positive pushes on the surface, negative pulls away from it. The wall on the wind "
                "side has the pressure at roof height, its largest."
            )
        ]
        if rows
        else ["The code pack has no pressure coefficients for whole buildings."],
    )


@feature(
    "femLoads.seismicStaticLoads",
    "Seismic Static Loads",
    part="fem",
    fields=[
        number("weightKn", "Effective seismic weight W", 8000.0, unit="kN", min=10.0),
        number("heightM", "Building height H", 15.0, unit="m", min=3.0),
        number("storeys", "Number of storeys", 4, min=1, max=100),
    ],
    requires_project=False,
)
def seismic_static_loads(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute equivalent static base shear V and vertical distribution Fi by storey."""
    settings = load_settings(ctx)
    sc, z_val, r_fac, imp = seismic_site(settings)
    sys_id = str(getattr(getattr(settings, "seismic", None), "system", None) or "rcSmf")
    n_st = int(values["storeys"])
    h_st = values["heightM"] / n_st
    with in_force(ctx.root):
        t1 = fem_loads.approximate_period(values["heightM"], sys_id)
        cs = fem_loads.elf_coefficient(t1, sc, z_val, imp, r_fac)
    v_base = cs * values["weightKn"]
    k_exp = 1.0 if t1 <= 0.5 else (2.0 if t1 >= 2.5 else 1.0 + 0.5 * (t1 - 0.5))
    w_i = values["weightKn"] / n_st
    whk = [w_i * ((i + 1) * h_st) ** k_exp for i in range(n_st)]
    denom = sum(whk) or 1.0
    rows = [
        {"storey": f"Level {i + 1}", "elevM": (i + 1) * h_st, "forceKn": v_base * whk[i] / denom}
        for i in range(n_st)
    ]
    return result(
        summary={"periodS": t1, "cs": cs, "baseShearKn": v_base, "exponentK": k_exp},
        tables=[
            table(
                "Equivalent lateral force distribution",
                [("storey", "Level"), ("elevM", "Height", "m"), ("forceKn", "Fx", "kN")],
                rows,
            )
        ],
        notes=["Vertical distribution follows Fx = V · (wx hx^k) / Σ(wi hi^k)."],
    )


@feature(
    "femLoads.snowLoadCase",
    "Snow Load Case",
    part="fem",
    fields=[
        number("groundSnowKpa", "Ground snow load pg", 1.2, unit="kPa", min=0.0),
        number("exposureFactorCe", "Exposure factor Ce", 1.0, min=0.5, max=1.5),
        number("thermalFactorCt", "Thermal factor Ct", 1.0, min=0.8, max=1.3),
        number("roofAngleDeg", "Roof pitch", 10.0, unit="°", min=0.0, max=75.0),
    ],
    requires_project=False,
)
def snow_load_case(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute roof design snow load from site settings or ground snow inputs."""
    settings = load_settings(ctx)
    with in_force(ctx.root):
        proj_snow = snow_load.roof_snow(settings)
        angle = snow_load.roof_angle(settings)
    mu = (
        0.8
        if values["roofAngleDeg"] <= 30.0
        else max(0.0, 0.8 * (60.0 - values["roofAngleDeg"]) / 30.0)
    )
    pf = mu * values["exposureFactorCe"] * values["thermalFactorCt"] * values["groundSnowKpa"]
    rows = [
        {"item": "Shape coefficient μ1", "value": mu},
        {"item": "Flat/sloped roof snow pf [kPa]", "value": pf},
        {"item": "Project settings roof angle [°]", "value": angle},
        {"item": "Project snow active", "value": str(proj_snow is not None)},
    ]
    return result(
        summary={
            "roofSnowKpa": pf,
            "shapeCoeff": mu,
            "projectSnowConfigured": proj_snow is not None,
        },
        tables=[table("Snow load evaluation", [("item", "Parameter"), ("value", "Value")], rows)],
        notes=["Evaluated with roof slope factor μ1 and exposure/thermal multipliers."],
    )


_KLL_KINDS = [
    ("interiorColumn", "Interior column"),
    ("exteriorColumn", "Exterior column (no cantilever slab)"),
    ("edgeColumnCantilever", "Edge column with cantilever slab"),
    ("cornerColumnCantilever", "Corner column with cantilever slab"),
    ("interiorBeam", "Interior beam"),
    ("edgeBeam", "Edge beam (no cantilever slab)"),
    ("other", "Other (cantilever beam, two-way slab)"),
]


@feature(
    "femLoads.liveLoadReduction",
    "Live Load Reduction",
    part="fem",
    fields=[
        select("memberKind", "Member kind (KLL)", _KLL_KINDS, "interiorColumn"),
        number("tributaryAreaM2", "Tributary area AT", 36.0, unit="m²", min=0.1),
        number("floors", "Floors supported", 3, min=1, max=200),
        text("use", "Occupancy (area load use)", "office"),
        number("unreducedLiveKpa", "Unreduced live load L0 (0: the use's)", 0.0, unit="kPa", min=0),
    ],
    requires_project=False,
)
def live_load_reduction(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The reduced live load of one member by the code pack's rule (influence area KLL AT with
    its floor minimums, the area and storey factors αA / αn, the lesser of the two, or the
    floor-count shares), with the exclusions for assembly, heavy and parking uses. The design
    applies the same per-member factor to the live load cases after the analysis; the
    analysis model carries the unreduced load, so it is never reduced twice."""
    from saengine.codes import context as code_context
    from saengine.design import live_reduction as lr

    pack = code_context.current()
    if not pack.has("liveReduction"):
        raise FeatureInputError(f"Live load reduction is not covered by {pack.name}.")
    table_ = pack.table("liveReduction")
    uses = pack.table("areaLoads").uses if pack.has("areaLoads") else {}
    use = values["use"].strip()
    row = uses.get(use)
    if row is None and values["unreducedLiveKpa"] <= 0:
        raise FeatureInputError(
            f"'{use}' is not a use of the code pack's area loads: enter L0 or one of "
            + ", ".join(sorted(uses)[:12])
            + " ..."
        )
    live = values["unreducedLiveKpa"] or float(row.live)
    not_reduced = set(getattr(table_, "notReduced", []) or [])
    assembly_max = getattr(table_, "assemblyMax", None)
    scope = lr.LiveScope(
        live=live,
        assembly=(use in not_reduced and (assembly_max is None or live <= assembly_max + 1e-9))
        or (row is not None and not row.reducible),
        heavy=getattr(table_, "heavyLive", None) is not None and live > table_.heavyLive + 1e-9,
        garage=use in (getattr(table_, "twoFloorsOnly", []) or []),
        categories={str(row.category)}
        if row is not None and getattr(row, "category", None)
        else set(),
    )
    kll = lr.element_factor(values["memberKind"])
    floors = int(values["floors"])
    factor, why = lr.reduction(kll, values["tributaryAreaM2"], floors, scope)
    reduced = live * factor
    rows = [
        {"item": "L0", "value": live, "unit": "kPa"},
        {"item": "KLL", "value": kll, "unit": ""},
        {"item": "KLL AT", "value": kll * values["tributaryAreaM2"], "unit": "m²"},
        {"item": "L / L0", "value": factor, "unit": ""},
        {"item": "L", "value": reduced, "unit": "kPa"},
    ]
    return result(
        summary={
            "influenceAreaM2": kll * values["tributaryAreaM2"],
            "kll": kll,
            "reductionFactor": factor,
            "reducedLiveKpa": reduced,
            "unreducedLiveKpa": live,
            "floors": floors,
        },
        tables=[
            table(
                "Live load reduction",
                [("item", "Item"), ("value", "Value"), ("unit", "Unit")],
                rows,
            )
        ],
        notes=[
            why,
            (
                "The factor is for this member's design forces (the design applies it to the live "
                "load cases after the analysis); the analysis model keeps the full live load, so "
                "the reduction is never applied twice."
            ),
        ],
    )


@feature(
    "femLoads.storeyLoadAssign",
    "Storey Load Assign",
    part="fem",
    fields=[
        number("sdKpa", "Superimposed dead SD", 1.5, unit="kPa", min=0.0),
        number("liveKpa", "Floor live load L", 2.5, unit="kPa", min=0.0),
        number("areaM2", "Floor area without a building model", 216.0, unit="m²", min=0.0),
    ],
    requires_project=False,
)
def storey_load_assign(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The floor load of each storey: the slabs' own area, less their openings, times the
    superimposed dead and the live load entered."""
    bim = load_bim(ctx)
    areas: dict[float, float] = {}
    if bim is not None:
        level_of = {}
        for el in bim.elements:
            if el.kind == "slab":
                level_of[el.id] = round(float(el.elevation), 1)
                areas[level_of[el.id]] = (
                    areas.get(level_of[el.id], 0.0) + _polygon_area_mm2(el.boundary) / 1e6
                )
        for hole in bim.additions.slabOpenings:
            if hole.host in level_of:
                areas[level_of[hole.host]] -= float(hole.xDim) * float(hole.yDim) / 1e6
        if not areas:
            raise FeatureInputError("The building model has no slabs to load.")
    names = {round(float(s.elevation), 1): str(s.name) for s in getattr(bim, "stories", None) or []}
    if not areas:
        areas, names = {0.0: values["areaM2"]}, {0.0: "One floor"}
    rows = [
        {
            "storey": names.get(level, f"{level / 1000:g} m"),
            "areaM2": area,
            "sdKn": area * values["sdKpa"],
            "liveKn": area * values["liveKpa"],
        }
        for level, area in sorted(areas.items())
    ]
    return result(
        summary={
            "storeys": len(rows),
            "floorAreaM2": sum(r["areaM2"] for r in rows),
            "totalSdKn": sum(r["sdKn"] for r in rows),
            "totalLiveKn": sum(r["liveKn"] for r in rows),
        },
        tables=[
            table(
                "Storey floor loads",
                [
                    ("storey", "Storey"),
                    ("areaM2", "Slab area", "m²"),
                    ("sdKn", "SD", "kN"),
                    ("liveKn", "Live", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "Areas of the slabs in the building model. The loads entered here are a trial: the "
            "analysis uses those of Project Settings and the floor plan."
            if bim is not None
            else "No building model: the area entered here is used."
        ],
    )


@feature(
    "femLoads.totalLoadCheck",
    "Total Load Check",
    part="fem",
    fields=[
        text("caseCode", "Static case code", "D"),
        number("tolerancePct", "Imbalance tolerance", 1.0, unit="%", min=0.01),
    ],
    requires_project=True,
)
def total_load_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The loads applied in one static case against the sum of its support reactions."""
    out_dir, model_path = require_results(ctx)
    case = story_results.find(story_results.view(out_dir, model_path)["cases"], values["caseCode"])
    reaction = case["baseReaction"]
    if case["kind"] != "static" or not reaction:
        raise FeatureInputError(f"{case['label']} is not a static case with reactions.")
    loads = _case_loads(ctx).get(case["code"].upper())
    if loads is None:
        raise FeatureInputError(f"The analysis model has no loads for {case['label']}.")
    reactions = [reaction[k] for k in ("fxKn", "fyKn", "fzKn")]
    rows = [
        {
            "direction": axis,
            "nodalKn": loads["nodal"][i],
            "memberKn": loads["member"][i],
            "appliedKn": loads["total"][i],
            "reactionKn": reactions[i],
            "differenceKn": loads["total"][i] + reactions[i],
        }
        for i, axis in enumerate("XYZ")
    ]
    size = max(abs(v) for v in loads["total"])
    if size < 1e-3:
        raise FeatureInputError(f"{case['label']} applies no net load, so there is no balance.")
    imbalance = 100.0 * max(abs(r["differenceKn"]) for r in rows) / size
    ok = imbalance <= values["tolerancePct"]
    return result(
        summary={
            "case": case["label"],
            "rxKn": reactions[0],
            "ryKn": reactions[1],
            "rzKn": reactions[2],
            "imbalancePct": imbalance,
            "status": "OK" if ok else "Fail",
        },
        tables=[
            table(
                f"Applied loads and reactions: {case['label']}",
                [
                    ("direction", "Direction"),
                    ("nodalKn", "Joint loads", "kN"),
                    ("memberKn", "Member loads", "kN"),
                    ("appliedKn", "Applied", "kN"),
                    ("reactionKn", "Reaction", "kN"),
                    ("differenceKn", "Applied + reaction", "kN"),
                ],
                rows,
            )
        ],
        notes=["Loads and reactions act against each other: together they are zero."],
        problems=[]
        if ok
        else [
            f"The loads and the reactions differ by {imbalance:.2f} % of the load."
            + (
                f" {loads['notCounted']} member loads are on shells or unknown members and are "
                "not counted."
                if loads["notCounted"]
                else ""
            ),
        ],
    )


@feature(
    "femLoads.loadBalance",
    "Load Balance",
    part="fem",
    fields=[number("tolerancePct", "Imbalance tolerance", 1.0, unit="%", min=0.01)],
    requires_project=True,
)
def load_balance(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The loads applied in each static case against the base reactions, in X, Y and Z."""
    out_dir, model_path = require_results(ctx)
    loads = _case_loads(ctx)
    rows = []
    for case in story_results.view(out_dir, model_path)["cases"]:
        reaction, applied = case["baseReaction"], loads.get(case["code"].upper())
        if case["kind"] != "static" or not reaction or applied is None:
            continue
        total = applied["total"]
        gap = max(
            abs(a + reaction[k]) for a, k in zip(total, ("fxKn", "fyKn", "fzKn"), strict=True)
        )
        size = max(map(abs, total))
        loaded = size > 1e-3
        rows.append(
            {
                "case": case["label"],
                "appliedXKn": total[0],
                "appliedYKn": total[1],
                "appliedZKn": total[2],
                "rxKn": reaction["fxKn"],
                "ryKn": reaction["fyKn"],
                "rzKn": reaction["fzKn"],
                "imbalancePct": 100.0 * gap / size if loaded else None,
                "ok": 100.0 * gap / size <= values["tolerancePct"] if loaded else None,
            }
        )
    if not rows:
        raise FeatureInputError("No static case reactions available in 08 FEM/model.results.")
    checked = [r for r in rows if r["ok"] is not None]
    worst = max(checked, key=lambda r: r["imbalancePct"], default=None)
    return result(
        summary={
            "casesChecked": len(checked),
            "outOfBalance": sum(not r["ok"] for r in checked),
            "worstImbalancePct": worst and worst["imbalancePct"],
            "worstCase": worst and worst["case"],
            "tolerancePct": values["tolerancePct"],
        },
        tables=[
            table(
                "Applied loads and base reactions",
                [
                    ("case", "Case"),
                    ("appliedXKn", "Applied X", "kN"),
                    ("appliedYKn", "Applied Y", "kN"),
                    ("appliedZKn", "Applied Z", "kN"),
                    ("rxKn", "Rx", "kN"),
                    ("ryKn", "Ry", "kN"),
                    ("rzKn", "Rz", "kN"),
                    ("imbalancePct", "Imbalance", "%"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "The imbalance is the largest difference as a share of the case's largest load. "
                "A case without a net force (torsion only) is listed, not judged."
            )
        ],
    )


@feature(
    "femLoads.appliedLoadAudit",
    "Applied Load Audit",
    part="fem",
    fields=[],
    requires_project=True,
)
def applied_load_audit(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The loads of every pattern: their number, and the joint and member loads added up."""
    _, model = optional_osmodel(ctx)
    if model is None:
        raise FeatureInputError("Derive 08 FEM/model.osmodel first to audit applied loads.")
    totals = applied_resultants(model)
    rows, problems = [], []
    for p in model.get("load_patterns", []):
        name = str(p.get("name", ""))
        loads = totals[name]
        rows.append(
            {
                "pattern": name,
                "nodalCount": len(p.get("nodal_loads") or []),
                "elementCount": len(p.get("element_loads") or []),
                "nodalZKn": loads["nodal"][2],
                "memberZKn": loads["member"][2],
                "fxKn": loads["total"][0],
                "fyKn": loads["total"][1],
                "fzKn": loads["total"][2],
            }
        )
        if loads["notCounted"]:
            problems.append(
                f"{name}: {loads['notCounted']} loads on members the model does not have as "
                "frames; they are not in the totals."
            )
    return result(
        summary={
            "patternsAudited": len(rows),
            "patternsWithoutLoads": sum(
                1 for r in rows if not r["nodalCount"] and not r["elementCount"]
            ),
            "largestGravityKn": min((r["fzKn"] for r in rows), default=0.0),
        },
        tables=[
            table(
                "Applied load pattern audit",
                [
                    ("pattern", "Pattern"),
                    ("nodalCount", "Joint loads"),
                    ("elementCount", "Member loads"),
                    ("nodalZKn", "Joint Fz", "kN"),
                    ("memberZKn", "Member Fz", "kN"),
                    ("fxKn", "Total Fx", "kN"),
                    ("fyKn", "Total Fy", "kN"),
                    ("fzKn", "Total Fz", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Totals in global axes, Z up. A member load counts as its intensity times the length "
                "between the rigid ends."
            )
        ],
        problems=problems,
    )


@feature(
    "femLoads.loadDirectionCheck",
    "Load Direction Check",
    part="fem",
    fields=[],
    requires_project=True,
)
def load_direction_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Audit the direction of every load in the analysis model, in global axes: nodal forces as
    they are, member loads turned from the member's local axes. Gravity cases (dead, live, roof
    live, rain, snow and the user patterns of those types) must point down (−Z); wind and
    earthquake cases along their own axis (+X or +Y); the net force of each pattern is shown."""
    from saengine.fem import load_checks as lc

    _, model = optional_osmodel(ctx)
    if model is None:
        raise FeatureInputError("Derive 08 FEM/model.osmodel first to inspect load directions.")
    gravity = {"D", "SD", "L", "Lr", "S", "R"}
    lateral: dict[str, int] = {}
    for pattern in model.get("load_patterns", []):
        name = str(pattern.get("name", ""))
        if (name.startswith("LP") and name[2:].isdigit()) or name.startswith("D, stage"):
            gravity.add(name)
        elif name.startswith(("WX", "EX", "FaX")):
            lateral[name] = 0
        elif name.startswith(("WY", "EY", "FaY")):
            lateral[name] = 1
    for p in getattr(load_settings(ctx), "loadPatterns", []):
        if p.type in ("Dead", "SuperDead", "Live", "RoofLive"):
            gravity.add(p.id)
    rows = lc.audit_directions(model, gravity, lateral)
    totals = applied_resultants(model)
    meshed = []
    for r in rows:
        loads = totals[r["pattern"]]
        r["netX"], r["netY"], r["netZ"] = loads["total"]
        down = loads["up"] - loads["total"][2]
        stray = (loads["up"] + loads["side"]) / down if down > 1e-9 else math.inf
        # A slab mesh hands some joints a small upward force; it is wrong only when the stray
        # forces are a real part of the load.
        if r["kind"] == "gravity" and r["status"] == "FAIL" and stray <= lc.LEAKAGE_WARN:
            r["status"] = "PASS"
            meshed.append(f"{r['pattern']} ({100 * stray:.2f} %)")
    failed = [r for r in rows if r["status"] == "FAIL"]
    warned = [r for r in rows if r["status"] == "WARN"]
    return result(
        summary={
            "patternsChecked": len(rows),
            "anomalies": sum(r["flagged"] for r in rows),
            "failedPatterns": len(failed),
            "warnedPatterns": len(warned),
            "status": "FAIL" if failed else ("WARN" if warned else "PASS"),
        },
        tables=[
            table(
                "Load direction audit (global axes)",
                [
                    ("pattern", "Pattern"),
                    ("kind", "Kind"),
                    ("entries", "Loads"),
                    ("netX", "Net Fx", "kN"),
                    ("netY", "Net Fy", "kN"),
                    ("netZ", "Net Fz", "kN"),
                    ("worstOffAxis", "Largest off-axis share"),
                    ("flagged", "Flagged"),
                    ("first", "First flagged"),
                    ("status", "Status"),
                ],
                rows,
            )
        ],
        notes=[
            "The net force counts each member load over its loaded length.",
            (
                f"Tolerances (SAEngine practice): an off-axis share above {lc.LEAKAGE_WARN:g} warns, "
                f"above {lc.LEAKAGE_FAIL:g} fails; a gravity load pointing up fails. Patterns of "
                "other kinds (temperature, user Other) are listed, not judged."
            ),
            *(
                [
                    "Flagged joints with small upward or sideways forces come from the slab mesh; "
                    "they pass where they add up to a negligible share of the load: "
                    + ", ".join(meshed)
                    + "."
                ]
                if meshed
                else []
            ),
        ],
    )
