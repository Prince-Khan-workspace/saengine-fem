"""Pushover - Hinges tab: plastic hinge definition, backbone curves, placement, rotation checks, and reports."""

from __future__ import annotations

import math
from typing import Any

from saengine.codes.report_clauses import in_force
from saengine.features import (
    FeatureContext,
    feature,
    number,
    result,
    select,
    table,
    text,
)
from saengine.features.fem_capacity import (
    CASE,
    CASES,
    CHECK_COLUMNS,
    COMPONENT,
    MEMBER,
    STEP,
    check_summary,
    markdown,
    member_checks,
    of_member,
    passes,
    pushover_model,
    pushover_run,
    pushover_runs,
    warnings,
)
from saengine.features.fem_common import concrete_rebar_defaults, export_fem_file, format_json
from saengine.fem import hinges

MODEL_NOTE = (
    "Read from the fibre model of the pushover: a hinge is a member end with bars or steel."
)
HINGE_COLUMNS = [
    ("name", "Hinge"),
    ("member", "Member"),
    ("end", "End"),
    ("component", "Component"),
    ("section", "Section"),
    ("elementId", "Element"),
    ("lengthM", "Member length", "m"),
]


def _hinge_rows(ctx: FeatureContext, member: str = "") -> list[dict[str, Any]]:
    """The hinges of the pushover model, whether it has been run or not."""
    _, model = pushover_model(ctx)
    with in_force(ctx.root):
        found = hinges.assign(model)
    names = {int(s["id"]): s["name"] for s in model["sections"]}
    elements = {int(e["id"]): e for e in model["elements"]}
    return [
        {
            "name": h.id,
            "member": h.member,
            "end": h.end,
            "component": COMPONENT.get(h.component, h.component),
            "section": names.get(int(elements[h.element].get("section_id") or 0)),
            "elementId": h.element,
            "lengthM": h.length,
        }
        for h in of_member(found, member, lambda h: h.member)
    ]


@feature(
    "femHinges.defineHinge",
    "Define Hinge",
    part="fem",
    fields=[
        select(
            "component",
            "Component type",
            [
                ("rcBeam", "RC Beam"),
                ("rcColumn", "RC Column"),
                ("rcWall", "RC Wall"),
                ("steelBeam", "Steel Beam"),
                ("steelColumn", "Steel Column"),
            ],
            "rcBeam",
        ),
        number("myKnm", "Yield moment My", 180.0, unit="kN·m", min=1.0),
        number("thetaY", "Yield chord rotation θy", 0.005, unit="rad", min=0.0005),
        number("aPlasticRad", "Plastic rotation parameter a", 0.025, unit="rad", min=0.001),
        number("bPlasticRad", "Collapse rotation parameter b", 0.050, unit="rad", min=0.002),
        number("residualShare", "Residual strength ratio c", 0.20, min=0.0, max=1.0),
    ],
    requires_project=False,
)
def define_hinge(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Define a normalized piece-wise linear moment-rotation plastic hinge backbone."""
    my = values["myKnm"]
    rows = [
        {"point": "A (Origin)", "rotRad": 0.0, "momentKnm": 0.0},
        {"point": "B (Yield)", "rotRad": values["thetaY"], "momentKnm": my},
        {
            "point": "C (Peak/Drop)",
            "rotRad": values["thetaY"] + values["aPlasticRad"],
            "momentKnm": 1.05 * my,
        },
        {
            "point": "D (Residual)",
            "rotRad": values["thetaY"] + values["aPlasticRad"],
            "momentKnm": values["residualShare"] * my,
        },
        {
            "point": "E (Loss)",
            "rotRad": values["thetaY"] + values["bPlasticRad"],
            "momentKnm": values["residualShare"] * my,
        },
    ]
    return result(
        summary={
            "component": values["component"],
            "yieldMomentKnm": my,
            "ultimatePlasticRad": values["bPlasticRad"],
        },
        tables=[
            table(
                "Piecewise moment-rotation hinge backbone",
                [
                    ("point", "Point"),
                    ("rotRad", "Rotation", "rad"),
                    ("momentKnm", "Moment", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Standard A-B-C-D-E nonlinear backbone parameterization."],
    )


@feature(
    "femHinges.hingeTypes",
    "Hinge Types",
    part="fem",
    fields=[],
    requires_project=False,
)
def hinge_types(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the hinge component types and which of them the active code pack has rules for."""
    with in_force(ctx.root):
        tbl = hinges.table()
    ruled = tbl.components if tbl is not None else {}
    rows = [
        {"component": COMPONENT.get(c, c), "id": c, "configuredInPack": c in ruled}
        for c in hinges.COMPONENTS
    ]
    return result(
        summary={"componentTypes": len(rows), "withPackRule": len(ruled)},
        tables=[
            table(
                "Supported hinge component types",
                [("component", "Component"), ("id", "Id"), ("configuredInPack", "Pack rule")],
                rows,
            )
        ],
        notes=[
            "The code pack in force has rotation limits for the components marked."
            if ruled
            else "The code pack in force has no hinge rotation limits; it checks the strains."
        ],
    )


@feature(
    "femHinges.autoHinge",
    "Auto Hinge",
    part="fem",
    fields=[MEMBER],
    requires_project=True,
)
def auto_hinge(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the hinges the pushover follows at the frame and wall ends of its model."""
    rows = _hinge_rows(ctx, values["memberId"])
    return result(
        summary={"assignedHinges": len(rows), "members": len({r["member"] for r in rows})},
        tables=[table("Hinges of the pushover model", HINGE_COLUMNS, rows)],
        notes=[MODEL_NOTE],
    )


@feature(
    "femHinges.hingeOverrides",
    "Hinge Overrides",
    part="fem",
    fields=[
        text("memberId", "Member ID", "B1"),
        number("aOverrideRad", "Plastic rotation limit a", 0.030, unit="rad", min=0.001),
        number("ioLimitRad", "IO rotation limit", 0.005, unit="rad", min=0.0005),
        number("lsLimitRad", "LS rotation limit", 0.020, unit="rad", min=0.001),
        number("cpLimitRad", "CP rotation limit", 0.030, unit="rad", min=0.001),
    ],
    requires_project=False,
)
def hinge_overrides(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write down other hinge limits for a member, to compare by hand."""
    rows = [
        {"member": values["memberId"], "limit": "IO", "rotRad": values["ioLimitRad"]},
        {"member": values["memberId"], "limit": "LS", "rotRad": values["lsLimitRad"]},
        {"member": values["memberId"], "limit": "CP", "rotRad": values["cpLimitRad"]},
    ]
    return result(
        summary={"member": values["memberId"], "aLimitRad": values["aOverrideRad"]},
        tables=[
            table(
                f"Hinge limit overrides for {values['memberId']}",
                [("member", "Member"), ("limit", "Level"), ("rotRad", "θp Limit", "rad")],
                rows,
            )
        ],
        notes=["Not stored: the pushover checks keep the limits of the code pack."],
    )


@feature(
    "femHinges.hingeStates",
    "Hinge States",
    part="fem",
    fields=[CASE, STEP, MEMBER],
    requires_project=True,
)
def hinge_states(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The state of every member at a step of a pushover, against the limits of the code pack."""
    run = pushover_run(ctx, values)
    step = run.step_of(values["step"])
    rows = of_member(member_checks(ctx, run, step), values["memberId"])
    states: dict[str, int] = {}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    return result(
        summary={"case": run.label, "at": run.where(step), **check_summary(rows), **states},
        tables=[table(f"States at {run.where(step)}, {run.label}", CHECK_COLUMNS, rows)],
        notes=["Limits of the code pack in force. The worst member comes first."],
        problems=run.warnings,
    )


@feature(
    "femHinges.rotationDemand",
    "Rotation Demand",
    part="fem",
    fields=[
        number("chordDispMm", "End relative displacement δ", 24.0, unit="mm", min=0.0),
        number("clearLengthMm", "Shear span / half-length Lv", 3000.0, unit="mm", min=200.0),
        number("yieldRotRad", "Yield chord rotation θy", 0.004, unit="rad", min=0.0005),
    ],
    requires_project=False,
)
def rotation_demand(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute total chord rotation demand and plastic hinge rotation θp = θ - θy."""
    theta = values["chordDispMm"] / values["clearLengthMm"]
    theta_p = max(0.0, theta - values["yieldRotRad"])
    rows = [
        {
            "totalChordRad": theta,
            "yieldRad": values["yieldRotRad"],
            "plasticRotRad": theta_p,
            "yielded": theta > values["yieldRotRad"],
        }
    ]
    return result(
        summary={
            "totalChordRad": theta,
            "plasticRotRad": theta_p,
            "hasYielded": theta > values["yieldRotRad"],
        },
        tables=[
            table(
                "Chord & plastic rotation demand",
                [
                    ("totalChordRad", "θ_total", "rad"),
                    ("yieldRad", "θy", "rad"),
                    ("plasticRotRad", "θp", "rad"),
                    ("yielded", "Yielded"),
                ],
                rows,
            )
        ],
        notes=["Plastic rotation equals chord rotation exceeding first yield rotation."],
    )


@feature(
    "femHinges.acceptanceCriteria",
    "Acceptance Criteria",
    part="fem",
    fields=[
        number("plasticDemandRad", "Plastic rotation demand θp", 0.014, unit="rad", min=0.0),
        number("ioLimitRad", "IO acceptance limit", 0.005, unit="rad", min=0.0005),
        number("lsLimitRad", "LS acceptance limit", 0.015, unit="rad", min=0.001),
        number("cpLimitRad", "CP acceptance limit", 0.025, unit="rad", min=0.001),
    ],
    requires_project=False,
)
def acceptance_criteria(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check plastic hinge rotation demand against IO, LS, and CP acceptance limits."""
    dem = values["plasticDemandRad"]
    limits = {"IO": values["ioLimitRad"], "LS": values["lsLimitRad"], "CP": values["cpLimitRad"]}
    state = hinges.classify(dem, limits, ["IO", "LS", "CP"])
    rows = [
        {"level": k, "limitRad": v, "demandRad": dem, "dcr": dem / v, "ok": dem <= v}
        for k, v in limits.items()
    ]
    return result(
        summary={"demandRad": dem, "state": state, "passesLS": dem <= values["lsLimitRad"]},
        tables=[
            table(
                "Hinge acceptance check",
                [
                    ("level", "Level"),
                    ("limitRad", "Limit", "rad"),
                    ("demandRad", "Demand", "rad"),
                    ("dcr", "DCR"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=["Classified via saengine.fem.hinges.classify."],
    )


@feature(
    "femHinges.backboneCurve",
    "Backbone Curve",
    part="fem",
    fields=[
        number("myKnm", "Yield moment My", 200.0, unit="kN·m", min=1.0),
        number("aRad", "Plastic plateau a", 0.020, unit="rad", min=0.001),
        number("bRad", "Ultimate rotation b", 0.035, unit="rad", min=0.002),
        number("cRatio", "Residual ratio c", 0.20, min=0.0, max=0.8),
    ],
    requires_project=False,
)
def backbone_curve(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate normalized backbone force-deformation ordinates (M/My vs θp)."""
    rows = [
        {"segment": "B (yield)", "plasticRotRad": 0.0, "mOverMy": 1.0},
        {"segment": "C (capping)", "plasticRotRad": values["aRad"], "mOverMy": 1.05},
        {"segment": "D (drop)", "plasticRotRad": values["aRad"], "mOverMy": values["cRatio"]},
        {"segment": "E (failure)", "plasticRotRad": values["bRad"], "mOverMy": values["cRatio"]},
    ]
    return result(
        summary={
            "yieldMomentKnm": values["myKnm"],
            "cappingRotRad": values["aRad"],
            "collapseRotRad": values["bRad"],
        },
        tables=[
            table(
                "Normalized hinge backbone ordinates",
                [("segment", "Point"), ("plasticRotRad", "θp", "rad"), ("mOverMy", "M / My")],
                rows,
            )
        ],
        notes=["Monotonic backbone prior to cyclic strength/stiffness degradation."],
    )


@feature(
    "femHinges.hingeLength",
    "Hinge Length",
    part="fem",
    fields=[
        number("shearSpanMm", "Shear span Lv = M/V", 2500.0, unit="mm", min=200.0),
        number("barDiameterMm", "Longitudinal bar diameter db", 20.0, unit="mm", min=8.0),
    ],
    requires_project=False,
)
def hinge_length(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute Paulay & Priestley plastic hinge length Lp = 0.08 Lv + 0.022 fy db."""
    _, fy = concrete_rebar_defaults(ctx)
    lp = max(
        0.08 * values["shearSpanMm"] + 0.022 * fy * values["barDiameterMm"],
        0.044 * fy * values["barDiameterMm"],
    )
    rows = [
        {
            "shearSpanMm": values["shearSpanMm"],
            "fyMpa": fy,
            "dbMm": values["barDiameterMm"],
            "lpMm": lp,
        }
    ]
    return result(
        summary={"plasticHingeLengthMm": lp},
        tables=[
            table(
                "Paulay-Priestley plastic hinge length Lp",
                [
                    ("shearSpanMm", "Lv", "mm"),
                    ("fyMpa", "fy", "MPa"),
                    ("dbMm", "db", "mm"),
                    ("lpMm", "Lp", "mm"),
                ],
                rows,
            )
        ],
        notes=["Converts section plastic curvature φp into plastic rotation θp = φp · Lp."],
    )


@feature(
    "femHinges.yieldMoment",
    "Yield Moment",
    part="fem",
    fields=[
        number("bMm", "Section width b", 300.0, unit="mm", min=100.0),
        number("dMm", "Effective depth d", 440.0, unit="mm", min=100.0),
        number("asMm2", "Tension steel area As", 1256.0, unit="mm²", min=50.0),
    ],
    requires_project=False,
)
def yield_moment(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute flexural yield moment My and yield curvature φy from section geometry and rebar."""
    fc, fy = concrete_rebar_defaults(ctx)
    es = 200000.0
    ec = 4700.0 * math.sqrt(fc)
    n = es / ec
    rho = values["asMm2"] / (values["bMm"] * values["dMm"])
    k = math.sqrt((rho * n) ** 2 + 2.0 * rho * n) - rho * n
    jd = values["dMm"] * (1.0 - k / 3.0)
    my_knm = values["asMm2"] * fy * jd / 1e6
    phi_y = (fy / es) / (values["dMm"] * (1.0 - k))
    rows = [{"neutralAxisK": k, "leverArmMm": jd, "myKnm": my_knm, "phiYPerM": phi_y * 1000.0}]
    return result(
        summary={"yieldMomentKnm": my_knm, "yieldCurvaturePerM": phi_y * 1000.0},
        tables=[
            table(
                "Cracked-section yield moment & curvature",
                [
                    ("neutralAxisK", "k"),
                    ("leverArmMm", "jd", "mm"),
                    ("myKnm", "My", "kN·m"),
                    ("phiYPerM", "φy", "1/m"),
                ],
                rows,
            )
        ],
        notes=["Elastic cracked transformed-section calculation at first tension bar yield."],
    )


@feature(
    "femHinges.ultimateRotation",
    "Ultimate Rotation",
    part="fem",
    fields=[
        number("phiYieldPerM", "Yield curvature φy", 0.008, unit="1/m", min=0.0005),
        number("phiUltPerM", "Ultimate curvature φu", 0.065, unit="1/m", min=0.002),
        number("hingeLengthMm", "Plastic hinge length Lp", 400.0, unit="mm", min=50.0),
        number("shearSpanMm", "Shear span Lv", 2500.0, unit="mm", min=200.0),
    ],
    requires_project=False,
)
def ultimate_rotation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Integrate section curvature ductility into ultimate plastic and total chord rotation."""
    lp_m = values["hingeLengthMm"] / 1000.0
    lv_m = values["shearSpanMm"] / 1000.0
    theta_y = values["phiYieldPerM"] * lv_m / 3.0
    theta_p = (values["phiUltPerM"] - values["phiYieldPerM"]) * lp_m
    theta_u = theta_y + theta_p
    rows = [{"thetaYRad": theta_y, "thetaPRad": theta_p, "thetaURad": theta_u}]
    return result(
        summary={"yieldRotRad": theta_y, "plasticCapacityRad": theta_p, "ultimateRotRad": theta_u},
        tables=[
            table(
                "Ultimate chord rotation capacity",
                [
                    ("thetaYRad", "θy", "rad"),
                    ("thetaPRad", "θp,u", "rad"),
                    ("thetaURad", "θu", "rad"),
                ],
                rows,
            )
        ],
        notes=["θu = φy Lv / 3 + (φu - φy) Lp."],
    )


@feature(
    "femHinges.cyclicDegradation",
    "Cyclic Degradation",
    part="fem",
    fields=[
        number("cycles", "Number of inelastic reversals N", 4, min=1, max=30),
        number("degradationRate", "Per-cycle strength decay λc", 0.08, min=0.0, max=0.5),
        number("initialMomentKnm", "Monotonic peak moment", 220.0, unit="kN·m", min=1.0),
    ],
    requires_project=False,
)
def cyclic_degradation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate cyclic strength degradation across repeated inelastic loading reversals."""
    lam = values["degradationRate"]
    m0 = values["initialMomentKnm"]
    rows = [
        {
            "cycle": k,
            "retainedShare": (1.0 - lam) ** k,
            "degradedMomentKnm": m0 * ((1.0 - lam) ** k),
        }
        for k in range(int(values["cycles"]) + 1)
    ]
    return result(
        summary={
            "cycles": int(values["cycles"]),
            "finalRetainedPct": rows[-1]["retainedShare"] * 100.0,
            "finalMomentKnm": rows[-1]["degradedMomentKnm"],
        },
        tables=[
            table(
                "Cyclic strength degradation schedule",
                [
                    ("cycle", "Cycle"),
                    ("retainedShare", "M/M0"),
                    ("degradedMomentKnm", "Degraded M", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Exponential cyclic envelope degradation model."],
    )


@feature(
    "femHinges.hingeZones",
    "Hinge Zones",
    part="fem",
    fields=[
        number("memberLengthMm", "Clear member span/height L", 6000.0, unit="mm", min=500.0),
        number("sectionDepthMm", "Section depth h", 500.0, unit="mm", min=150.0),
    ],
    requires_project=False,
)
def hinge_zones(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Define potential plastic hinge end zones (0.5 h offset and 2 h critical length)."""
    h = values["sectionDepthMm"]
    L = values["memberLengthMm"]
    rows = [
        {"end": "Start (i)", "centreOffsetMm": 0.5 * h, "criticalZoneMm": 2.0 * h},
        {"end": "End (j)", "centreOffsetMm": L - 0.5 * h, "criticalZoneMm": 2.0 * h},
    ]
    return result(
        summary={"hingeOffsetMm": 0.5 * h, "criticalConfinementZoneMm": 2.0 * h},
        tables=[
            table(
                "Plastic hinge zone geometry",
                [
                    ("end", "End"),
                    ("centreOffsetMm", "Position", "mm"),
                    ("criticalZoneMm", "Critical Zone", "mm"),
                ],
                rows,
            )
        ],
        notes=["Plastic hinge centroids sit roughly h/2 from column/beam faces."],
    )


@feature(
    "femHinges.autoPlacement",
    "Auto Placement",
    part="fem",
    fields=[number("relativePositions", "End offset fraction", 0.05, min=0.0, max=0.2)],
    requires_project=False,
)
def auto_placement(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate standardized hinge placement coordinates at member ends (ξ and 1 - ξ)."""
    xi = values["relativePositions"]
    rows = [
        {"hinge": "Start end hinge", "xi": xi, "dof": "M3 / P-M2-M3"},
        {"hinge": "Far end hinge", "xi": 1.0 - xi, "dof": "M3 / P-M2-M3"},
    ]
    return result(
        summary={"startXi": xi, "endXi": 1.0 - xi},
        tables=[
            table(
                "Automatic hinge placement coordinates",
                [("hinge", "Location"), ("xi", "Position x/L"), ("dof", "Active DOFs")],
                rows,
            )
        ],
        notes=["Placed at both ends of frame members where seismic moments peak."],
    )


@feature(
    "femHinges.endHinges",
    "End Hinges",
    part="fem",
    fields=[
        number("depthMm", "Member depth h", 500.0, unit="mm", min=150.0),
        number("spanMm", "Clear span L", 5500.0, unit="mm", min=500.0),
    ],
    requires_project=False,
)
def end_hinges(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Verify clearance between left and right end hinge zones along a member."""
    lp_est = 0.5 * values["depthMm"]
    elastic_core = max(0.0, values["spanMm"] - 2.0 * lp_est)
    rows = [
        {
            "spanMm": values["spanMm"],
            "hingeZoneEachEndMm": lp_est,
            "elasticMidSpanMm": elastic_core,
        }
    ]
    return result(
        summary={"elasticMidSpanMm": elastic_core, "validClearance": elastic_core > 0.0},
        tables=[
            table(
                "End hinge clearance check",
                [
                    ("spanMm", "Span", "mm"),
                    ("hingeZoneEachEndMm", "Lp", "mm"),
                    ("elasticMidSpanMm", "Elastic Core", "mm"),
                ],
                rows,
            )
        ],
        notes=["Ensures member end plastic zones do not overlap in short coupling beams/columns."],
    )


@feature(
    "femHinges.hingeLabels",
    "Hinge Labels",
    part="fem",
    fields=[MEMBER],
    requires_project=True,
)
def hinge_labels(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The label of every hinge as the results name it: the member and its end."""
    rows = [{**r, "label": r["name"]} for r in _hinge_rows(ctx, values["memberId"])]
    return result(
        summary={"labelledHinges": len(rows)},
        tables=[
            table(
                "Hinge labels",
                [("label", "Label"), *HINGE_COLUMNS[1:4], ("elementId", "Element")],
                rows,
            )
        ],
        notes=[MODEL_NOTE, "End i is the start of the member, j its far end."],
    )


@feature(
    "femHinges.rotationCheck",
    "Rotation Check",
    part="fem",
    fields=[
        number("demandRad", "Measured plastic rotation", 0.012, unit="rad", min=0.0),
        number("capacityRad", "Acceptance limit", 0.020, unit="rad", min=0.001),
    ],
    requires_project=False,
)
def rotation_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare plastic rotation demand against hinge rotation acceptance capacity."""
    dcr = values["demandRad"] / values["capacityRad"]
    rows = [
        {
            "demandRad": values["demandRad"],
            "capacityRad": values["capacityRad"],
            "dcr": dcr,
            "ok": dcr <= 1.0,
        }
    ]
    return result(
        summary={"dcr": dcr, "passes": dcr <= 1.0},
        tables=[
            table(
                "Hinge rotation demand/capacity check",
                [
                    ("demandRad", "Demand", "rad"),
                    ("capacityRad", "Limit", "rad"),
                    ("dcr", "DCR"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=["Demand/capacity ratio <= 1.0 satisfies target performance level."],
    )


@feature(
    "femHinges.forceCheck",
    "Force Check",
    part="fem",
    fields=[
        number("demandShearKn", "Coexisting shear demand Vu", 160.0, unit="kN", min=0.0),
        number("shearCapacityKn", "Hinge shear capacity φVn", 210.0, unit="kN", min=1.0),
    ],
    requires_project=False,
)
def force_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check force-controlled brittle shear action at plastic hinge regions."""
    dcr = values["demandShearKn"] / values["shearCapacityKn"]
    rows = [
        {
            "demandKn": values["demandShearKn"],
            "capacityKn": values["shearCapacityKn"],
            "dcr": dcr,
            "ok": dcr <= 1.0,
        }
    ]
    return result(
        summary={"shearDcr": dcr, "passes": dcr <= 1.0},
        tables=[
            table(
                "Force-controlled shear verification at hinge",
                [
                    ("demandKn", "Vu", "kN"),
                    ("capacityKn", "φVn", "kN"),
                    ("dcr", "DCR"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            "Force-controlled actions require lower-bound capacity exceeding plastic-hinge shear demand."
        ],
    )


@feature(
    "femHinges.hingeAudit",
    "Hinge Audit",
    part="fem",
    fields=[],
    requires_project=True,
)
def hinge_audit(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Find the frame members the pushover cannot follow: without a hinge or a code pack rule."""
    _, model = pushover_model(ctx)
    found = _hinge_rows(ctx)
    frames = [e for e in model["elements"] if "BeamColumn" in e["type"]]
    members = {str(e.get("name") or e["id"]).split("#")[0] for e in frames}
    hinged = {r["member"].split("#")[0] for r in found}
    with in_force(ctx.root):
        tbl = hinges.table()
    ruled = {COMPONENT.get(c, c) for c in tbl.components} if tbl is not None else None
    missing = [
        {"member": m, "issue": "no hinge: it stays elastic"} for m in sorted(members - hinged)
    ]
    if ruled is not None:
        missing += [
            {"member": r["name"], "issue": f"no rotation limits for a {r['component']}"}
            for r in found
            if r["component"] not in ruled
        ]
    rows = [
        {"metric": "Frame elements in the pushover model", "count": len(frames)},
        {"metric": "Frame members", "count": len(members)},
        {"metric": "Members with hinges", "count": len(hinged)},
        {"metric": "Hinges", "count": len(found)},
        {"metric": "Open items", "count": len(missing)},
    ]
    return result(
        summary={
            "frameElements": len(frames),
            "frameMembers": len(members),
            "assignedHinges": len(found),
            "openItems": len(missing),
        },
        tables=[
            table("Hinge audit", [("metric", "Audit item"), ("count", "Count")], rows),
            table("Open items", [("member", "Member"), ("issue", "Issue")], missing),
        ],
        notes=[
            MODEL_NOTE,
            "The code pack in force checks strains, so no hinge rotation limits are needed."
            if ruled is None
            else "The rotation limits come from the code pack in force.",
        ],
    )


@feature(
    "femHinges.hingeRatio",
    "Hinge Ratio",
    part="fem",
    fields=[CASES, MEMBER],
    requires_project=True,
)
def hinge_ratio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The highest demand over limit of every member, over all pushovers."""
    runs = pushover_runs(ctx, values["case"])
    rows = [r for run in runs for r in member_checks(ctx, run, run.judged)]
    rows = of_member(rows, values["memberId"])
    worst: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["ok"] is None:
            continue
        kept = worst.get(r["member"])
        if kept is None or (r["ratio"] is None, r["ratio"] or 0.0) > (
            kept["ratio"] is None,
            kept["ratio"] or 0.0,
        ):
            worst[r["member"]] = r
    shown = sorted(
        worst.values(), key=lambda r: (r["ratio"] is not None, -(r["ratio"] or 0.0), r["member"])
    )
    return result(
        summary={
            **check_summary(rows),
            "passes": passes(runs, rows, every_hazard=not values["memberId"].strip()),
        },
        tables=[table("Governing demand over limit per member", CHECK_COLUMNS, shown)],
        notes=[f"{run.label}: at {run.where(run.judged)}." for run in runs],
        problems=warnings(runs),
    )


@feature(
    "femHinges.hingeReport",
    "Hinge Report",
    part="fem",
    fields=[],
    requires_project=True,
)
def hinge_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write the hinges that yielded and the member checks of every pushover to Markdown."""
    runs = pushover_runs(ctx)
    lines, rows = ["# Plastic hinges", ""], []
    for run in runs:
        checks = member_checks(ctx, run, run.judged)
        found = check_summary(checks)
        yielded = sorted(run.yielded(run.judged), key=lambda e: e.disp)
        rows.append(
            {
                "case": run.code,
                "steps": run.last,
                "at": run.where(run.judged),
                "hinges": len(run.ends),
                "yielded": len(yielded),
                **found,
                "ok": passes([run], checks),
            }
        )
        lines += [
            f"## {run.label}",
            "",
            f"At {run.where(run.judged)}: {len(yielded)} of {len(run.ends)} hinges yielded.",
            "",
            *markdown(
                [("hinge", "Hinge"), ("kind", "Component"), ("disp", "Roof at first yield", "mm")],
                [
                    {
                        "hinge": e.label,
                        "kind": COMPONENT.get(e.hinge.component, e.hinge.component),
                        "disp": float(e.disp),
                    }
                    for e in yielded
                ],
            ),
            "",
            *markdown(CHECK_COLUMNS, checks),
            "",
            *(f"- {w}" for w in run.warnings),
            "",
        ]
    path = export_fem_file(ctx, "hinge-report.md", "\n".join(lines).rstrip() + "\n")
    return result(
        summary={"casesReported": len(rows), "reportPath": str(path)},
        tables=[
            table(
                "Hinge report",
                [
                    ("case", "Case"),
                    ("steps", "Steps"),
                    ("at", "Checked at"),
                    ("hinges", "Hinges"),
                    ("yielded", "Yielded"),
                    ("failed", "Over the limit"),
                    ("notCovered", "Not covered by the limits"),
                    ("worstRatio", "Worst demand/limit"),
                    ("worstMember", "Worst member"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[f"Report written to {path}"],
        problems=warnings(runs),
    )


@feature(
    "femHinges.hingePlot",
    "Hinge Plot",
    part="fem",
    fields=[
        number("myKnm", "Yield moment My", 180.0, unit="kN·m", min=1.0),
        number("thetaY", "Yield rotation θy", 0.005, unit="rad", min=0.0005),
        number("aRad", "Plastic plateau a", 0.020, unit="rad", min=0.001),
    ],
    requires_project=False,
)
def hinge_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate moment-rotation backbone curve coordinates for plotting."""
    ty, a, my = values["thetaY"], values["aRad"], values["myKnm"]
    rows = [
        {"thetaRad": 0.0, "momentKnm": 0.0},
        {"thetaRad": ty, "momentKnm": my},
        {"thetaRad": ty + a, "momentKnm": 1.05 * my},
        {"thetaRad": ty + a, "momentKnm": 0.2 * my},
        {"thetaRad": ty + 1.5 * a, "momentKnm": 0.2 * my},
    ]
    return result(
        summary={"points": len(rows), "myKnm": my},
        tables=[
            table(
                "Hinge M-θ plot series",
                [("thetaRad", "θ", "rad"), ("momentKnm", "M", "kN·m")],
                rows,
            )
        ],
        notes=["Plot points span elastic, strain-hardening, drop, and residual branches."],
    )


@feature(
    "femHinges.exportHingeData",
    "Export Hinge Data",
    part="fem",
    fields=[text("filename", "JSON filename", "hinge-definitions.json")],
    requires_project=True,
)
def export_hinge_data(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the hinges of the pushover model to JSON inside 08 FEM/exports/."""
    rows = _hinge_rows(ctx)
    path = export_fem_file(
        ctx, values["filename"].strip() or "hinge-definitions.json", format_json(rows)
    )
    return result(
        summary={"hingesExported": len(rows), "exportPath": str(path)},
        tables=[table("Exported hinge definitions", HINGE_COLUMNS, rows)],
        notes=[f"Hinge data exported to {path}"],
    )


@feature(
    "femHinges.hingeLegend",
    "Hinge Legend",
    part="fem",
    fields=[],
    requires_project=False,
)
def hinge_legend(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Return standard colour legend mapping hinge deformation states (B, IO, LS, CP, C, E)."""
    rows = [
        {
            "state": "B (First Yield)",
            "colourHex": "#22C55E",
            "meaning": "Onset of reinforcement/steel yielding",
        },
        {
            "state": "IO (Immediate Occupancy)",
            "colourHex": "#3B82F6",
            "meaning": "Minor hairline cracking/yielding; repairable",
        },
        {
            "state": "LS (Life Safety)",
            "colourHex": "#F59E0B",
            "meaning": "Significant inelasticity with margin before collapse",
        },
        {
            "state": "CP (Collapse Prevention)",
            "colourHex": "#EF4444",
            "meaning": "Near-ultimate plastic rotation limit",
        },
        {
            "state": "C-E (Strength Loss)",
            "colourHex": "#7F1D1D",
            "meaning": "Degrading residual capacity branch",
        },
    ]
    return result(
        summary={"states": len(rows)},
        tables=[
            table(
                "Plastic hinge state colour legend",
                [("state", "State"), ("colourHex", "Colour"), ("meaning", "Engineering Meaning")],
                rows,
            )
        ],
        notes=["Standard colour progression used across 3D pushover state visualizations."],
    )
