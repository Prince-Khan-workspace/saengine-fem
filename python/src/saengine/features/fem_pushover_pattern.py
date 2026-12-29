"""Pushover - Lateral Pattern tab: uniform, triangular, modal, custom, adaptive, and vector export patterns."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from saengine.codes.report_clauses import in_force
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    number,
    result,
    table,
    text,
)
from saengine.features.fem_capacity import CASE, G, pushover_model, site_spectrum
from saengine.features.fem_common import (
    elastic_spectrum,
    export_fem_file,
    load_bim,
    load_settings,
    optional_osmodel,
    parse_numbers,
    seismic_site,
)
from saengine.fem import story_response

_ASSUMED = "No building model is open: storeys of 3.2 m are assumed."
_PATTERNS = {"M": "First mode", "E": "Static earthquake", "U": "Uniform"}


def _level_heights(ctx: FeatureContext, n_fallback: int = 4) -> list[tuple[str, float]]:
    bim = load_bim(ctx)
    if bim and getattr(bim, "stories", None):
        pts = [
            (str(s.name), float(s.elevation) / 1000.0)
            for s in bim.stories
            if float(s.elevation) > 0
        ]
        if pts:
            return pts
    return [(f"Level {i + 1}", 3.2 * (i + 1)) for i in range(n_fallback)]


def _height_notes(ctx: FeatureContext) -> list[str]:
    bim = load_bim(ctx)
    return [] if bim and getattr(bim, "stories", None) else [_ASSUMED]


def _per_floor(model: dict[str, Any], path: Any, values: dict[int, float]) -> list[dict[str, Any]]:
    """The sums of ``values`` (by node) at the floors of the model, bottom up; a node between
    two floors goes to the nearer one, and what is at the base is left out: it does not move."""
    levels = story_response.storey_levels(model, path)
    if len(levels) < 2:
        raise FeatureInputError("The analysis model has no floors above its base.")
    height = {int(n["id"]): float(n["coords"][2]) for n in model["nodes"]}
    sums = [0.0] * len(levels)
    for node, value in values.items():
        sums[int(np.argmin([abs(lv["z"] - height[node]) for lv in levels]))] += value
    return [
        {"level": lv["name"], "elevM": lv["z"], "value": s}
        for lv, s in zip(levels[1:], sums[1:], strict=True)
    ]


def _floor_weights(ctx: FeatureContext) -> list[dict[str, Any]] | None:
    """The seismic weight of every floor [kN] of the analysis model; None without masses."""
    path, model = optional_osmodel(ctx)
    if path is None or model is None:
        return None
    masses = {int(n["id"]): float((n.get("mass") or [0.0])[0]) for n in model["nodes"]}
    rows = _per_floor(model, path, {k: m * G / 1e3 for k, m in masses.items() if m})
    return rows if sum(r["value"] for r in rows) > 0 else None


def _model_pattern(ctx: FeatureContext, wanted: str = "") -> dict[str, Any]:
    """The lateral load pattern of a pushover of the model: its case, kind, and per floor the
    force [kN] and the weight [kN] along the push."""
    path, model = pushover_model(ctx)
    pushes = [a for a in model["analyses"] if a["type"] == "Pushover"]
    name = wanted.strip().lower()
    if name:
        known = ", ".join(a["name"].split(":")[0] for a in pushes)
        pushes = [
            a
            for a in pushes
            if name
            in (
                a["name"].lower(),
                a["name"].split(":")[0].strip().lower(),
                "xyz"[int(a["control_dof"]) - 1],
            )
        ]
        if not pushes:
            raise FeatureInputError(
                f"No pushover is called '{wanted.strip()}'. There are: {known or 'none'}."
            )
    if not pushes:
        raise FeatureInputError("The model has no pushover.")
    analysis = pushes[0]
    axis = int(analysis["control_dof"]) - 1
    patterns = {p["id"]: p for p in model["load_patterns"]}
    used = [patterns[i] for i in analysis["pattern_ids"]]
    forces: dict[int, float] = {}
    for pattern in used:
        for load in pattern["nodal_loads"]:
            node = int(load["node_id"])
            forces[node] = forces.get(node, 0.0) + float(load["forces"][axis]) / 1e3
    masses = {int(n["id"]): float((n.get("mass") or [0.0] * 6)[axis]) for n in model["nodes"]}
    weights = _per_floor(model, path, {k: m * G / 1e3 for k, m in masses.items() if m})
    rows = [
        {"level": f["level"], "elevM": f["elevM"], "forceKn": f["value"], "weightKn": w["value"]}
        for f, w in zip(_per_floor(model, path, forces), weights, strict=True)
    ]
    total = sum(r["forceKn"] for r in rows)
    if not total:
        raise FeatureInputError(f"The load pattern of {analysis['name']} has no forces.")
    for r in rows:
        r["share"] = r["forceKn"] / total
    return {
        "case": analysis["name"],
        "kind": _PATTERNS.get(used[0]["name"][:1], used[0]["name"]) if len(used) == 1 else "",
        "rows": rows,
    }


def _has_pushover(ctx: FeatureContext) -> bool:
    try:
        pushover_model(ctx)
    except FeatureInputError:
        return False
    return True


@feature(
    "femPushoverPattern.uniformPattern",
    "Uniform Pattern",
    part="fem",
    fields=[
        number("baseShearKn", "Reference total base shear", 500.0, unit="kN", min=1.0),
        number("storeys", "Storeys", 4, min=1, max=60),
    ],
    requires_project=False,
)
def uniform_pattern(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Distribute lateral pushover forces in proportion to the mass of each floor."""
    floors = _floor_weights(ctx)
    if floors:
        total = sum(r["value"] for r in floors)
        rows = [
            {"level": r["level"], "elevM": r["elevM"], "weightShare": r["value"] / total}
            for r in floors
        ]
        notes = ["The same acceleration at every floor, with the floor masses of the model."]
    else:
        levels = _level_heights(ctx, int(values["storeys"]))
        rows = [{"level": nm, "elevM": z, "weightShare": 1.0 / len(levels)} for nm, z in levels]
        notes = [*_height_notes(ctx), "Without an analysis model every floor has the same mass."]
    for r in rows:
        r["forceKn"] = values["baseShearKn"] * r["weightShare"]
    most, least = (pick(rows, key=lambda r: r["forceKn"]) for pick in (max, min))
    if most["forceKn"] - least["forceKn"] <= 1e-6 * most["forceKn"]:
        forces = {"forcePerFloorKn": most["forceKn"]}
    else:  # floors of other masses take other forces: no single value per floor
        forces = {"largestForceKn": most["forceKn"], "at": most["level"]}
    return result(
        summary={"levels": len(rows), **forces},
        tables=[
            table(
                "Uniform lateral load pattern",
                [
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("weightShare", "Weight share"),
                    ("forceKn", "Fx", "kN"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femPushoverPattern.triangularPattern",
    "Triangular Pattern",
    part="fem",
    fields=[
        number("baseShearKn", "Reference base shear", 500.0, unit="kN", min=1.0),
        number("storeys", "Storeys", 4, min=1, max=60),
    ],
    requires_project=False,
)
def triangular_pattern(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Distribute lateral pushover forces linearly with floor height above base."""
    levels = _level_heights(ctx, int(values["storeys"]))
    denom = sum(z for _, z in levels) or 1.0
    rows = [
        {"level": nm, "elevM": z, "share": z / denom, "forceKn": values["baseShearKn"] * z / denom}
        for nm, z in levels
    ]
    return result(
        summary={"levels": len(rows), "roofForceKn": rows[-1]["forceKn"]},
        tables=[
            table(
                "Inverted-triangular pushover pattern",
                [
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("share", "Share"),
                    ("forceKn", "Fx", "kN"),
                ],
                rows,
            )
        ],
        notes=[*_height_notes(ctx), "Force in proportion to height; floors of equal mass."],
    )


@feature(
    "femPushoverPattern.firstModePattern",
    "First Mode Pattern",
    part="fem",
    fields=[
        number("baseShearKn", "Reference base shear", 500.0, unit="kN", min=1.0),
        number("storeys", "Storeys", 4, min=1, max=60),
        CASE,
    ],
    requires_project=False,
)
def first_mode_pattern(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Distribute lateral pushover load in proportion to first-mode shape m·φ1."""
    shear = values["baseShearKn"]
    pushed = _model_pattern(ctx, values["case"]) if _has_pushover(ctx) else None
    if pushed is not None and pushed["kind"] == "First mode":
        shape = [r["forceKn"] / r["weightKn"] if r["weightKn"] else 0.0 for r in pushed["rows"]]
        rows = [
            {
                "level": r["level"],
                "elevM": r["elevM"],
                "phi1": s / shape[-1] if shape[-1] else None,
                "forceKn": shear * r["share"],
            }
            for r, s in zip(pushed["rows"], shape, strict=True)
        ]
        notes = [f"The first mode the model is pushed with in {pushed['case']}."]
    else:
        levels = _level_heights(ctx, int(values["storeys"]))
        h_top = max(z for _, z in levels) or 1.0
        phis = [math.sin(0.5 * math.pi * z / h_top) for _, z in levels]
        denom = sum(phis) or 1.0
        rows = [
            {"level": nm, "elevM": z, "phi1": p, "forceKn": shear * p / denom}
            for (nm, z), p in zip(levels, phis, strict=True)
        ]
        notes = [
            *_height_notes(ctx),
            (
                "An assumed quarter-sine shape, φ1(z) = sin(πz/2H), with floors of equal mass: the "
                "project has no pushover with a first-mode pattern to read."
            ),
        ]
    return result(
        summary={"levels": len(rows), "roofForceKn": rows[-1]["forceKn"]},
        tables=[
            table(
                "First-mode shape pushover pattern",
                [
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("phi1", "φ1"),
                    ("forceKn", "Fx", "kN"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femPushoverPattern.customPattern",
    "Custom Pattern",
    part="fem",
    fields=[
        text("weights", "Floor force weights (bottom to top)", "1, 2, 3, 4"),
        number("baseShearKn", "Total base shear", 500.0, unit="kN", min=1.0),
    ],
    requires_project=False,
)
def custom_pattern(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Normalize a user-defined storey force pattern vector to the target base shear."""
    ws = parse_numbers(values["weights"], "Pattern weights")
    tot = sum(ws) or 1.0
    rows = [
        {
            "storey": f"Level {i + 1}",
            "rawWeight": w,
            "normShare": w / tot,
            "forceKn": values["baseShearKn"] * w / tot,
        }
        for i, w in enumerate(ws)
    ]
    return result(
        summary={"levels": len(rows), "totalForceKn": sum(r["forceKn"] for r in rows)},
        tables=[
            table(
                "Custom normalized pushover pattern",
                [
                    ("storey", "Level"),
                    ("rawWeight", "Weight"),
                    ("normShare", "Share"),
                    ("forceKn", "Fx", "kN"),
                ],
                rows,
            )
        ],
        notes=["User weights normalized so Σ Fx = V_base."],
    )


@feature(
    "femPushoverPattern.storyForce",
    "Story Force",
    part="fem",
    fields=[
        number("storeyMassTonnes", "Floor mass mi", 150.0, unit="t", min=1.0),
        number("modeOrdinate", "Mode shape ordinate φi", 0.75, min=0.0, max=1.5),
        number("accelG", "Spectral acceleration", 0.30, unit="g", min=0.01),
    ],
    requires_project=False,
)
def story_force(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute modal lateral storey force Fi = mi · φi · Sa."""
    f_kn = values["storeyMassTonnes"] * 9.80665 * values["modeOrdinate"] * values["accelG"]
    rows = [
        {
            "massT": values["storeyMassTonnes"],
            "phi": values["modeOrdinate"],
            "saG": values["accelG"],
            "forceKn": f_kn,
        }
    ]
    return result(
        summary={"storeyForceKn": f_kn},
        tables=[
            table(
                "Modal storey force",
                [
                    ("massT", "Mass", "t"),
                    ("phi", "φi"),
                    ("saG", "Sa", "g"),
                    ("forceKn", "Fi", "kN"),
                ],
                rows,
            )
        ],
        notes=["Fi = m_i · φ_i · Sa · g."],
    )


@feature(
    "femPushoverPattern.massFactor",
    "Mass Factor",
    part="fem",
    fields=[
        text("massesTonnes", "Storey masses [t] (bottom to top)", "180, 180, 175, 140"),
        text("heightsM", "Storey heights [m]", "3.2, 6.4, 9.6, 12.8"),
    ],
    requires_project=False,
)
def mass_factor(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Weight lateral pushover vector by storey seismic mass × elevation."""
    ms = parse_numbers(values["massesTonnes"], "Masses")
    hs = parse_numbers(values["heightsM"], "Heights")
    n = min(len(ms), len(hs))
    mh = [ms[i] * hs[i] for i in range(n)]
    tot = sum(mh) or 1.0
    rows = [
        {"level": f"Level {i + 1}", "massT": ms[i], "elevM": hs[i], "factor": mh[i] / tot}
        for i in range(n)
    ]
    return result(
        summary={"levels": n, "totalMassTonnes": sum(ms[:n])},
        tables=[
            table(
                "Mass-weighted pushover factors",
                [
                    ("level", "Level"),
                    ("massT", "Mass", "t"),
                    ("elevM", "z", "m"),
                    ("factor", "Factor"),
                ],
                rows,
            )
        ],
        notes=["Distributes lateral load proportional to m_i · h_i."],
    )


@feature(
    "femPushoverPattern.heightExponent",
    "Height Exponent",
    part="fem",
    fields=[
        number("periodS", "Fundamental period T1", 0.9, unit="s", min=0.05),
        number("storeys", "Storeys", 5, min=1, max=60),
    ],
    requires_project=False,
)
def height_exponent(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute height distribution exponent k(T1) and resulting normalized lateral profile."""
    t = values["periodS"]
    k = 1.0 if t <= 0.5 else (2.0 if t >= 2.5 else 1.0 + 0.5 * (t - 0.5))
    levels = _level_heights(ctx, int(values["storeys"]))
    whk = [z**k for _, z in levels]
    tot = sum(whk) or 1.0
    rows = [
        {"level": nm, "elevM": z, "share": w / tot} for (nm, z), w in zip(levels, whk, strict=True)
    ]
    return result(
        summary={"periodS": t, "exponentK": k},
        tables=[
            table(
                f"Height-exponent distribution (k = {k:.2f})",
                [("level", "Level"), ("elevM", "Elev", "m"), ("share", "Share")],
                rows,
            )
        ],
        notes=["k varies linearly from 1.0 at T<=0.5 s to 2.0 at T>=2.5 s for higher-mode whip."],
    )


@feature(
    "femPushoverPattern.patternScale",
    "Pattern Scale",
    part="fem",
    fields=[
        number("referenceBaseShearKn", "Reference base shear Vref", 1000.0, unit="kN", min=1.0),
        text("rawVector", "Unscaled floor forces [kN]", "50, 100, 150, 200"),
    ],
    requires_project=False,
)
def pattern_scale(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Scale any lateral force vector uniformly to match a target reference base shear."""
    vec = parse_numbers(values["rawVector"], "Force vector")
    tot = sum(vec) or 1.0
    sf = values["referenceBaseShearKn"] / tot
    rows = [{"level": f"Level {i + 1}", "rawKn": v, "scaledKn": v * sf} for i, v in enumerate(vec)]
    return result(
        summary={"scaleFactor": sf, "scaledTotalKn": sum(r["scaledKn"] for r in rows)},
        tables=[
            table(
                "Scaled pushover load vector",
                [("level", "Level"), ("rawKn", "Raw", "kN"), ("scaledKn", "Scaled", "kN")],
                rows,
            )
        ],
        notes=["Applies uniform multiplier Vref / ΣFi to the lateral pattern."],
    )


@feature(
    "femPushoverPattern.stepSize",
    "Step Size",
    part="fem",
    fields=[
        number("targetRoofDispMm", "Target roof displacement", 240.0, unit="mm", min=5.0),
        number("stepIncrementMm", "Step increment Δu", 4.0, unit="mm", min=0.2),
    ],
    requires_project=False,
)
def step_size(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Calculate total displacement-control steps and drift resolution per step."""
    steps = math.ceil(values["targetRoofDispMm"] / values["stepIncrementMm"])
    rows = [
        {
            "targetDispMm": values["targetRoofDispMm"],
            "incrementMm": values["stepIncrementMm"],
            "steps": steps,
        }
    ]
    return result(
        summary={"steps": steps, "incrementMm": values["stepIncrementMm"]},
        tables=[
            table(
                "Pushover increment sizing",
                [
                    ("targetDispMm", "Target", "mm"),
                    ("incrementMm", "Δu", "mm"),
                    ("steps", "Total Steps"),
                ],
                rows,
            )
        ],
        notes=["Smaller increments resolve initial concrete cracking and yield knees cleanly."],
    )


@feature(
    "femPushoverPattern.maxSteps",
    "Max Steps",
    part="fem",
    fields=[
        number("maxSteps", "Maximum solver steps", 250, min=10, max=5000),
        number("stepMm", "Displacement step", 2.0, unit="mm", min=0.1),
    ],
    requires_project=False,
)
def max_steps(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute maximum travelable roof displacement within the step budget."""
    max_disp = int(values["maxSteps"]) * values["stepMm"]
    rows = [
        {"maxSteps": int(values["maxSteps"]), "stepMm": values["stepMm"], "maxTravelMm": max_disp}
    ]
    return result(
        summary={"maxSteps": int(values["maxSteps"]), "maxTravelMm": max_disp},
        tables=[
            table(
                "Maximum pushover step envelope",
                [
                    ("maxSteps", "Max Steps"),
                    ("stepMm", "Δu", "mm"),
                    ("maxTravelMm", "Max Travel", "mm"),
                ],
                rows,
            )
        ],
        notes=["Run terminates cleanly when step limit or target drift is reached."],
    )


@feature(
    "femPushoverPattern.monitorNode",
    "Monitor Node",
    part="fem",
    fields=[],
    requires_project=True,
)
def monitor_node(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The node every pushover is controlled at, and the other nodes of the roof."""
    pushes: list[dict[str, Any]] = []
    if _has_pushover(ctx):
        _, model = pushover_model(ctx)
        pushes = [a for a in model["analyses"] if a["type"] == "Pushover"]
        notes = ["The control node is the one whose displacement the capacity curve shows."]
    else:
        _, found = optional_osmodel(ctx)
        if found is None:
            raise FeatureInputError("Derive the analysis model first (08 FEM/model.osmodel).")
        model = found
        notes = ["The project has no pushover model yet: these are the nodes of the roof."]
    nodes = {int(n["id"]): n["coords"] for n in model["nodes"]}
    z_max = max(float(c[2]) for c in nodes.values())
    controlled = {
        int(a["control_node"]): ", ".join(
            b["name"].split(":")[0] for b in pushes if b["control_node"] == a["control_node"]
        )
        for a in pushes
    }
    rows = [
        {"nodeId": i, "xM": c[0], "yM": c[1], "zM": c[2], "controls": controlled.get(i, "")}
        for i, c in nodes.items()
        if i in controlled or abs(float(c[2]) - z_max) < 0.05
    ]
    rows.sort(key=lambda r: (not r["controls"], r["nodeId"]))
    return result(
        summary={
            "roofElevationM": z_max,
            "controlNode": ", ".join(str(i) for i in controlled) or None,
            "roofNodes": len(rows),
        },
        tables=[
            table(
                "Control node and roof nodes",
                [
                    ("nodeId", "Node"),
                    ("controls", "Controls"),
                    ("xM", "X", "m"),
                    ("yM", "Y", "m"),
                    ("zM", "Z", "m"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femPushoverPattern.stopCriteria",
    "Stop Criteria",
    part="fem",
    fields=[
        number("buildingHeightM", "Building height H", 12.0, unit="m", min=3.0),
        number("maxDriftRatio", "Stop drift limit", 0.05, min=0.01, max=0.15),
        number("minShearShare", "Strength drop stop share", 0.80, min=0.2, max=0.98),
    ],
    requires_project=False,
)
def stop_criteria(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Define displacement and post-peak strength drop stopping criteria for pushover runs."""
    stop_mm = values["buildingHeightM"] * values["maxDriftRatio"] * 1000.0
    rows = [
        {
            "criterion": "Max roof drift",
            "limit": f"{values['maxDriftRatio'] * 100:.1f}% ({stop_mm:.1f} mm)",
        },
        {
            "criterion": "Post-peak strength drop",
            "limit": f"V < {values['minShearShare']:.2f} V_peak",
        },
    ]
    return result(
        summary={"stopRoofDispMm": stop_mm, "minShearRetention": values["minShearShare"]},
        tables=[
            table(
                "Pushover termination criteria",
                [("criterion", "Criterion"), ("limit", "Threshold")],
                rows,
            )
        ],
        notes=["Prevents unnecessary integration after global collapse mechanism formation."],
    )


@feature(
    "femPushoverPattern.adaptiveDistribution",
    "Adaptive Distribution",
    part="fem",
    fields=[text("stiffnesses", "Storey secant stiffnesses [kN/m]", "120000, 95000, 80000, 60000")],
    requires_project=False,
)
def adaptive_distribution(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Recompute instantaneous adaptive lateral load distribution from degraded storey stiffness."""
    ks = parse_numbers(values["stiffnesses"], "Storey stiffnesses")
    # Approximate deflected profile from cumulative inverse stiffness
    drifts = [1.0 / max(k, 1.0) for k in ks]
    phis = np.cumsum(drifts)
    phis = phis / phis[-1]
    shares = phis / np.sum(phis)
    rows = [
        {
            "storey": f"Level {i + 1}",
            "stiffnessKnM": ks[i],
            "phiAdaptive": float(phis[i]),
            "loadShare": float(shares[i]),
        }
        for i in range(len(ks))
    ]
    return result(
        summary={"storeys": len(rows), "roofLoadShare": float(shares[-1])},
        tables=[
            table(
                "Adaptive displacement-based pushover distribution",
                [
                    ("storey", "Storey"),
                    ("stiffnessKnM", "K_sec", "kN/m"),
                    ("phiAdaptive", "φ_inst"),
                    ("loadShare", "Share"),
                ],
                rows,
            )
        ],
        notes=[
            "Updates load vector as soft storeys yield and shift the instantaneous deflection shape."
        ],
    )


@feature(
    "femPushoverPattern.instantaneousVector",
    "Instantaneous Vector",
    part="fem",
    fields=[
        text("displacementsMm", "Current floor displacements [mm]", "8, 22, 38, 52"),
        number("totalShearKn", "Current base shear", 420.0, unit="kN", min=1.0),
    ],
    requires_project=False,
)
def instantaneous_vector(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Calculate instantaneous proportional lateral force vector from current floor displacements."""
    ds = parse_numbers(values["displacementsMm"], "Displacements")
    tot = sum(abs(d) for d in ds) or 1.0
    rows = [
        {"level": f"Level {i + 1}", "dispMm": d, "forceKn": values["totalShearKn"] * abs(d) / tot}
        for i, d in enumerate(ds)
    ]
    return result(
        summary={"levels": len(rows), "totalShearKn": values["totalShearKn"]},
        tables=[
            table(
                "Instantaneous adaptive load vector",
                [("level", "Level"), ("dispMm", "Δ_i", "mm"), ("forceKn", "F_i", "kN")],
                rows,
            )
        ],
        notes=["F_i proportional to m_i · Δ_i at the active pushover increment."],
    )


@feature(
    "femPushoverPattern.updateSpectrum",
    "Update Spectrum",
    part="fem",
    fields=[
        number("initialPeriodS", "Elastic period T0", 0.65, unit="s", min=0.05),
        number("stiffnessRatio", "Secant stiffness ratio Ke/K0", 0.45, min=0.05, max=1.0),
    ],
    requires_project=False,
)
def update_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The longer period of a softened structure and the spectral acceleration there."""
    te = values["initialPeriodS"] / math.sqrt(values["stiffnessRatio"])
    with in_force(ctx.root):
        if ctx.root is not None:
            sa, _, _ = site_spectrum(ctx)
            source = "The site's spectrum the target displacement is read from, not reduced."
        else:
            sc, zone, _, _ = seismic_site(load_settings(ctx))

            def sa(t: float) -> float:
                return elastic_spectrum(t, sc, zone)

            source = f"No project is open: zone coefficient {zone:g} and site class {sc}."
        sa0, sae = sa(values["initialPeriodS"]), sa(te)
    rows = [
        {"state": "Initial elastic", "periodS": values["initialPeriodS"], "saG": sa0},
        {"state": "Degraded secant", "periodS": te, "saG": sae},
    ]
    return result(
        summary={
            "initialPeriodS": values["initialPeriodS"],
            "elongatedPeriodS": te,
            "updatedSaG": sae,
        },
        tables=[
            table(
                "Period elongation & spectrum update",
                [("state", "State"), ("periodS", "Period", "s"), ("saG", "Sa", "g")],
                rows,
            )
        ],
        notes=["Te = T0 / √(Ke/K0).", source],
    )


@feature(
    "femPushoverPattern.inelasticDisplacement",
    "Inelastic Displacement",
    part="fem",
    fields=[
        number("elasticDispMm", "Elastic spectral displacement Sd,el", 65.0, unit="mm", min=0.1),
        number("c1", "Inelastic ratio C1", 1.15, min=0.5, max=2.5),
        number("c2", "Pinching factor C2", 1.05, min=0.8, max=2.0),
    ],
    requires_project=False,
)
def inelastic_displacement(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute inelastic roof displacement demand Δ_inel = C1 · C2 · Δ_el across increments."""
    d_in = values["c1"] * values["c2"] * values["elasticDispMm"]
    rows = [
        {
            "elasticDispMm": values["elasticDispMm"],
            "c1": values["c1"],
            "c2": values["c2"],
            "inelasticDispMm": d_in,
        }
    ]
    return result(
        summary={"inelasticDispMm": d_in, "amplification": values["c1"] * values["c2"]},
        tables=[
            table(
                "Inelastic displacement demand",
                [
                    ("elasticDispMm", "Δ_el", "mm"),
                    ("c1", "C1"),
                    ("c2", "C2"),
                    ("inelasticDispMm", "Δ_inel", "mm"),
                ],
                rows,
            )
        ],
        notes=["Short-period structures experience C1 > 1 inelastic displacement amplification."],
    )


@feature(
    "femPushoverPattern.srssCombination",
    "SRSS Combination",
    part="fem",
    fields=[
        text("mode1ForcesKn", "Mode 1 storey forces [kN]", "60, 120, 180, 240"),
        text("mode2ForcesKn", "Mode 2 storey forces [kN]", "-50, -30, 40, 80"),
    ],
    requires_project=False,
)
def srss_combination(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Combine multi-mode lateral pushover force vectors using SRSS."""
    f1 = parse_numbers(values["mode1ForcesKn"], "Mode 1 forces")
    f2 = parse_numbers(values["mode2ForcesKn"], "Mode 2 forces")
    n = min(len(f1), len(f2))
    rows = [
        {
            "level": f"Level {i + 1}",
            "mode1Kn": f1[i],
            "mode2Kn": f2[i],
            "srssKn": math.hypot(f1[i], f2[i]),
        }
        for i in range(n)
    ]
    return result(
        summary={"levels": n, "totalSrssKn": sum(r["srssKn"] for r in rows)},
        tables=[
            table(
                "SRSS multi-mode pushover load vector",
                [
                    ("level", "Level"),
                    ("mode1Kn", "Mode 1", "kN"),
                    ("mode2Kn", "Mode 2", "kN"),
                    ("srssKn", "SRSS", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "Note: SRSS produces non-negative magnitudes; use sign-preserving option for reversals."
        ],
    )


@feature(
    "femPushoverPattern.cqcCombination",
    "CQC Combination",
    part="fem",
    fields=[
        number("t1S", "Mode 1 period T1", 1.10, unit="s", min=0.05),
        number("t2S", "Mode 2 period T2", 0.95, unit="s", min=0.05),
        number("damping", "Modal damping ξ", 0.05, min=0.01, max=0.25),
        number("r1Kn", "Mode 1 force", 200.0, unit="kN"),
        number("r2Kn", "Mode 2 force", 110.0, unit="kN"),
    ],
    requires_project=False,
)
def cqc_combination(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute Der Kiureghian CQC cross-modal correlation coefficient ρ12 and combined force."""
    r = min(values["t1S"], values["t2S"]) / max(values["t1S"], values["t2S"])
    xi = values["damping"]
    rho12 = (8.0 * xi**2 * (1.0 + r) * r**1.5) / (
        (1.0 - r**2) ** 2 + 4.0 * xi**2 * r * (1.0 + r) ** 2
    )
    comb = math.sqrt(
        values["r1Kn"] ** 2 + values["r2Kn"] ** 2 + 2.0 * rho12 * values["r1Kn"] * values["r2Kn"]
    )
    rows = [{"periodRatio": r, "rho12": rho12, "cqcForceKn": comb}]
    return result(
        summary={"periodRatio": r, "correlationRho12": rho12, "cqcForceKn": comb},
        tables=[
            table(
                "CQC modal force combination",
                [("periodRatio", "T2/T1"), ("rho12", "ρ12"), ("cqcForceKn", "F_CQC", "kN")],
                rows,
            )
        ],
        notes=[
            "Der Kiureghian correlation coefficient ρ12 captures closely spaced torsional/lateral modes."
        ],
    )


@feature(
    "femPushoverPattern.signPreserving",
    "Sign Preserving",
    part="fem",
    fields=[
        text("mode1Kn", "Mode 1 vector [kN]", "60, 120, 180, 240"),
        text("mode2Kn", "Mode 2 vector [kN]", "-50, -30, 40, 80"),
    ],
    requires_project=False,
)
def sign_preserving(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Preserve fundamental-mode sign on SRSS-combined lateral force vectors."""
    f1 = parse_numbers(values["mode1Kn"], "Mode 1")
    f2 = parse_numbers(values["mode2Kn"], "Mode 2")
    n = min(len(f1), len(f2))
    rows = [
        {"level": f"Level {i + 1}", "signedForceKn": math.copysign(math.hypot(f1[i], f2[i]), f1[i])}
        for i in range(n)
    ]
    return result(
        summary={"levels": n, "netBaseShearKn": sum(r["signedForceKn"] for r in rows)},
        tables=[
            table(
                "Sign-preserving multi-mode vector",
                [("level", "Level"), ("signedForceKn", "Signed Fx", "kN")],
                rows,
            )
        ],
        notes=["Retains sign of the dominant contributing mode at every floor."],
    )


@feature(
    "femPushoverPattern.vectorOverlay",
    "Vector Overlay",
    part="fem",
    fields=[
        number("baseShearKn", "Base shear", 500.0, unit="kN", min=1.0),
        CASE,
    ],
    requires_project=False,
)
def vector_overlay(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The lateral force and arrow length of every floor for drawing the pattern."""
    if _has_pushover(ctx):
        pushed = _model_pattern(ctx, values["case"])
        shares = [(r["level"], r["elevM"], r["share"]) for r in pushed["rows"]]
        notes = [f"The pattern of {pushed['case']} ({pushed['kind']}), scaled to the base shear."]
    else:
        levels = _level_heights(ctx, 4)
        denom = sum(z for _, z in levels) or 1.0
        shares = [(nm, z, z / denom) for nm, z in levels]
        notes = [*_height_notes(ctx), "No pushover model: a triangular pattern is drawn."]
    largest = max(abs(s) for _, _, s in shares)
    rows = [
        {
            "level": nm,
            "elevM": z,
            "fxKn": values["baseShearKn"] * s,
            "arrowLengthM": 2.0 * s / largest,
        }
        for nm, z, s in shares
    ]
    return result(
        summary={"vectors": len(rows)},
        tables=[
            table(
                "Pushover force vectors",
                [
                    ("level", "Level"),
                    ("elevM", "z", "m"),
                    ("fxKn", "Force", "kN"),
                    ("arrowLengthM", "Arrow length", "m"),
                ],
                rows,
            )
        ],
        notes=[*notes, "The largest force has an arrow of 2 m."],
    )


@feature(
    "femPushoverPattern.normalizePattern",
    "Normalize Pattern",
    part="fem",
    fields=[text("forcesKn", "Storey forces [kN]", "80, 160, 240, 320")],
    requires_project=False,
)
def normalize_pattern(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Normalize lateral load vector so sum equals 1.0 (and peak equals 1.0)."""
    fs = parse_numbers(values["forcesKn"], "Forces")
    tot = sum(abs(x) for x in fs) or 1.0
    peak = max(abs(x) for x in fs) or 1.0
    rows = [
        {"level": f"Level {i + 1}", "rawKn": f, "unitSumShare": f / tot, "unitPeakRatio": f / peak}
        for i, f in enumerate(fs)
    ]
    return result(
        summary={"levels": len(rows), "rawTotalKn": tot},
        tables=[
            table(
                "Normalized pushover load vector",
                [
                    ("level", "Level"),
                    ("rawKn", "Raw", "kN"),
                    ("unitSumShare", "f / Σ|f|"),
                    ("unitPeakRatio", "f / max|f|"),
                ],
                rows,
            )
        ],
        notes=["Provides unit-base-shear and unit-roof-force normalized shapes."],
    )


@feature(
    "femPushoverPattern.exportVector",
    "Export Vector",
    part="fem",
    fields=[
        text(
            "forcesKn",
            "Storey forces [kN]",
            "",
            help="Bottom to top, such as 80, 160, 240. Empty: the pattern of the pushover.",
        ),
        text("filename", "Output filename", "pushover-pattern.txt"),
        CASE,
    ],
    requires_project=True,
)
def export_vector(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the lateral load pattern to a tabular text file in 08 FEM/exports/."""
    if values["forcesKn"].strip():
        fs = parse_numbers(values["forcesKn"], "Forces")
        total = sum(fs)
        if not total:
            raise FeatureInputError("The storey forces add up to zero.")
        rows = [
            {"level": f"Level {i + 1}", "forceKn": f, "share": f / total} for i, f in enumerate(fs)
        ]
        source = "The forces entered."
    else:
        pushed = _model_pattern(ctx, values["case"])
        rows = pushed["rows"]
        source = f"The pattern of {pushed['case']} ({pushed['kind']}) as in the model."
    lines = ["level\tforce_kN\tshare"] + [
        f"{r['level'].replace(' ', '_')}\t{r['forceKn']:.3f}\t{r['share']:.6f}" for r in rows
    ]
    path = export_fem_file(
        ctx, values["filename"].strip() or "pushover-pattern.txt", "\n".join(lines) + "\n"
    )
    return result(
        summary={
            "levels": len(rows),
            "totalKn": sum(r["forceKn"] for r in rows),
            "exportPath": str(path),
        },
        tables=[
            table(
                "Exported pattern vector",
                [("level", "Level"), ("forceKn", "Force", "kN"), ("share", "Share")],
                rows,
            )
        ],
        notes=[source, f"Vector written to {path}"],
    )
