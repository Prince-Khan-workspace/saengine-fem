"""Analysis Charts - Serviceability tab: deflection, floor vibration, crack width, drift, uplift, and settlement."""

from __future__ import annotations

import math
from datetime import UTC
from typing import Any

from saengine.codes.report_clauses import in_force
from saengine.design import crack_control, deflection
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
    concrete_rebar_defaults,
    export_fem_file,
    load_settings,
    require_results,
)
from saengine.features.fem_loads import chosen_results, unread_combinations
from saengine.fem import (
    floor_vibration as fem_floor_vibration,
)
from saengine.structural import combinations, concrete_time, settlement

#: A reaction this small [kN] is rounding, not uplift.
UPLIFT_TOLERANCE_KN = 0.01


def _entry_ends(row: dict[str, Any], name: str) -> tuple[float, float]:
    """The least and greatest value of one component: a response spectrum result has both, a
    single result has the same value twice."""
    if name in row:
        return float(row[name]), float(row[name])
    return float(row[f"{name}min"]), float(row[f"{name}max"])


def _drifting_storeys(
    ctx: FeatureContext, case_filter: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(case, level) of every storey with a drift; the base has none."""
    out_dir, model_path = require_results(ctx)
    wanted = case_filter.strip().lower()
    cases = story_results.view(out_dir, model_path)["cases"]
    # A code ("WX") names one case; other text finds every label that holds it.
    chosen = [c for c in cases if c["code"].lower() == wanted] or [
        c for c in cases if wanted in c["label"].lower()
    ]
    found = [(c, lv) for c in chosen for lv in c["levels"] if "driftX" in lv or "driftY" in lv]
    if not found:
        raise FeatureInputError(
            f"The last analysis has no storey drifts{f' for {case_filter.strip()}' if wanted else ''}."
        )
    return found


def _deflection_limits() -> Any:
    """The deflection limits of the code pack in force."""
    try:
        return deflection.DeflectionLimits.from_pack()
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise FeatureInputError(
            "The code pack in force has no span and deflection limits of this kind."
        ) from error


@feature(
    "femServiceability.deflectionCheck",
    "Deflection Check",
    part="fem",
    fields=[
        number("spanMm", "Clear span L", 6000.0, unit="mm", min=500.0),
        number("bMm", "Section width b", 300.0, unit="mm", min=100.0),
        number("hMm", "Section depth h", 500.0, unit="mm", min=100.0),
        number("maKnm", "Service moment Ma", 55.0, unit="kN·m", min=0.1),
        number("fcMpa", "Concrete f'c", 28.0, unit="MPa", min=15.0),
    ],
    requires_project=False,
)
def deflection_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute cracking moment Mcr, effective inertia Ie, and mid-span deflection check."""
    b, h, L = values["bMm"], values["hMm"], values["spanMm"]
    ig = b * h**3 / 12.0
    icr = ig * 0.35
    ec = 4700.0 * math.sqrt(values["fcMpa"])
    with in_force(ctx.root):
        divisor = _deflection_limits().live_floor
        method = deflection.inertia_method()
        mcr = deflection.cracking_moment(values["fcMpa"], ig, h / 2.0)
        ie = deflection.effective_inertia(values["maKnm"] * 1e6, mcr, ig, icr, method=method)
    delta_mm = (5.0 / 48.0) * (values["maKnm"] * 1e6) * L**2 / (ec * ie)
    limit_mm = L / divisor
    rows = [
        {"metric": "Cracking moment Mcr [kN·m]", "value": mcr / 1e6},
        {"metric": "Effective inertia ratio Ie/Ig", "value": ie / ig},
        {"metric": "Short-term deflection [mm]", "value": delta_mm},
        {"metric": f"Allowable L/{divisor:g} [mm]", "value": limit_mm},
    ]
    return result(
        summary={
            "deflectionMm": delta_mm,
            "limitMm": limit_mm,
            "ieOverIg": ie / ig,
            "passes": delta_mm <= limit_mm,
        },
        tables=[
            table(
                "Serviceability deflection check", [("metric", "Metric"), ("value", "Value")], rows
            )
        ],
        notes=[
            (
                f"Effective inertia method from active code pack: {method}. The limit is the code "
                "pack's for live load on floors."
            ),
            (
                "A trial for one uniformly loaded simple span, with a cracked inertia of 0.35 Ig "
                "assumed. The design run checks the real beams with their own bars."
            ),
        ],
    )


@feature(
    "femServiceability.spanRatios",
    "Span Ratios",
    part="fem",
    fields=[
        number("spanMm", "Span L", 6000.0, unit="mm", min=500.0),
        number("depthMm", "Overall depth h", 450.0, unit="mm", min=100.0),
        select(
            "support",
            "Support condition",
            [
                ("simply", "Simply supported"),
                ("oneEnd", "One end continuous"),
                ("bothEnds", "Both ends continuous"),
                ("cantilever", "Cantilever"),
            ],
            "oneEnd",
        ),
    ],
    requires_project=False,
)
def span_ratios(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check beam/slab span-to-depth ratio L/h against code minimum thickness limits."""
    _, fy = concrete_rebar_defaults(ctx)
    with in_force(ctx.root):
        limits = _deflection_limits()
    limits_map = dict(
        zip(("simply", "oneEnd", "bothEnds"), limits.beam_divisors, strict=True),
        cantilever=limits.cantilever_beam,
    )
    lim = limits_map[values["support"]] * (0.4 + fy / 700.0)
    actual = values["spanMm"] / values["depthMm"]
    h_min = values["spanMm"] / lim
    rows = [{"actualRatio": actual, "limitRatio": lim, "minDepthMm": h_min, "ok": actual <= lim}]
    return result(
        summary={
            "actualSpanDepth": actual,
            "limitSpanDepth": lim,
            "minDepthMm": h_min,
            "passes": actual <= lim,
        },
        tables=[
            table(
                "Span-to-depth verification",
                [
                    ("actualRatio", "Actual L/h"),
                    ("limitRatio", "Limit L/h"),
                    ("minDepthMm", "Min h", "mm"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            "Applies reinforcement yield strength modifier (0.4 + fy/700) to baseline span-depth ratios."
        ],
    )


@feature(
    "femServiceability.camber",
    "Camber",
    part="fem",
    fields=[
        number("spanMm", "Member clear span L", 10000.0, unit="mm", min=1000.0),
        number("deadDeflectionMm", "Sustained dead-load deflection", 18.0, unit="mm", min=0.0),
        number("longTermFactor", "Long-term creep multiplier", 1.5, min=0.0, max=4.0),
    ],
    requires_project=False,
)
def camber(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute target mid-span precamber to offset dead and creep deflections."""
    req_camber = values["deadDeflectionMm"] * (1.0 + 0.5 * values["longTermFactor"])
    rounded = round(req_camber / 5.0) * 5.0
    rows = [
        {
            "rawCamberMm": req_camber,
            "specifiedCamberMm": rounded,
            "spanOverCamber": values["spanMm"] / max(rounded, 1.0),
        }
    ]
    return result(
        summary={"requiredCamberMm": req_camber, "specifiedCamberMm": rounded},
        tables=[
            table(
                "Long-span precamber sizing",
                [
                    ("rawCamberMm", "Computed", "mm"),
                    ("specifiedCamberMm", "Specified (5mm step)", "mm"),
                    ("spanOverCamber", "L / Camber"),
                ],
                rows,
            )
        ],
        notes=["Precamber typically compensates 100% of dead-load deflection plus partial creep."],
    )


@feature(
    "femServiceability.floorVibration",
    "Floor Vibration",
    part="fem",
    fields=[
        number("fnHz", "Floor fundamental frequency fn", 5.8, unit="Hz", min=1.0),
        number("spanM", "Panel span", 7.5, unit="m", min=1.0),
        number("areaM2", "Effective vibrating panel area", 56.0, unit="m²", min=4.0),
        number("panelWeightKn", "Effective panel weight W", 280.0, unit="kN", min=10.0),
    ],
    requires_project=False,
)
def floor_vibration(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Assess walking-excitation floor vibration response against active code pack criteria."""
    settings = load_settings(ctx)
    occ = str(getattr(getattr(settings, "occupancy", None), "use", None) or "office")
    with in_force(ctx.root):
        rules = fem_floor_vibration.table()
        if rules is None:
            raise FeatureInputError("Active code pack does not tabulate floor vibration criteria.")
        occ_id = rules.areaUses.get(occ, rules.defaultOccupancy)
        unit_weight_kn_m2 = values["panelWeightKn"] / values["areaM2"]
        check = fem_floor_vibration.check_panel(
            rules.concreteMethod,
            values["fnHz"],
            unit_weight_kn_m2,
            values["areaM2"],
            values["spanM"],
            rules.occupancies[occ_id],
            rules,
        )
    rows = [
        {"metric": k, "value": str(v)}
        for k, v in check.items()
        if isinstance(v, (int, float, str, bool))
    ]
    return result(
        summary={
            "occupancy": occ,
            "frequencyHz": values["fnHz"],
            **{k: v for k, v in check.items() if isinstance(v, (int, float, bool))},
        },
        tables=[
            table(
                "Floor walking vibration evaluation",
                [("metric", "Parameter"), ("value", "Value")],
                rows,
            )
        ],
        notes=["Evaluated via saengine.fem.floor_vibration.check_panel."],
    )


@feature(
    "femServiceability.naturalFrequency",
    "Natural Frequency",
    part="fem",
    fields=[
        number(
            "midspanDeflectionMm",
            "Combined girder + joist gravity deflection Δ",
            6.5,
            unit="mm",
            min=0.1,
        ),
        number("constantC", "Vibration frequency constant", 18.0, min=10.0, max=25.0),
    ],
    requires_project=False,
)
def natural_frequency(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute fundamental floor bay frequency fn = C / √Δ from static deflection."""
    fn = values["constantC"] / math.sqrt(values["midspanDeflectionMm"])
    rows = [
        {
            "deflectionMm": values["midspanDeflectionMm"],
            "naturalFreqHz": fn,
            "stiffEnough": fn >= 3.0,
        }
    ]
    return result(
        summary={"naturalFrequencyHz": fn, "passesMin3Hz": fn >= 3.0},
        tables=[
            table(
                "Floor bay fundamental frequency",
                [
                    ("deflectionMm", "Deflection Δ", "mm"),
                    ("naturalFreqHz", "fn", "Hz"),
                    ("stiffEnough", ">= 3 Hz"),
                ],
                rows,
            )
        ],
        notes=["Uses fn = 18 / √Δ(mm) approximation for composite/RC floor bays."],
    )


@feature(
    "femServiceability.comfortCriteria",
    "Comfort Criteria",
    part="fem",
    fields=[
        number("peakAccelPercentG", "Calculated peak acceleration", 0.42, unit="%g", min=0.01),
        select(
            "occupancy",
            "Occupancy environment",
            [
                ("office", "Office / Residential (0.5% g)"),
                ("shopping", "Shopping Mall (1.5% g)"),
                ("footbridge", "Outdoor Footbridge (5.0% g)"),
            ],
            "office",
        ),
    ],
    requires_project=False,
)
def comfort_criteria(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check floor acceleration percentage of gravity against occupant vibration tolerance."""
    limits = {"office": 0.5, "shopping": 1.5, "footbridge": 5.0}
    lim = limits[values["occupancy"]]
    ok = values["peakAccelPercentG"] <= lim
    rows = [
        {
            "occupancy": values["occupancy"],
            "peakPctG": values["peakAccelPercentG"],
            "limitPctG": lim,
            "utilisation": values["peakAccelPercentG"] / lim,
            "ok": ok,
        }
    ]
    return result(
        summary={"peakAccelPctG": values["peakAccelPercentG"], "limitPctG": lim, "passes": ok},
        tables=[
            table(
                "Occupant comfort acceleration check",
                [
                    ("occupancy", "Occupancy"),
                    ("peakPctG", "ap/g", "%g"),
                    ("limitPctG", "Limit", "%g"),
                    ("utilisation", "DCR"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            "Compares peak walking-induced floor acceleration against standard tolerance bands."
        ],
    )


@feature(
    "femServiceability.crackWidth",
    "Crack Width",
    part="fem",
    fields=[
        select(
            "exposure",
            "Exposure class",
            [
                ("XC1", "XC1 Dry/permanently wet"),
                ("XC3", "XC3 Moderate humidity"),
                ("XS1", "XS1 Airborne chlorides"),
            ],
            "XC3",
        ),
        number("momentKnm", "Service moment M_sls", 45.0, unit="kN·m", min=0.1),
        number("bMm", "Width b", 300.0, unit="mm", min=100.0),
        number("hMm", "Depth h", 500.0, unit="mm", min=100.0),
        number("barMm", "Bar diameter", 16.0, unit="mm", min=8.0),
        number("asMm2", "Tension steel As", 804.0, unit="mm²", min=50.0),
    ],
    requires_project=False,
)
def crack_width(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute serviceability concrete crack width wk and compare to code exposure limit wmax."""
    fc, _ = concrete_rebar_defaults(ctx)
    d_mm = values["hMm"] - 40.0
    with in_force(ctx.root):
        cw = crack_control.crack_width(
            values["bMm"],
            values["hMm"],
            d_mm,
            values["asMm2"],
            values["barMm"],
            30.0,
            values["momentKnm"] * 1e6,
            fc,
        )
        wmax = crack_control.wmax(values["exposure"])
    if wmax is None:
        raise FeatureInputError(
            f"The code pack in force has no crack width limit for {values['exposure']}."
        )
    wk = float(cw.wk)
    rows = [{"exposure": values["exposure"], "wkMm": wk, "wmaxMm": wmax, "ok": wk <= wmax}]
    return result(
        summary={"wkMm": wk, "wmaxMm": wmax, "passes": wk <= wmax},
        tables=[
            table(
                "Serviceability crack width check",
                [
                    ("exposure", "Exposure"),
                    ("wkMm", "wk", "mm"),
                    ("wmaxMm", "wmax", "mm"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=["Evaluated via saengine.design.crack_control.crack_width."],
    )


@feature(
    "femServiceability.longTermDeflection",
    "Long-Term Deflection",
    part="fem",
    fields=[
        number("immediateDeadMm", "Immediate dead deflection", 6.0, unit="mm", min=0.0),
        number("immediateLiveMm", "Immediate live deflection", 4.0, unit="mm", min=0.0),
        number("sustainedLiveShare", "Sustained live load share", 0.3, min=0.0, max=1.0),
        number("rhoPrime", "Compression reinforcement ratio ρ'", 0.004, min=0.0, max=0.04),
        number("xi", "Time-dependent factor ξ (5 yr = 2.0)", 2.0, min=0.5, max=3.0),
    ],
    requires_project=False,
)
def long_term_deflection(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute total long-term creep + shrinkage deflection using code multiplier λΔ."""
    with in_force(ctx.root):
        lam = deflection.long_term_multiplier(values["rhoPrime"], values["xi"])
    sustained = values["immediateDeadMm"] + values["sustainedLiveShare"] * values["immediateLiveMm"]
    creep_part = lam * sustained
    total = values["immediateDeadMm"] + values["immediateLiveMm"] + creep_part
    rows = [
        {
            "component": "Immediate (D + L)",
            "deflectionMm": values["immediateDeadMm"] + values["immediateLiveMm"],
        },
        {"component": f"Long-term creep (λΔ={lam:.2f} × sustained)", "deflectionMm": creep_part},
        {"component": "Total long-term deflection", "deflectionMm": total},
    ]
    return result(
        summary={"lambdaDelta": lam, "creepDeflectionMm": creep_part, "totalDeflectionMm": total},
        tables=[
            table(
                "Long-term deflection accumulation",
                [("component", "Component"), ("deflectionMm", "Deflection", "mm")],
                rows,
            )
        ],
        notes=["λΔ = ξ / (1 + 50 ρ') reduces creep deflection when compression steel is present."],
    )


@feature(
    "femServiceability.creepShrinkage",
    "Creep & Shrinkage",
    part="fem",
    fields=[
        number("thicknessMm", "Notional member thickness h0", 200.0, unit="mm", min=50.0),
        number("humidityPct", "Ambient relative humidity", 70.0, unit="%", min=20.0, max=99.0),
        number("loadingAgeDays", "Age at loading t0", 28.0, unit="days", min=1.0),
    ],
    requires_project=False,
)
def creep_shrinkage(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute time-dependent concrete creep coefficient φ(t, t0) and shrinkage strain schedule."""
    fc, _ = concrete_rebar_defaults(ctx)
    rows = []
    with in_force(ctx.root):
        tbl = concrete_time.table()
        if tbl is None:
            raise FeatureInputError("Active code pack does not tabulate creep and shrinkage.")
        for t in (7, 28, 90, 365, 3650):
            phi = concrete_time.creep_phi(
                values["thicknessMm"], values["humidityPct"], values["loadingAgeDays"], float(t), fc
            )
            sh = concrete_time.free_shrinkage(
                values["thicknessMm"], values["humidityPct"], float(t), 7.0, fc
            )
            rows.append(
                {
                    "ageDays": t,
                    "creepPhi": phi,
                    "shrinkageMicrostrain": sh * 1e6 if abs(sh) < 0.01 else sh,
                }
            )
    return result(
        summary={
            "finalCreepPhi": rows[-1]["creepPhi"],
            "finalShrinkageMicrostrain": rows[-1]["shrinkageMicrostrain"],
        },
        tables=[
            table(
                "Concrete creep & shrinkage schedule",
                [
                    ("ageDays", "Age", "days"),
                    ("creepPhi", "Creep φ"),
                    ("shrinkageMicrostrain", "Shrinkage", "με"),
                ],
                rows,
            )
        ],
        notes=["Evaluated via saengine.structural.concrete_time under active code pack."],
    )


@feature(
    "femServiceability.storeyDriftRatio",
    "Storey Drift Ratio",
    part="fem",
    fields=[text("caseFilter", "Case filter (blank = every case)", "")],
    requires_project=True,
)
def storey_drift_ratio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The drift ratio of every storey in each load case, with the largest one named."""
    rows = [
        {
            "case": case["label"],
            "level": lv["name"],
            "driftX": lv.get("driftX"),
            "driftY": lv.get("driftY"),
            "driftRatio": max(abs(lv.get("driftX") or 0.0), abs(lv.get("driftY") or 0.0)),
        }
        for case, lv in _drifting_storeys(ctx, values["caseFilter"])
    ]
    for row in rows:
        # Ratios are small: h / 385 reads better than 0.0026.
        row["hOverDrift"] = 1 / row["driftRatio"] if row["driftRatio"] > 1e-6 else None
    top = max(rows, key=lambda r: r["driftRatio"])
    return result(
        summary={
            "peakDriftRatio": top["driftRatio"],
            "governingCase": top["case"],
            "governingStorey": top["level"],
            "direction": "X" if abs(top["driftX"] or 0.0) >= abs(top["driftY"] or 0.0) else "Y",
        },
        tables=[
            table(
                "Storey drift ratios",
                [
                    ("case", "Case"),
                    ("level", "Storey"),
                    ("driftX", "Drift X / h"),
                    ("driftY", "Drift Y / h"),
                    ("driftRatio", "Larger"),
                    ("hOverDrift", "h / drift"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Elastic drifts of the load cases as analysed. The limits are checked in Wind Drift "
                "and Storey Drift (Seismic)."
            )
        ],
    )


@feature(
    "femServiceability.interStoreyDrift",
    "Inter-Storey Drift",
    part="fem",
    fields=[text("caseFilter", "Case filter (blank = every case)", "")],
    requires_project=True,
)
def inter_storey_drift(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The movement of each floor relative to the one below [mm]: the drift the analysis gives
    for the storey times its height."""
    rows = []
    for case, lv in _drifting_storeys(ctx, values["caseFilter"]):
        height = lv.get("height")
        if not height:
            continue
        rows.append(
            {
                "case": case["label"],
                "storey": lv["name"],
                "heightM": height,
                "deltaXMm": 1000 * height * lv["driftX"] if "driftX" in lv else None,
                "deltaYMm": 1000 * height * lv["driftY"] if "driftY" in lv else None,
            }
        )
    if not rows:
        raise FeatureInputError("The storeys of the last analysis have no heights.")

    def size(row: dict[str, Any]) -> float:
        return max(abs(row["deltaXMm"] or 0.0), abs(row["deltaYMm"] or 0.0))

    top = max(rows, key=size)
    return result(
        summary={
            "storeysEvaluated": len({r["storey"] for r in rows}),
            "cases": len({r["case"] for r in rows}),
            "largestDriftMm": size(top),
            "governingCase": top["case"],
            "governingStorey": top["storey"],
        },
        tables=[
            table(
                "Relative inter-storey displacements",
                [
                    ("case", "Case"),
                    ("storey", "Storey"),
                    ("heightM", "Storey height", "m"),
                    ("deltaXMm", "ΔX", "mm"),
                    ("deltaYMm", "ΔY", "mm"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "For a response spectrum this is the peak of the drift itself, not the difference of "
                "the floors' peak displacements."
            )
        ],
    )


@feature(
    "femServiceability.swayCheck",
    "Sway Check",
    part="fem",
    fields=[],
    requires_project=True,
)
def sway_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The sway of the roof due to wind under the service combinations, against the code's limit."""
    out_dir, model_path = require_results(ctx)
    found, notes = story_results.wind_service(story_results.view(out_dir, model_path))
    rows = [r for r in found if r["check"] == "Roof sway"]
    if not rows:
        raise FeatureInputError("The code in force sets no limit on the sway of the roof.")
    top = story_results.worst(rows)
    return result(
        summary={
            "maxSwayRatio": top["demand"],
            "limit": top["limit"],
            "utilisation": top["utilisation"],
            "passes": all(r["ok"] for r in rows),
        },
        tables=[table("Roof sway", story_results.WIND_SERVICE_COLUMNS[1:], rows)],
        notes=notes,
    )


@feature(
    "femServiceability.horizontalDisplacement",
    "Horizontal Displacement",
    part="fem",
    fields=[text("caseFilter", "Case filter (blank = every case)", "")],
    requires_project=True,
)
def horizontal_displacement(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The largest lateral displacement Ux, Uy [mm] of every floor in each load case."""
    out_dir, model_path = require_results(ctx)
    wanted = values["caseFilter"].strip().lower()
    cases = story_results.view(out_dir, model_path)["cases"]
    chosen = [c for c in cases if c["code"].lower() == wanted] or [
        c for c in cases if wanted in c["label"].lower()
    ]
    rows = [
        {
            "case": c["label"],
            "level": lv["name"],
            "elevM": lv["z"],
            "uxMm": lv.get("maxUxMm"),
            "uyMm": lv.get("maxUyMm"),
        }
        for c in chosen
        for lv in c["levels"]
        if "maxUxMm" in lv or "maxUyMm" in lv
    ]
    if not rows:
        raise FeatureInputError(
            f"The last analysis has no floor displacements for {values['caseFilter'].strip()}."
            if wanted
            else "The last analysis has no floor displacements."
        )

    def size(row: dict[str, Any]) -> float:
        return max(abs(row["uxMm"] or 0.0), abs(row["uyMm"] or 0.0))

    top = max(rows, key=size)
    return result(
        summary={
            "cases": len({r["case"] for r in rows}),
            "largestMm": size(top),
            "direction": "X" if abs(top["uxMm"] or 0.0) >= abs(top["uyMm"] or 0.0) else "Y",
            "governingCase": top["case"],
            "governingLevel": top["level"],
        },
        tables=[
            table(
                "Floor lateral displacements",
                [
                    ("case", "Case"),
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("uxMm", "Ux", "mm"),
                    ("uyMm", "Uy", "mm"),
                ],
                rows,
            )
        ],
        notes=["The largest of the floor's points, for the load cases as analysed (no factors)."],
    )


@feature(
    "femServiceability.windDrift",
    "Wind Drift",
    part="fem",
    fields=[
        number(
            "limitDenominator", "Own limit h / N (0 = the code's limit)", 0.0, min=0.0, max=1000.0
        )
    ],
    requires_project=True,
)
def wind_drift(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The wind drift of every storey under the service combinations, against the code's limit."""
    out_dir, model_path = require_results(ctx)
    found, notes = story_results.wind_service(
        story_results.view(out_dir, model_path), values["limitDenominator"]
    )
    rows = [r for r in found if r["check"] == "Storey drift"]
    top = story_results.worst(rows)
    return result(
        summary={
            "maxDrift": top["demand"],
            "limit": top["limit"],
            "worstStorey": f"{top['storey']}, {top['direction']}",
            "passes": all(r["ok"] for r in rows),
        },
        tables=[table("Wind drift per storey", story_results.WIND_SERVICE_COLUMNS[1:], rows)],
        notes=notes,
    )


@feature(
    "femServiceability.supportSettlement",
    "Support Settlement",
    part="fem",
    fields=[checkbox("includeThermal", "Include thermal case T", False)],
    requires_project=False,
)
def support_settlement(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List code load combinations including differential support settlement ST."""
    with in_force(ctx.root):
        cl = settlement.clause()
        combos = settlement.strength_combinations_with_st(thermal=values["includeThermal"])
    rows = [
        {"combo": name, "factors": ", ".join(f"{v:g}{k}" for k, v in fac.items())}
        for name, fac in combos
    ]
    return result(
        summary={"clause": cl, "combinationCount": len(rows)},
        tables=[
            table(
                "Differential settlement load combinations",
                [("combo", "Combination"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=["Evaluated via saengine.structural.settlement."],
    )


@feature(
    "femServiceability.rotationCheck",
    "Rotation Check",
    part="fem",
    fields=[
        number("limitRad", "Allowable rotation", 0.005, unit="rad", min=0.0005),
        text("caseCode", "Case or combination (blank = all design combinations)", ""),
        text("jointFilter", "Joint filter (blank = every joint)", ""),
    ],
    requires_project=True,
)
def rotation_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The largest rotation of each joint about X and Y against the rotation allowed, for
    bearings, facades or other parts that can turn only so far."""
    wanted = values["jointFilter"].strip().lower()
    limit = values["limitRad"]
    worst: dict[str, dict[str, Any]] = {}
    entries = chosen_results(ctx, "displacements", values["caseCode"])
    for entry in entries:
        for row in tr.read(ctx, entry, "displacements").rows:
            joint = str(row["Point"])
            # The diaphragm centres are points of the analysis, not joints of the frame.
            if joint.endswith("(diaphragm)") or wanted not in joint.lower():
                continue
            for axis in ("Rx", "Ry"):
                value = max(_entry_ends(row, axis), key=abs)
                if joint not in worst or abs(value) > worst[joint]["maxRotRad"]:
                    worst[joint] = {
                        "node": joint,
                        "axis": axis,
                        "maxRotRad": abs(value),
                        "maxRotMrad": 1000 * abs(value),
                        "limitMrad": 1000 * limit,
                        "utilisation": abs(value) / limit,
                        "ok": abs(value) <= limit,
                        "combination": tr.code(entry),
                    }
    exact = {j: r for j, r in worst.items() if j.lower() == wanted}
    worst = exact or worst  # "Level 1" is not "Level 10"
    if not worst:
        raise FeatureInputError(f"No joint is called '{values['jointFilter'].strip()}'.")
    rows = sorted(worst.values(), key=lambda r: -r["maxRotRad"])
    top = rows[0]
    return result(
        summary={
            "maxRotationRad": top["maxRotRad"],
            "limitRad": limit,
            "governingJoint": top["node"],
            "governingCase": top["combination"],
            "failing": sum(not r["ok"] for r in rows),
            "passes": all(r["ok"] for r in rows),
        },
        tables=[
            table(
                "Joint rotations",
                [
                    ("node", "Joint"),
                    ("axis", "About"),
                    ("maxRotMrad", "Largest rotation", "mrad"),
                    ("limitMrad", "Allowed", "mrad"),
                    ("utilisation", "Utilisation"),
                    ("ok", "OK"),
                    ("combination", "From"),
                ],
                rows,
            )
        ],
        notes=[
            f"Read from: {tr.code(entries[0])}."
            if len(entries) == 1
            else f"The largest over {len(entries)} design combinations (factored loads). Enter a "
            "service case to check service rotations.",
            "The allowed rotation is the one entered here: take it from the bearing's data.",
            *(
                []
                if values["caseCode"].strip() or any(e["group"] == "spectrum" for e in entries)
                else [
                    (
                        "The analysis keeps no joint displacements of response spectrum combinations: "
                        "they are not in this check."
                    )
                ]
            ),
        ],
    )


@feature(
    "femServiceability.baseUplift",
    "Base Uplift",
    part="fem",
    fields=[text("caseCode", "Case or combination (blank = all design combinations)", "")],
    requires_project=True,
)
def base_uplift(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The least vertical reaction of every support over the design combinations, with both signs
    of the response spectrum ones: below zero the support is pulled up."""
    entries = chosen_results(ctx, "reactions", values["caseCode"])
    supports: dict[str, dict[str, Any]] = {}
    lifted = []
    for entry in entries:
        for row in tr.read(ctx, entry, "reactions").rows:
            name = str(row["Support"])
            if name == "Total":
                continue
            low, high = _entry_ends(row, "Fz")
            record = supports.setdefault(
                name, {"support": name, "fzKn": low, "case": tr.code(entry), "maxFzKn": high}
            )
            if low < record["fzKn"]:
                record.update(fzKn=low, case=tr.code(entry))
            record["maxFzKn"] = max(record["maxFzKn"], high)
            if low < -UPLIFT_TOLERANCE_KN:
                lifted.append({"case": tr.code(entry), "support": name, "fzKn": low})
    if not supports:
        raise FeatureInputError("The last analysis has no supports.")
    rows = sorted(supports.values(), key=lambda r: r["fzKn"])
    for row in rows:
        row["uplift"] = row["fzKn"] < -UPLIFT_TOLERANCE_KN
    count = sum(r["uplift"] for r in rows)
    lifted.sort(key=lambda r: r["fzKn"])
    tables = [
        table(
            "Least vertical reaction per support",
            [
                ("support", "Support"),
                ("fzKn", "Least Fz", "kN"),
                ("case", "From"),
                ("maxFzKn", "Largest Fz", "kN"),
                ("uplift", "Uplift"),
            ],
            rows,
        )
    ]
    if lifted:
        tables.append(
            table(
                "Every uplift found",
                [("support", "Support"), ("case", "Case"), ("fzKn", "Fz", "kN")],
                lifted,
            )
        )
    return result(
        summary={
            "casesChecked": len(entries),
            "supports": len(rows),
            "supportsWithUplift": count,
            "upliftDetections": len(lifted),
            "leastFzKn": rows[0]["fzKn"],
            "governingSupport": rows[0]["support"],
            "governingCase": rows[0]["case"],
        },
        tables=tables,
        notes=[
            "Fz up is positive: the ground pushes. A negative one needs a tie to the foundation.",
            *([] if lifted else ["No support is pulled up in the results read."]),
            *unread_combinations(ctx, values["caseCode"]),
        ],
        problems=[
            *([f"{count} of {len(rows)} supports are pulled up."] if lifted else []),
        ],
    )


@feature(
    "femServiceability.settlementInfluence",
    "Settlement Influence",
    part="fem",
    fields=[
        number("spanM", "Frame bay span L", 6.0, unit="m", min=1.0),
        number("eiKnm2", "Beam flexural rigidity EI", 25000.0, unit="kN·m²", min=100.0),
        number("deltaMm", "Differential support settlement Δ", 15.0, unit="mm", min=0.1),
    ],
    requires_project=False,
)
def settlement_influence(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute fixed-end moment 6EIΔ/L² and shear 12EIΔ/L³ induced by differential settlement."""
    d_m = values["deltaMm"] / 1000.0
    L = values["spanM"]
    ei = values["eiKnm2"]
    m_ind = 6.0 * ei * d_m / L**2
    v_ind = 12.0 * ei * d_m / L**3
    rows = [
        {
            "spanM": L,
            "settlementMm": values["deltaMm"],
            "inducedMomentKnm": m_ind,
            "inducedShearKn": v_ind,
        }
    ]
    return result(
        summary={"inducedMomentKnm": m_ind, "inducedShearKn": v_ind},
        tables=[
            table(
                "Differential settlement induced member forces",
                [
                    ("spanM", "Span", "m"),
                    ("settlementMm", "Δ", "mm"),
                    ("inducedMomentKnm", "M = 6EIΔ/L²", "kN·m"),
                    ("inducedShearKn", "V = 12EIΔ/L³", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "Stiff short-span beams experience sharply higher induced moments from differential settlement."
        ],
    )


@feature(
    "femServiceability.limitCheckTable",
    "Limit Check Table",
    part="fem",
    fields=[],
    requires_project=True,
)
def limit_check_table(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Every lateral service check of the building with its limit: storey drift and roof sway."""
    out_dir, model_path = require_results(ctx)
    rows, notes = story_results.wind_service(story_results.view(out_dir, model_path))
    return result(
        summary={
            "checks": len(rows),
            "failing": sum(not r["ok"] for r in rows),
            "maxUtilisation": story_results.worst(rows)["utilisation"],
            "allPass": all(r["ok"] for r in rows),
        },
        tables=[table("Lateral service checks", story_results.WIND_SERVICE_COLUMNS, rows)],
        notes=[*notes, "The seismic drift is checked in Storey Drift (Seismic)."],
    )


@feature(
    "femServiceability.serviceCombination",
    "Service Combination",
    part="fem",
    fields=[],
    requires_project=False,
)
def service_combination(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List serviceability load combinations from the active code pack."""
    present = {"D", "SD", "L", "Lr", "WX", "WY"}
    with in_force(ctx.root):
        combos = combinations.service_combinations(present)
    rows = [
        {"name": n, "factors": ", ".join(f"{v:g}{k}" for k, v in f.items())}
        for n, f in combination_pairs(combos)
    ]
    return result(
        summary={"serviceCombinations": len(rows)},
        tables=[
            table(
                "Serviceability (SLS) load combinations",
                [("name", "Combination"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=["Used for deflection, crack width, foundation bearing, and drift checks."],
    )


@feature(
    "femServiceability.longTermFactors",
    "Long-Term Factors",
    part="fem",
    fields=[number("months", "Sustained load duration", 60.0, unit="months", min=1.0)],
    requires_project=False,
)
def long_term_factors(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The time factor ξ of the sustained deflection for the duration of the load, from the
    code pack's table."""
    months = values["months"]
    with in_force(ctx.root):
        curve = _deflection_limits().xi
        first = min(curve)
        if months < first:
            raise FeatureInputError(f"The code pack gives ξ from {first:g} months.")
        xi = deflection.xi_factor(months, curve)
    rows = [{"months": m, "xi": x, "source": "Code pack"} for m, x in sorted(curve.items())]
    if months not in curve:
        rows.append({"months": months, "xi": xi, "source": "Between the points"})
    return result(
        summary={"durationMonths": months, "xiFactor": xi},
        tables=[
            table(
                "Long-term deflection duration factor ξ",
                [("months", "Duration", "months"), ("xi", "ξ"), ("source", "From")],
                sorted(rows, key=lambda r: r["months"]),
            )
        ],
        notes=["Linear between the points of the table; the last value holds beyond it."],
    )


@feature(
    "femServiceability.acceptanceReview",
    "Acceptance Review",
    part="fem",
    fields=[
        text("reviewer", "Reviewer's name", ""),
        select(
            "decision",
            "Disposition",
            [
                ("Accepted", "Accepted"),
                ("Conditional", "Conditional"),
                ("Revise", "Revise Required"),
            ],
        ),
    ],
    requires_project=True,
)
def acceptance_review(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Record a reviewer's decision on the lateral service checks of the last analysis."""
    import json
    from datetime import datetime

    reviewer = values["reviewer"].strip()
    if not reviewer:
        raise FeatureInputError("Type the reviewer's name: the record is signed with it.")
    out_dir, model_path = require_results(ctx)
    checks, notes = story_results.wind_service(story_results.view(out_dir, model_path))
    top = story_results.worst(checks)
    failing = sum(not r["ok"] for r in checks)
    if failing and values["decision"] == "Accepted":
        raise FeatureInputError(
            f"{failing} of {len(checks)} service checks fail: choose Conditional or Revise Required."
        )
    row = {
        "reviewer": reviewer,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "checks": len(checks),
        "failing": failing,
        "governing": f"{top['check']}, {top['storey']}, {top['combination']}",
        "utilisation": top["utilisation"],
        "decision": values["decision"],
    }
    export_fem_file(ctx, "serviceability-acceptance.json", json.dumps(row, indent=2) + "\n")
    path = export_fem_file(
        ctx,
        "serviceability-acceptance.md",
        "# Serviceability Acceptance\n\n"
        f"- Reviewer: {row['reviewer']}\n- Date: {row['date']}\n"
        f"- Checks: {row['checks']}, failing: {row['failing']}\n"
        f"- Governing: {row['governing']} (utilisation {row['utilisation']})\n"
        f"- Decision: {row['decision']}\n",
    )
    return result(
        summary={
            "decision": row["decision"],
            "checks": row["checks"],
            "failing": failing,
            "logPath": str(path),
        },
        tables=[
            table(
                "Serviceability sign-off",
                [
                    ("reviewer", "Reviewer"),
                    ("checks", "Checks"),
                    ("failing", "Failing"),
                    ("governing", "Governing check"),
                    ("utilisation", "Utilisation"),
                    ("decision", "Decision"),
                ],
                [row],
            )
        ],
        notes=notes,
    )


@feature(
    "femServiceability.serviceabilityReport",
    "Serviceability Report",
    part="fem",
    fields=[],
    requires_project=True,
)
def serviceability_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the lateral service checks with their limits, and the peak displacement and drift
    of every load case, as a Markdown report."""
    out_dir, model_path = require_results(ctx)
    response = story_results.view(out_dir, model_path)
    try:
        checks, notes = story_results.wind_service(response)
    except FeatureInputError as error:
        checks, notes = [], [f"No service check in this report. {error}"]

    def peak(case: dict[str, Any], *keys: str) -> float | None:
        found = [abs(lv[k]) for lv in case["levels"] for k in keys if k in lv]
        return max(found, default=None)

    def shown(value: float | None, form: str) -> str:
        return "-" if value is None else format(value, form)

    rows = [
        {
            "case": c["label"],
            "uxMm": peak(c, "maxUxMm"),
            "uyMm": peak(c, "maxUyMm"),
            "drift": peak(c, "driftX", "driftY"),
        }
        for c in response["cases"]
    ]
    lines = ["# Serviceability Report", "", "## Lateral service checks", ""]
    if checks:
        lines += [
            "| Check | Service combination | Direction | Storey | Ratio | Limit | Utilisation | OK |",
            "|---|---|---|---|---|---|---|---|",
            *(
                f"| {r['check']} | {r['combination']} | {r['direction']} | {r['storey']} "
                f"| {shown(r['demand'], '.5f')} | {shown(r['limit'], '.5f')} "
                f"| {shown(r['utilisation'], '.3f')} "
                f"| {'-' if r['ok'] is None else 'OK' if r['ok'] else 'Fail'} |"
                for r in checks
            ),
            "",
        ]
    lines += [
        *notes,
        "",
        "## Peak displacements and drifts per load case (no factors)",
        "",
        "| Case | Peak Ux [mm] | Peak Uy [mm] | Peak drift |",
        "|---|---|---|---|",
        *(
            f"| {r['case']} | {shown(r['uxMm'], '.2f')} | {shown(r['uyMm'], '.2f')} "
            f"| {shown(r['drift'], '.5f')} |"
            for r in rows
        ),
    ]
    path = export_fem_file(ctx, "serviceability-report.md", "\n".join(lines) + "\n")
    summary: dict[str, Any] = {"casesReported": len(rows), "checks": len(checks)}
    if checks:
        summary["failing"] = sum(r["ok"] is False for r in checks)
        summary["maxUtilisation"] = story_results.worst(checks)["utilisation"]
    return result(
        summary={**summary, "reportPath": str(path)},
        tables=[
            *(
                [table("Lateral service checks", story_results.WIND_SERVICE_COLUMNS, checks)]
                if checks
                else []
            ),
            table(
                "Peak values per load case",
                [
                    ("case", "Case"),
                    ("uxMm", "Peak Ux", "mm"),
                    ("uyMm", "Peak Uy", "mm"),
                    ("drift", "Peak Drift"),
                ],
                rows,
            ),
        ],
        notes=[*notes, f"Report written to {path}"],
    )
