"""Pushover - Performance Levels tab: IO/LS/CP drift/strain limits, member checks, ADRS capacity spectrum, and reports."""

from __future__ import annotations

from typing import Any

import numpy as np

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
    CURVE,
    DRIFT_COLUMNS,
    DRIFT_FIELDS,
    DRIFT_NOTE,
    LEVEL_NAMES,
    MEMBER,
    STEP,
    TARGET_COLUMNS,
    PushoverRun,
    bilinear_window,
    check_summary,
    curve_input,
    drift_level,
    drift_levels,
    markdown,
    member_checks,
    of_member,
    passes,
    performance_levels,
    pushover_run,
    pushover_runs,
    storey_drifts,
    target_rows,
    warnings,
    worst_storey,
)
from saengine.features.fem_common import export_fem_file, format_json

OBJECTIVE = [("IO", "Immediate Occupancy"), ("LS", "Life Safety"), ("CP", "Collapse Prevention")]


def _objective_checks(
    ctx: FeatureContext, runs: list[PushoverRun], objective: str
) -> tuple[list[list[dict[str, Any]]], str]:
    """The member checks of every run at the target against the objective's limits, and what
    those limits are: a pack with one set of limits has none of its own for each level."""
    level = objective if objective in {lv for lv, _ in performance_levels(ctx)} else ""
    note = (
        f"Members are checked against the code pack's {objective} limits."
        if level
        else "The code pack in force has one set of member limits, the same for every level."
    )
    return [member_checks(ctx, run, run.judged, level) for run in runs], note


def _level_rows(runs: list[PushoverRun], limits: dict[str, float]) -> list[dict[str, Any]]:
    """Per run and level its largest storey drift at the target against the limit entered."""
    rows = []
    for run in runs:
        worst = worst_storey(storey_drifts(run, run.judged))
        for k, limit in limits.items():
            over = worst["driftPct"] > 100 * limit
            rows.append(
                {
                    "case": run.code,
                    "level": f"{LEVEL_NAMES[k]} ({k})",
                    "storey": worst["storey"],
                    "observed": worst["driftPct"],
                    "limit": 100 * limit,
                    "ratio": worst["driftPct"] / (100 * limit),
                    "status": "EXCEEDED"
                    if over
                    else "PASS"
                    if run.reached
                    else "Target not reached"
                    if run.target_mm is not None
                    else "No target displacement",
                }
            )
    return rows


LEVEL_COLUMNS = [
    ("case", "Case"),
    ("level", "Level"),
    ("storey", "Storey"),
    ("observed", "Largest storey drift", "%"),
    ("limit", "Limit", "%"),
    ("ratio", "Demand/limit"),
    ("status", "Status"),
]


@feature(
    "femPushoverPerformance.levelLimits",
    "Level Limits",
    part="fem",
    fields=[
        number("ioDrift", "Immediate Occupancy (IO) drift", 0.010, min=0.001, max=0.05),
        number("lsDrift", "Life Safety (LS) drift", 0.020, min=0.002, max=0.08),
        number("cpDrift", "Collapse Prevention (CP) drift", 0.040, min=0.005, max=0.12),
    ],
    requires_project=False,
)
def level_limits(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List inter-storey drift thresholds for IO, LS, and CP performance levels."""
    rows = [
        {
            "level": f"{LEVEL_NAMES[k]} ({k})",
            "driftLimit": values[key],
            "pctHeight": values[key] * 100.0,
        }
        for k, key in (("IO", "ioDrift"), ("LS", "lsDrift"), ("CP", "cpDrift"))
    ]
    return result(
        summary={
            "ioLimit": values["ioDrift"],
            "lsLimit": values["lsDrift"],
            "cpLimit": values["cpDrift"],
        },
        tables=[
            table(
                "Performance level drift limits",
                [("level", "Level"), ("driftLimit", "Ratio"), ("pctHeight", "% Height", "%")],
                rows,
            )
        ],
        notes=[DRIFT_NOTE, "Level Summary compares them with the pushover."],
    )


@feature(
    "femPushoverPerformance.rotationLimits",
    "Rotation Limits",
    part="fem",
    fields=[
        number("ioRotRad", "IO plastic rotation limit", 0.005, unit="rad", min=0.0005),
        number("lsRotRad", "LS plastic rotation limit", 0.015, unit="rad", min=0.001),
        number("cpRotRad", "CP plastic rotation limit", 0.025, unit="rad", min=0.001),
    ],
    requires_project=False,
)
def rotation_limits(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Set plastic hinge chord rotation limits for IO, LS, and CP acceptance."""
    rows = [
        {"level": "IO", "limitRad": values["ioRotRad"]},
        {"level": "LS", "limitRad": values["lsRotRad"]},
        {"level": "CP", "limitRad": values["cpRotRad"]},
    ]
    return result(
        summary={
            "ioRad": values["ioRotRad"],
            "lsRad": values["lsRotRad"],
            "cpRad": values["cpRotRad"],
        },
        tables=[
            table(
                "Plastic rotation acceptance limits",
                [("level", "Level"), ("limitRad", "θp Limit", "rad")],
                rows,
            )
        ],
        notes=["Applied to frame chord rotations exceeding yield rotation."],
    )


@feature(
    "femPushoverPerformance.storeyDriftLimits",
    "Storey Drift Limits",
    part="fem",
    fields=[
        number("operationalLimit", "Operational drift limit", 0.005, min=0.001),
        number("lifeSafetyLimit", "Life Safety drift limit", 0.020, min=0.002),
    ],
    requires_project=False,
)
def storey_drift_limits(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List the inter-storey drift thresholds of two levels."""
    rows = [
        {"level": "Operational", "transientDrift": values["operationalLimit"]},
        {"level": "Life Safety", "transientDrift": values["lifeSafetyLimit"]},
    ]
    return result(
        summary={
            "operationalLimit": values["operationalLimit"],
            "lifeSafetyLimit": values["lifeSafetyLimit"],
        },
        tables=[
            table(
                "Storey drift thresholds",
                [("level", "Level"), ("transientDrift", "Drift ratio")],
                rows,
            )
        ],
        notes=[DRIFT_NOTE, "A pushover gives no residual drift."],
    )


@feature(
    "femPushoverPerformance.customLevel",
    "Custom Level",
    part="fem",
    fields=[
        text("name", "Custom level name", "Damage Control"),
        number("driftLimit", "Drift threshold", 0.015, min=0.001, max=0.10),
        number(
            "concreteStrain", "Core concrete compression strain limit", 0.008, min=0.001, max=0.03
        ),
        number("steelStrain", "Rebar tensile strain limit", 0.030, min=0.002, max=0.10),
    ],
    requires_project=False,
)
def custom_level(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Define a custom project performance objective with drift and material strain limits."""
    rows = [
        {"criterion": "Name", "value": values["name"]},
        {"criterion": "Drift ratio limit", "value": str(values["driftLimit"])},
        {"criterion": "Concrete strain limit", "value": str(values["concreteStrain"])},
        {"criterion": "Rebar tensile strain limit", "value": str(values["steelStrain"])},
    ]
    return result(
        summary={
            "name": values["name"],
            "driftLimit": values["driftLimit"],
            "steelStrainLimit": values["steelStrain"],
        },
        tables=[
            table(
                "Custom performance level", [("criterion", "Criterion"), ("value", "Limit")], rows
            )
        ],
        notes=["Allows owner-defined damage-control acceptance criteria."],
    )


@feature(
    "femPushoverPerformance.assignLevel",
    "Assign Level",
    part="fem",
    fields=[select("targetLevel", "Target performance objective", OBJECTIVE, "LS")],
    requires_project=True,
)
def assign_level(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check the members of every pushover against the limits of a performance objective."""
    runs = pushover_runs(ctx)
    checks, note = _objective_checks(ctx, runs, values["targetLevel"])
    rows = [
        {
            "case": run.code,
            "assignedObjective": values["targetLevel"],
            "at": run.where(run.judged),
            **check_summary(found),
            "ok": passes([run], found, every_hazard=False),
        }
        for run, found in zip(runs, checks, strict=True)
    ]
    return result(
        summary={
            "targetLevel": values["targetLevel"],
            "pushoverCases": len(rows),
            "failed": sum(r["failed"] for r in rows),
        },
        tables=[
            table(
                f"Members against {values['targetLevel']}",
                [
                    ("case", "Case"),
                    ("assignedObjective", "Objective"),
                    ("at", "Checked at"),
                    ("checked", "Checks made"),
                    ("failed", "Over the limit"),
                    ("notCovered", "Not covered by the limits"),
                    ("worstRatio", "Worst demand/limit"),
                    ("worstMember", "Worst member"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[note, "The objective is used here only; the project keeps its own settings."],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.checkMembers",
    "Check Members",
    part="fem",
    fields=[CASES, MEMBER],
    requires_project=True,
)
def check_members(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Every member of every pushover at the target displacement against the code pack's limits."""
    runs = pushover_runs(ctx, values["case"])
    rows = [r for run in runs for r in member_checks(ctx, run, run.judged)]
    rows = of_member(rows, values["memberId"])
    return result(
        summary={
            "casesChecked": len(runs),
            **check_summary(rows),
            "passes": passes(runs, rows, every_hazard=not values["memberId"].strip()),
        },
        tables=[table("Member acceptance", CHECK_COLUMNS, rows)],
        notes=[f"{run.label}: at {run.where(run.judged)}." for run in runs],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.flagExceedance",
    "Flag Exceedance",
    part="fem",
    fields=[
        number("driftThreshold", "Exceedance drift threshold", 0.020, min=0.0001),
        CASES,
        STEP,
    ],
    requires_project=True,
)
def flag_exceedance(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The storeys whose drift is above a threshold at a step of the pushovers."""
    thr = 100 * values["driftThreshold"]
    runs = pushover_runs(ctx, values["case"])
    every = [r for run in runs for r in storey_drifts(run, run.step_of(values["step"]))]
    flagged = [{**r, "ratio": r["driftPct"] / thr} for r in every if r["driftPct"] > thr]
    worst = worst_storey(every)
    return result(
        summary={
            "thresholdPct": thr,
            "exceedances": len(flagged),
            "maxDriftPct": worst["driftPct"],
            "worstStorey": f"{worst['storey']} ({worst['case']})",
        },
        tables=[
            table(
                "Storeys above the threshold", [*DRIFT_COLUMNS, ("ratio", "Drift/limit")], flagged
            )
        ],
        notes=[
            *(f"{run.label}: at {run.where(run.step_of(values['step']))}." for run in runs),
            "The threshold is entered here; it is not a value of the code pack.",
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.levelSummary",
    "Level Summary",
    part="fem",
    fields=DRIFT_FIELDS,
    requires_project=True,
)
def level_summary(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The largest storey drift at the target displacement against IO, LS and CP limits."""
    runs = pushover_runs(ctx)
    rows = _level_rows(runs, drift_levels(values))
    worst = max(rows, key=lambda r: r["observed"])
    return result(
        summary={
            "case": worst["case"],
            "worstStorey": worst["storey"],
            "maxStoreyDriftPct": worst["observed"],
            "passing": sum(1 for r in rows if r["status"] == "PASS"),
            "exceeded": sum(1 for r in rows if r["status"] == "EXCEEDED"),
        },
        tables=[table("Performance levels by storey drift", LEVEL_COLUMNS, rows)],
        notes=[*(f"{run.label}: at {run.where(run.judged)}." for run in runs), DRIFT_NOTE],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.performanceReport",
    "Performance Report",
    part="fem",
    fields=DRIFT_FIELDS,
    requires_project=True,
)
def performance_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write the performance levels and the members over their limits to Markdown."""
    runs = pushover_runs(ctx)
    levels = _level_rows(runs, drift_levels(values))
    lines = [
        "# Pushover performance",
        "",
        *markdown(TARGET_COLUMNS, target_rows(runs)),
        "",
        "## Performance levels by storey drift",
        "",
        DRIFT_NOTE,
        "",
        *markdown(LEVEL_COLUMNS, levels),
    ]
    for run in runs:
        checks = member_checks(ctx, run, run.judged)
        found = check_summary(checks)
        failed = [r for r in checks if r["ok"] is False]
        lines += [
            "",
            f"## Members, {run.label}",
            "",
            (
                f"At {run.where(run.judged)}: {found['failed']} of {found['checked']} checks "
                f"are over their limits; the governing one is {found['worstMember']}."
            ),
            "",
            *markdown(CHECK_COLUMNS, failed or checks[:1]),
            "",
            *(f"- {w}" for w in run.warnings),
        ]
    path = export_fem_file(ctx, "pushover-performance-report.md", "\n".join(lines).rstrip() + "\n")
    return result(
        summary={"cases": len(runs), "reportPath": str(path)},
        tables=[table("Performance levels by storey drift", LEVEL_COLUMNS, levels)],
        notes=[f"Report exported to {path}", DRIFT_NOTE],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.damageMap",
    "Damage Map",
    part="fem",
    fields=[*DRIFT_FIELDS, CASE],
    requires_project=True,
)
def damage_map(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The yielded members and the damage state of every step of a pushover."""
    run = pushover_run(ctx, values)
    limits = drift_levels(values)
    rows = []
    for i in range(run.last + 1):
        worst = worst_storey(storey_drifts(run, i))
        done = run.yielded(i)
        level = drift_level(worst["driftPct"] / 100, limits)
        rows.append(
            {
                "step": i,
                "dispMm": float(run.disp[i]),
                "driftPct": worst["driftPct"],
                "storey": worst["storey"],
                "yielded": len(done),
                "damageState": level if done or level != "IO" else "no member yields",
            }
        )
    return result(
        summary={
            "case": run.label,
            "stepsMapped": len(rows),
            "finalState": rows[-1]["damageState"],
            "yieldedEnds": rows[-1]["yielded"],
        },
        tables=[
            table(
                f"Damage along the push, {run.label}",
                [
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("driftPct", "Largest storey drift", "%"),
                    ("storey", "at"),
                    ("yielded", "Member ends yielded"),
                    ("damageState", "State by drift"),
                ],
                rows,
            ),
            table(
                "Yielded member ends at the last step",
                [
                    ("hinge", "Hinge"),
                    ("component", "Component"),
                    ("step", "Since step"),
                    ("dispMm", "Roof Δ", "mm"),
                ],
                [
                    {
                        "hinge": e.label,
                        "component": COMPONENT.get(e.hinge.component, e.hinge.component),
                        "step": e.step,
                        "dispMm": float(e.disp),
                    }
                    for e in sorted(run.yielded(run.last), key=lambda e: e.disp)
                ],
            ),
        ],
        notes=[DRIFT_NOTE, "Status Color Map gives the state of every member."],
        problems=run.warnings,
    )


@feature(
    "femPushoverPerformance.complianceSummary",
    "Compliance Summary",
    part="fem",
    fields=[
        select("objective", "Required performance level", OBJECTIVE, "LS"),
        *DRIFT_FIELDS,
    ],
    requires_project=True,
)
def compliance_summary(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Whether the storeys and the members meet the performance level at the target."""
    objective = values["objective"]
    runs = pushover_runs(ctx)
    limit = 100 * drift_levels(values)[objective]
    checks, note = _objective_checks(ctx, runs, objective)
    rows = []
    for run, found in zip(runs, checks, strict=True):
        worst = worst_storey(storey_drifts(run, run.judged))
        members = passes([run], found, every_hazard=False)
        over = worst["driftPct"] > limit
        rows.append(
            {
                "case": run.code,
                "objective": objective,
                "achievedDrift": worst["driftPct"],
                "limitDrift": limit,
                "storey": worst["storey"],
                "failed": check_summary(found)["failed"],
                "worstRatio": check_summary(found)["worstRatio"],
                "worstMember": check_summary(found)["worstMember"],
                "targetReached": run.reached,
                "compliant": False if over or members is False else members,
            }
        )
    states = [r["compliant"] for r in rows]
    return result(
        summary={
            "objective": objective,
            "compliant": False if False in states else (None if None in states else True),
            "driftUtilisation": max(r["achievedDrift"] for r in rows) / limit,
        },
        tables=[
            table(
                f"Compliance with {LEVEL_NAMES[objective]}",
                [
                    ("case", "Case"),
                    ("objective", "Objective"),
                    ("achievedDrift", "Largest storey drift", "%"),
                    ("limitDrift", "Limit", "%"),
                    ("storey", "Storey"),
                    ("failed", "Members over the limit"),
                    ("worstRatio", "Worst demand/limit"),
                    ("worstMember", "Worst member"),
                    ("targetReached", "Target reached"),
                    ("compliant", "Compliant"),
                ],
                rows,
            )
        ],
        notes=[
            note,
            DRIFT_NOTE,
            "Compliant stays empty when the push ended before its target displacement.",
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.exportAssessment",
    "Export Assessment",
    part="fem",
    fields=[text("filename", "JSON filename", "performance-assessment.json"), *DRIFT_FIELDS],
    requires_project=True,
)
def export_assessment(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the target, storey drifts, level and member checks of every pushover to JSON."""
    limits = drift_levels(values)
    runs = pushover_runs(ctx)
    rows, assessed = [], []
    for run, target in zip(runs, target_rows(runs), strict=True):
        drifts = storey_drifts(run, run.judged)
        worst = worst_storey(drifts)
        checks = member_checks(ctx, run, run.judged)
        row = {
            "name": run.label,
            "steps": run.last,
            "maxShearKn": target["maxShearKn"],
            "peakDriftPct": worst["driftPct"],
            "storey": worst["storey"],
            "performanceLevel": drift_level(worst["driftPct"] / 100, limits),
            "targetReached": run.reached,
            **check_summary(checks),
        }
        rows.append(row)
        assessed.append(
            {
                **row,
                "target": target,
                "storeyDrifts": drifts,
                "members": checks,
                "notes": run.warnings,
            }
        )
    payload = {"driftLimits": limits, "runs": assessed}
    path = export_fem_file(
        ctx, values["filename"].strip() or "performance-assessment.json", format_json(payload)
    )
    worst_run = max(rows, key=lambda r: r["peakDriftPct"])
    return result(
        summary={
            "runsExported": len(rows),
            "governingCase": worst_run["name"],
            "governingLevel": worst_run["performanceLevel"],
            "exportPath": str(path),
        },
        tables=[
            table(
                "Exported performance assessment",
                [
                    ("name", "Case"),
                    ("steps", "Steps"),
                    ("maxShearKn", "V max", "kN"),
                    ("peakDriftPct", "Largest storey drift", "%"),
                    ("storey", "Storey"),
                    ("performanceLevel", "Level by drift"),
                    ("targetReached", "Target reached"),
                    ("failed", "Members over the limit"),
                    ("worstRatio", "Worst demand/limit"),
                ],
                rows,
            )
        ],
        notes=[f"Exported to {path}", DRIFT_NOTE],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.capacitySpectrum",
    "Capacity Spectrum",
    part="fem",
    fields=[
        CURVE,
        number(
            "modalWeightKn",
            "Effective first-mode weight W1* (0 = of the run)",
            0.0,
            unit="kN",
            min=0.0,
        ),
        number(
            "pf1",
            "Modal participation factor Γ1·φ_roof (0 = of the run)",
            0.0,
            min=0.0,
            max=2.0,
        ),
        CASE,
    ],
    requires_project=False,
)
def capacity_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Convert a pushover curve into a capacity spectrum (Sa against Sd)."""
    disp, shear, run = curve_input(ctx, values)
    weight, pf1 = values["modalWeightKn"], values["pf1"]
    if weight <= 0 or pf1 <= 0:
        run = run or pushover_run(ctx, values)
        w, phi = np.asarray(run.first["weights"]), np.asarray(run.first["shape"])
        weight = weight or float(np.sum(w * phi) ** 2 / np.sum(w * phi**2)) / 1e3
        pf1 = pf1 or float(run.first["C0"])
    rows = [
        {"dispMm": float(d), "shearKn": float(v), "sdMm": float(d) / pf1, "saG": float(v) / weight}
        for d, v in zip(disp, shear, strict=True)
    ]
    return result(
        summary={
            "points": len(rows),
            "peakSaG": max(r["saG"] for r in rows),
            "maxSdMm": max(r["sdMm"] for r in rows),
            "modalWeightKn": weight,
            "participation": pf1,
        },
        tables=[
            table(
                "Capacity spectrum (Sa against Sd)",
                [
                    ("dispMm", "Roof Δ", "mm"),
                    ("shearKn", "V", "kN"),
                    ("sdMm", "Sd", "mm"),
                    ("saG", "Sa", "g"),
                ],
                rows,
            )
        ],
        notes=[
            f"{run.label}: weight and participation of the shape of the first increment."
            if run
            else "The curve entered.",
            "Sd = Δ_roof / (Γ1 φ_roof) and Sa = V / W1*.",
        ],
        problems=run.warnings if run else [],
    )


@feature(
    "femPushoverPerformance.bilinearFitting",
    "Bilinear Fitting",
    part="fem",
    fields=[
        CURVE,
        number("targetDispMm", "Target displacement (0 = of the run)", 0.0, unit="mm", min=0.0),
        CASE,
    ],
    requires_project=False,
)
def bilinear_fitting(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Fit an equal-energy bilinear curve to the curve of a pushover, or one entered."""
    fit, notes = bilinear_window(ctx, values)
    return result(
        summary={k: fit[k] for k in ("vyKn", "dyMm", "keKnPerM")},
        tables=[
            table(
                "Fitted bilinear parameters",
                [
                    ("vyKn", "Vy", "kN"),
                    ("dyMm", "dy", "mm"),
                    ("keKnPerM", "Ke", "kN/m"),
                    ("vtKn", "Vt", "kN"),
                    ("targetDispMm", "Fitted to", "mm"),
                ],
                [fit],
            )
        ],
        notes=notes,
    )


_COLOURS = {
    "elastic": "#94A3B8",
    "yielded": "#22C55E",
    "over the limit": "#EF4444",
    "not covered": "#CBD5E1",
}


@feature(
    "femPushoverPerformance.concreteStrain",
    "Concrete Strain",
    part="fem",
    fields=[
        number("extremeStrain", "Observed core concrete compressive strain", 0.0045, min=0.0),
        number("confinementLimit", "Confined crushing strain εcu", 0.012, min=0.002),
    ],
    requires_project=False,
)
def concrete_strain(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Monitor extreme fiber concrete compressive strain against confined crushing limit."""
    dcr = values["extremeStrain"] / values["confinementLimit"]
    rows = [
        {
            "observedStrain": values["extremeStrain"],
            "limitStrain": values["confinementLimit"],
            "dcr": dcr,
            "ok": dcr <= 1.0,
        }
    ]
    return result(
        summary={"strainDcr": dcr, "passes": dcr <= 1.0},
        tables=[
            table(
                "Concrete compressive strain check",
                [("observedStrain", "εc"), ("limitStrain", "εcu"), ("dcr", "DCR"), ("ok", "OK")],
                rows,
            )
        ],
        notes=["Core concrete crushing capacity increases with volumetric hoop confinement."],
    )


@feature(
    "femPushoverPerformance.rebarStrain",
    "Rebar Strain",
    part="fem",
    fields=[
        number("tensileStrain", "Observed rebar tensile strain", 0.022, min=0.0),
        number("limitStrain", "Performance tensile strain limit", 0.050, min=0.002),
    ],
    requires_project=False,
)
def rebar_strain(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate longitudinal reinforcing bar tensile strain against low-cycle fracture/buckling limits."""
    dcr = values["tensileStrain"] / values["limitStrain"]
    rows = [
        {
            "observedStrain": values["tensileStrain"],
            "limitStrain": values["limitStrain"],
            "dcr": dcr,
            "ok": dcr <= 1.0,
        }
    ]
    return result(
        summary={"steelStrainDcr": dcr, "passes": dcr <= 1.0},
        tables=[
            table(
                "Rebar tensile strain check",
                [("observedStrain", "εs"), ("limitStrain", "εs,lim"), ("dcr", "DCR"), ("ok", "OK")],
                rows,
            )
        ],
        notes=[
            "Limits tensile strain to prevent low-cycle fatigue fracture and bar buckling on reversal."
        ],
    )


@feature(
    "femPushoverPerformance.sectionDuctility",
    "Section Ductility",
    part="fem",
    fields=[
        number("phiYieldPerM", "Yield curvature φy", 0.008, unit="1/m", min=0.0005),
        number("phiUltPerM", "Ultimate curvature φu", 0.056, unit="1/m", min=0.001),
    ],
    requires_project=False,
)
def section_ductility(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute cross-section curvature ductility ratio μ_φ = φu / φy."""
    mu_phi = values["phiUltPerM"] / values["phiYieldPerM"]
    rows = [
        {"phiY": values["phiYieldPerM"], "phiU": values["phiUltPerM"], "curvatureDuctility": mu_phi}
    ]
    return result(
        summary={"curvatureDuctility": mu_phi},
        tables=[
            table(
                "Section curvature ductility",
                [("phiY", "φy", "1/m"), ("phiU", "φu", "1/m"), ("curvatureDuctility", "μ_φ")],
                rows,
            )
        ],
        notes=["Curvature ductility μ_φ governs local hinge rotational capacity."],
    )


@feature(
    "femPushoverPerformance.statusColorMap",
    "Status Color Map",
    part="fem",
    fields=[CASE, STEP],
    requires_project=True,
)
def status_color_map(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The state and colour of every member at a step of a pushover."""
    run = pushover_run(ctx, values)
    step = run.step_of(values["step"])
    colours = dict(_COLOURS)
    levels = [lv for lv, _ in performance_levels(ctx)]
    for lv, colour in zip(levels, ("#22C55E", "#F59E0B", "#EF4444"), strict=False):
        colours[lv] = colour
    if levels:
        colours[f">{levels[-1]}"] = "#7F1D1D"
    rows = [
        {
            "hinge": f"{r['member']} {r['end']}",
            "band": r["state"],
            "hex": colours.get(r["state"], "#7F1D1D"),
            "ratio": r["ratio"],
        }
        for r in member_checks(ctx, run, step)
    ]
    bands: dict[str, dict[str, Any]] = {}
    for r in rows:
        bands.setdefault(r["band"], {"band": r["band"], "hex": r["hex"], "count": 0})["count"] += 1
    return result(
        summary={
            "case": run.label,
            "at": run.where(step),
            "bands": len(bands),
            **{b["band"]: b["count"] for b in bands.values()},
        },
        tables=[
            table(
                f"States at {run.where(step)}, {run.label}",
                [("band", "State"), ("hex", "Colour"), ("count", "Members")],
                list(bands.values()),
            ),
            table(
                "Colour of every member",
                [
                    ("hinge", "Member and end"),
                    ("band", "State"),
                    ("hex", "Colour"),
                    ("ratio", "Demand/limit"),
                ],
                rows,
            ),
        ],
        notes=["States by the limits of the code pack in force."],
        problems=run.warnings,
    )


@feature(
    "femPushoverPerformance.exceedanceFilter",
    "Exceedance Filter",
    part="fem",
    fields=[number("minRatio", "Minimum demand/limit", 0.85, min=0.0), CASES],
    requires_project=True,
)
def exceedance_filter(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members whose demand over limit at the target displacement is above a ratio."""
    runs = pushover_runs(ctx, values["case"])
    every = [r for run in runs for r in member_checks(ctx, run, run.judged)]
    rows = [
        r
        for r in every
        if r["ok"] is False or (r["ratio"] is not None and r["ratio"] >= values["minRatio"])
    ]
    found = check_summary(every)
    return result(
        summary={
            "minRatio": values["minRatio"],
            "flaggedItems": len(rows),
            "worstRatio": found["worstRatio"],
            "worstMember": found["worstMember"],
        },
        tables=[table("Members above the ratio", CHECK_COLUMNS, rows)],
        notes=[
            *(f"{run.label}: at {run.where(run.judged)}." for run in runs),
            *([] if rows else ["No member reaches this ratio."]),
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverPerformance.limitCurves",
    "Limit Curves",
    part="fem",
    fields=[
        number(
            "buildingHeightM",
            "Height of the control point (0 = of the model)",
            0.0,
            unit="m",
            min=0.0,
        ),
        *DRIFT_FIELDS,
    ],
    requires_project=True,
)
def limit_curves(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The roof displacement of the IO, LS and CP limits on every capacity curve."""
    runs = pushover_runs(ctx)
    limits = drift_levels(values)
    rows = []
    for run in runs:
        height = values["buildingHeightM"] or run.height
        for k, drift in limits.items():
            at = 1e3 * drift * height
            inside = at <= run.disp[-1]
            rows.append(
                {
                    "case": run.code,
                    "level": f"{k} ({100 * drift:g} % of {height:g} m)",
                    "limitDispMm": at,
                    "shearKn": float(np.interp(at, run.disp, run.shear)) if inside else None,
                    "targetMm": run.target_mm,
                    "reached": bool(inside),
                }
            )
    return result(
        summary={
            "cases": len(runs),
            "heightM": values["buildingHeightM"] or runs[0].height,
            "lsLimitMm": rows[1]["limitDispMm"],
        },
        tables=[
            table(
                "Drift limits on the capacity curves",
                [
                    ("case", "Case"),
                    ("level", "Level"),
                    ("limitDispMm", "Roof Δ at the limit", "mm"),
                    ("shearKn", "V there", "kN"),
                    ("targetMm", "Target δt", "mm"),
                    ("reached", "Curve reaches it"),
                ],
                rows,
            )
        ],
        notes=[DRIFT_NOTE],
        problems=warnings(runs),
    )
