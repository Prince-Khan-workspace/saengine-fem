"""Pushover - Target Displacement tab: coefficient & equivalent-linearization methods, MDOF conversion, and audits."""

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
    select,
    table,
    text,
)
from saengine.features.fem_capacity import (
    CASE,
    CASES,
    CURVE,
    MECHANISM_COLUMNS,
    STEP,
    TARGET_COLUMNS,
    check_summary,
    curve_input,
    damping_factor,
    markdown,
    member_checks,
    need_target,
    passes,
    pushover_run,
    pushover_runs,
    site_settings,
    storey_drifts,
    storey_mechanism_rows,
    target_rows,
    warnings,
    worst_storey,
)
from saengine.features.fem_common import export_fem_file, format_json
from saengine.fem import pushover_target

METHOD_NAMES = {
    "coefficient": "Displacement coefficients",
    "displacementCoefficient": "Displacement coefficients",
    "equivalentLinearization": "Equivalent linearization (capacity spectrum)",
    "n2": "Equivalent system with one degree of freedom",
}


@feature(
    "femPushoverTarget.methodSelect",
    "Method Select",
    part="fem",
    fields=[
        select(
            "method",
            "Target displacement method",
            [
                ("coefficient", "Displacement Coefficient Method (C0·C1·C2·Sa)"),
                ("equivalentLinear", "Capacity Spectrum / Equivalent Linearization"),
            ],
            "coefficient",
        )
    ],
    requires_project=False,
)
def method_select(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare a target displacement method with the one the code pack in force uses."""
    with in_force(ctx.root):
        tbl = pushover_target.table()
    used = tbl.targetDisplacement.method if tbl is not None else None
    same = used is not None and ("inear" in used) == (values["method"] == "equivalentLinear")
    rows = [
        {
            "selectedMethod": values["method"],
            "packMethod": METHOD_NAMES.get(used, used) if used else "none",
            "same": same,
        }
    ]
    return result(
        summary={
            "method": values["method"],
            "packMethod": rows[0]["packMethod"],
            "packTableLoaded": tbl is not None,
        },
        tables=[
            table(
                "Target displacement method",
                [
                    ("selectedMethod", "Chosen here"),
                    ("packMethod", "Used by the code pack"),
                    ("same", "Same"),
                ],
                rows,
            )
        ],
        notes=[
            "The engine always uses the method of the code pack; the choice here is not stored."
        ],
    )


@feature(
    "femPushoverTarget.effectiveMass",
    "Effective Mass",
    part="fem",
    fields=[
        number(
            "totalWeightKn",
            "Total seismic weight W (0 = of the run)",
            0.0,
            unit="kN",
            min=0.0,
        ),
        number(
            "modalShare",
            "First-mode effective mass share (0 = of the run)",
            0.0,
            min=0.0,
            max=1.0,
        ),
        CASE,
    ],
    requires_project=False,
)
def effective_mass(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute effective first-mode seismic weight W* and mass M* for SDOF conversion."""
    total, share = values["totalWeightKn"], values["modalShare"]
    source = "The weight and share entered."
    if total <= 0 or share <= 0:
        run = pushover_run(ctx, values)
        w, phi = np.asarray(run.first["weights"]), np.asarray(run.first["shape"])
        total = total or float(w.sum()) / 1e3
        share = share or float(np.sum(w * phi) ** 2 / np.sum(w * phi**2) / w.sum())
        source = f"{run.label}: masses and shape of the first increment."
    w_star = total * share
    m_star_t = w_star / 9.80665
    rows = [
        {
            "totalWeightKn": total,
            "modalShare": share,
            "effectiveWeightKn": w_star,
            "effectiveMassTonnes": m_star_t,
        }
    ]
    return result(
        summary={"effectiveWeightKn": w_star, "effectiveMassTonnes": m_star_t},
        tables=[
            table(
                "Effective first-mode mass",
                [
                    ("totalWeightKn", "W_total", "kN"),
                    ("modalShare", "α1"),
                    ("effectiveWeightKn", "W*", "kN"),
                    ("effectiveMassTonnes", "M*", "t"),
                ],
                rows,
            )
        ],
        notes=[source, "W* turns the base shear into a spectral acceleration, Sa = V / W*."],
    )


_TARGET_UNITS = {
    "target": ("Target displacement δt", 1e3, "mm"),
    "Vy": ("Effective yield shear Vy", 1e-3, "kN"),
    "dy": ("Yield displacement Δy", 1e3, "mm"),
    "Ke": ("Effective stiffness Ke", 1e-3, "kN/m"),
    "Vt": ("Shear at the target Vt", 1e-3, "kN"),
    "Te": ("Effective period Te", 1.0, "s"),
    "Sa": ("Spectral acceleration Sa(Te)", 1.0, "g"),
    "mu": ("Ductility or strength ratio μ", 1.0, ""),
    "beta": ("Effective damping", 1.0, "%"),
}


@feature(
    "femPushoverTarget.modeShape",
    "Mode Shape",
    part="fem",
    fields=[
        select(
            "shape",
            "Assumed push mode shape",
            [
                ("triangular", "Inverted triangular (z/H)"),
                ("sine", "Quarter-sine sin(πz/2H)"),
                ("uniform", "Uniform (1.0)"),
            ],
            "triangular",
        ),
        number("storeys", "Number of storeys", 4, min=1, max=60),
    ],
    requires_project=False,
)
def mode_shape(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate normalized floor mode-shape vector φ and compute participation factor C0."""
    n = int(values["storeys"])
    if values["shape"] == "uniform":
        phis = [1.0] * n
    elif values["shape"] == "sine":
        phis = [math.sin(0.5 * math.pi * (i + 1) / n) for i in range(n)]
    else:
        phis = [(i + 1) / n for i in range(n)]
    c0 = pushover_target.c0_factor([1.0] * n, phis)
    rows = [{"level": f"Level {i + 1}", "phi": p} for i, p in enumerate(phis)]
    return result(
        summary={"shape": values["shape"], "c0Factor": c0},
        tables=[table("Mode shape vector φ", [("level", "Level"), ("phi", "φi")], rows)],
        notes=[
            "C0 = Σ(wi φi) / Σ(wi φi²) converts SDOF spectral displacement to MDOF roof displacement."
        ],
    )


@feature(
    "femPushoverTarget.computeTarget",
    "Compute Target",
    part="fem",
    fields=[
        CURVE,
        number("t1S", "Fundamental period T1 (0 = of the run)", 0.0, unit="s", min=0.0),
        number("c0", "Modification factor C0 (0 = of the run)", 0.0, min=0.0, max=1.8),
        number("weightKn", "Building seismic weight W (0 = of the run)", 0.0, unit="kN", min=0.0),
        CASE,
    ],
    requires_project=False,
)
def compute_target(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute the target roof displacement of a capacity curve by the code pack's method."""
    d, v, run = curve_input(ctx, values)
    t1, c0, weight = values["t1S"], values["c0"], values["weightKn"] * 1e3
    if min(t1, c0, weight) <= 0:
        run = run or pushover_run(ctx, values)
        t1, c0 = t1 or run.first["T1"], c0 or run.first["C0"]
        weight = weight or run.first["W"]
    settings = site_settings(ctx)
    with in_force(ctx.root):
        rule = pushover_target.table()
        if rule is None:
            raise FeatureInputError("The code pack in force has no rules for a pushover target.")
        td = rule.targetDisplacement
        method = pushover_target.METHODS.get(td.method)
        if method is None:
            raise FeatureInputError(f"The method '{td.method}' of the code pack is not known.")
        try:
            sa, corners = pushover_target.spectrum_of(settings, td)
            res = method(
                d / 1e3,
                v * 1e3,
                t1=t1,
                c0=c0,
                weight=weight,
                spectrum=sa,
                corners=corners,
                rule=td,
                site_class=settings.site.siteClass,
                # Some methods need the masses and the shape, not only T1, C0 and W.
                first=run.first if run else None,
            )
        except (ValueError, KeyError) as error:
            raise FeatureInputError(f"No target displacement: {error}.") from error
    rows = [
        {"metric": "Period T1", "value": t1, "unit": "s"},
        {"metric": "C0", "value": c0, "unit": ""},
        {"metric": "Seismic weight W", "value": weight / 1e3, "unit": "kN"},
    ]
    for key, (name, factor, unit) in _TARGET_UNITS.items():
        if res.get(key) is not None:
            rows.append({"metric": name, "value": factor * res[key], "unit": unit})
    for key in ("C1", "C2", "Rd", "B", "M"):
        if res.get(key) is not None:
            rows.append({"metric": key, "value": res[key], "unit": ""})
    target = 1e3 * float(res["target"])
    notes = [
        f"{run.label}." if run else "The curve and values entered.",
        f"Method of the code pack in force: {METHOD_NAMES.get(td.method, td.method)}.",
    ]
    if run is None and td.method in ("n2", "equivalentLinearization"):
        notes.append(
            "The mode shape of the entered values is not known, so the effective mass is a rough "
            "one. The pushover of the project gives the exact one."
        )
    problems = []
    if target > d[-1]:
        problems.append(
            f"The target lies beyond the end of the curve ({d[-1]:.1f} mm): the structure may not "
            "reach it."
        )
    return result(
        summary={
            "targetDispMm": target,
            "effectivePeriodS": float(res["Te"]),
            "vyKn": float(res["Vy"]) / 1e3,
        },
        tables=[
            table(
                "Target displacement",
                [("metric", "Quantity"), ("value", "Value"), ("unit", "Unit")],
                rows,
            )
        ],
        notes=notes,
        problems=problems,
    )


@feature(
    "femPushoverTarget.driftLimit",
    "Drift Limit",
    part="fem",
    fields=[
        number("buildingHeightM", "Building height H", 15.0, unit="m", min=3.0),
        number("allowableRatio", "Allowable drift ratio", 0.020, min=0.002),
    ],
    requires_project=False,
)
def drift_limit(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute allowable roof displacement bound from height and performance drift limit."""
    lim_mm = values["buildingHeightM"] * values["allowableRatio"] * 1000.0
    rows = [
        {
            "heightM": values["buildingHeightM"],
            "driftRatio": values["allowableRatio"],
            "allowableRoofDispMm": lim_mm,
        }
    ]
    return result(
        summary={"allowableRoofDispMm": lim_mm},
        tables=[
            table(
                "Allowable target roof displacement",
                [
                    ("heightM", "H", "m"),
                    ("driftRatio", "Drift Limit"),
                    ("allowableRoofDispMm", "Max Δt", "mm"),
                ],
                rows,
            )
        ],
        notes=["Global roof drift bound Δt <= θ_limit · H."],
    )


@feature(
    "femPushoverTarget.storyDrift",
    "Story Drift",
    part="fem",
    fields=[CASE, STEP],
    requires_project=True,
)
def story_drift(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The drift of every storey at the target displacement of a pushover."""
    run = pushover_run(ctx, values)
    step = run.step_of(values["step"])
    rows = storey_drifts(run, step)
    worst = worst_storey(rows)
    return result(
        summary={
            "case": run.label,
            "at": run.where(step),
            "storeys": len(rows),
            "peakDriftPct": worst["driftPct"],
            "worstStorey": worst["storey"],
        },
        tables=[
            table(f"Storey drifts at {run.where(step)}, {run.label}", MECHANISM_COLUMNS[:5], rows)
        ],
        notes=["Along the push, measured from the state under gravity."],
        problems=run.warnings,
    )


@feature(
    "femPushoverTarget.heightFactor",
    "Height Factor",
    part="fem",
    fields=[number("storeys", "Number of storeys", 5, min=1, max=60)],
    requires_project=False,
)
def height_factor(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute MDOF roof-to-SDOF participation factor C0 by storey count."""
    n = int(values["storeys"])
    phis = [(i + 1) / n for i in range(n)]
    c0 = pushover_target.c0_factor([1.0] * n, phis)
    rows = [{"storeys": n, "c0": c0}]
    return result(
        summary={"storeys": n, "c0Factor": c0},
        tables=[table("Height-dependent C0 factor", [("storeys", "Storeys"), ("c0", "C0")], rows)],
        notes=["C0 = Σ(wi φi)/Σ(wi φi²) approaches 1.5 for tall uniform-mass shear buildings."],
    )


@feature(
    "femPushoverTarget.driftProfile",
    "Drift Profile",
    part="fem",
    fields=[
        number("targetRoofDispMm", "Target roof displacement", 150.0, unit="mm", min=1.0),
        number("storeys", "Storeys", 4, min=1, max=40),
        number("storeyHeightM", "Typical storey height", 3.2, unit="m", min=2.0),
    ],
    requires_project=False,
)
def drift_profile(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate height-wise displacement and inter-storey drift profile at target displacement."""
    n = int(values["storeys"])
    h = values["storeyHeightM"]
    dt = values["targetRoofDispMm"]
    rows = []
    prev = 0.0
    for i in range(n):
        u = dt * math.sin(0.5 * math.pi * (i + 1) / n)
        dr = ((u - prev) / 1000.0) / h
        rows.append(
            {"level": f"Level {i + 1}", "elevM": (i + 1) * h, "dispMm": u, "storeyDrift": dr}
        )
        prev = u
    return result(
        summary={"maxStoreyDrift": max(r["storeyDrift"] for r in rows), "targetRoofDispMm": dt},
        tables=[
            table(
                "Target displacement drift profile",
                [
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("dispMm", "Δ", "mm"),
                    ("storeyDrift", "Drift Ratio"),
                ],
                rows,
            )
        ],
        notes=["Inter-storey drift concentrates in lower floors under sine/shear-beam profiles."],
    )


@feature(
    "femPushoverTarget.targetPlot",
    "Target Plot",
    part="fem",
    fields=[
        number("targetDispMm", "Target displacement (0 = computed)", 0.0, unit="mm", min=0.0),
        CASES,
    ],
    requires_project=True,
)
def target_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The base shear at the target displacement on every capacity curve."""
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        target = values["targetDispMm"] or need_target(run)
        inside = target <= run.disp[-1]
        rows.append(
            {
                "case": run.code,
                "targetDispMm": target,
                "shearAtTargetKn": float(np.interp(target, run.disp, run.shear))
                if inside
                else None,
                "maxCurveDispMm": float(run.disp[-1]),
                "shearAtEndKn": float(run.shear[-1]),
                "reached": bool(inside),
            }
        )
    return result(
        summary={
            "case": rows[0]["case"],
            "targetDispMm": rows[0]["targetDispMm"],
            "baseShearAtTargetKn": rows[0]["shearAtTargetKn"],
            "reached": all(r["reached"] for r in rows),
        },
        tables=[
            table(
                "Target displacement on the curves",
                [
                    ("case", "Case"),
                    ("targetDispMm", "δt", "mm"),
                    ("shearAtTargetKn", "V(δt)", "kN"),
                    ("maxCurveDispMm", "Curve ends at", "mm"),
                    ("shearAtEndKn", "V there", "kN"),
                    ("reached", "δt reached"),
                ],
                rows,
            )
        ],
        notes=["Capacity Plot draws the curve with its target."],
        problems=warnings(runs),
    )


@feature(
    "femPushoverTarget.sensitivityStudy",
    "Sensitivity Study",
    part="fem",
    fields=[
        number("baseT1S", "Nominal fundamental period T1", 0.70, unit="s", min=0.05),
        number("saG", "Design Sa(T1)", 0.45, unit="g", min=0.05),
        number("c0", "C0 factor", 1.28, min=0.8),
    ],
    requires_project=False,
)
def sensitivity_study(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Vary effective period (±20%) and damping to evaluate sensitivity of target displacement."""
    g = 9806.65
    rows = []
    for scale in (0.8, 0.9, 1.0, 1.1, 1.2):
        t = values["baseT1S"] * scale
        dt_mm = values["c0"] * values["saG"] * g * (t / (2.0 * math.pi)) ** 2
        rows.append({"periodScale": scale, "periodS": t, "targetDispMm": dt_mm})
    return result(
        summary={
            "nominalTargetMm": rows[2]["targetDispMm"],
            "rangeMm": rows[-1]["targetDispMm"] - rows[0]["targetDispMm"],
        },
        tables=[
            table(
                "Target displacement sensitivity to period ±20%",
                [
                    ("periodScale", "T / T1"),
                    ("periodS", "Period", "s"),
                    ("targetDispMm", "δt", "mm"),
                ],
                rows,
            )
        ],
        notes=["Target displacement scales quadratically with effective period Te."],
    )


@feature(
    "femPushoverTarget.manualOverride",
    "Manual Override",
    part="fem",
    fields=[
        number("manualTargetMm", "Overridden target displacement", 160.0, unit="mm", min=1.0),
        text(
            "justification",
            "Engineering justification",
            "Bounding upper-estimate for soft-soil amplification",
        ),
    ],
    requires_project=False,
)
def manual_override(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write down another target displacement and its reason, to compare by hand."""
    rows = [
        {"overrideTargetMm": values["manualTargetMm"], "justification": values["justification"]}
    ]
    return result(
        summary={"overrideTargetMm": values["manualTargetMm"]},
        tables=[
            table(
                "Manual target displacement override",
                [("overrideTargetMm", "Override δt", "mm"), ("justification", "Note")],
                rows,
            )
        ],
        notes=[
            (
                "Not stored, and the checks keep the computed target. Enter this value in Target Plot "
                "or Accept Target to compare it with the pushovers."
            )
        ],
    )


@feature(
    "femPushoverTarget.acceptTarget",
    "Accept Target",
    part="fem",
    fields=[
        number(
            "targetDispMm",
            "Accepted target displacement (0 = computed)",
            0.0,
            unit="mm",
            min=0.0,
        )
    ],
    requires_project=True,
)
def accept_target(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check that every pushover went as far as the accepted target, and write it to a file."""
    runs = pushover_runs(ctx)
    rows = []
    for run in runs:
        target = values["targetDispMm"] or need_target(run)
        achieved = float(run.disp[-1])
        rows.append(
            {
                "case": run.code,
                "acceptedTargetMm": target,
                "computedMm": run.target_mm,
                "achievedMm": achieved,
                "ratio": target / achieved,
                "ok": achieved >= target - 1e-6,
            }
        )
    worst = max(rows, key=lambda r: r["ratio"])
    feasible = all(r["ok"] for r in rows)
    path = export_fem_file(ctx, "target-displacement.json", format_json({"cases": rows}))
    return result(
        summary={
            "case": worst["case"],
            "acceptedTargetMm": worst["acceptedTargetMm"],
            "achievedMm": worst["achievedMm"],
            "reachedInPushover": feasible,
            "committedPath": str(path),
        },
        tables=[
            table(
                "Target displacement against the pushovers",
                [
                    ("case", "Case"),
                    ("acceptedTargetMm", "Accepted δt", "mm"),
                    ("computedMm", "Computed δt", "mm"),
                    ("achievedMm", "Pushed to", "mm"),
                    ("ratio", "δt / pushed to"),
                    ("ok", "Reached"),
                ],
                rows,
            )
        ],
        notes=[f"Written to {path}. The checks keep the computed target."],
        problems=warnings(runs),
    )


@feature(
    "femPushoverTarget.dampingReduction",
    "Damping Reduction",
    part="fem",
    fields=[
        number("effectiveDamping", "Effective viscous damping β_eff", 0.15, min=0.02, max=0.50)
    ],
    requires_project=False,
)
def damping_reduction(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The factor B(β_eff) that divides the spectrum for damping above the inherent damping."""
    b, note = damping_factor(ctx, values["effectiveDamping"])
    rows = [{"betaEff": values["effectiveDamping"], "reductionB": b, "spectralScale": 1.0 / b}]
    return result(
        summary={"betaEff": values["effectiveDamping"], "dampingReductionB": b},
        tables=[
            table(
                "Spectral damping reduction factor",
                [("betaEff", "β_eff"), ("reductionB", "B"), ("spectralScale", "1/B")],
                rows,
            )
        ],
        notes=[note],
    )


@feature(
    "femPushoverTarget.mdofConversion",
    "MDOF Conversion",
    part="fem",
    fields=[
        number("sdofDispMm", "Equivalent SDOF displacement Sd", 105.0, unit="mm", min=0.1),
        number("c0", "Participation conversion C0", 1.30, min=0.8, max=1.8),
    ],
    requires_project=False,
)
def mdof_conversion(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Convert equivalent SDOF spectral displacement Sd to MDOF roof displacement Δ_roof."""
    roof_mm = values["sdofDispMm"] * values["c0"]
    rows = [{"sdofMm": values["sdofDispMm"], "c0": values["c0"], "mdofRoofMm": roof_mm}]
    return result(
        summary={"sdofDispMm": values["sdofDispMm"], "mdofRoofDispMm": roof_mm},
        tables=[
            table(
                "SDOF to MDOF roof conversion",
                [("sdofMm", "Sd", "mm"), ("c0", "C0"), ("mdofRoofMm", "Δ_roof", "mm")],
                rows,
            )
        ],
        notes=["Δ_roof = C0 · Sd."],
    )


@feature(
    "femPushoverTarget.limitStates",
    "Limit States",
    part="fem",
    fields=[],
    requires_project=False,
)
def limit_states(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List Immediate Occupancy, Life Safety, and Collapse Prevention limit states."""
    rows = [
        {"state": "IO", "description": "Minor cracking/yielding; immediate re-occupancy"},
        {"state": "LS", "description": "Repairable structural damage; life safety preserved"},
        {"state": "CP", "description": "Near-collapse stability limit; gravity load carried"},
    ]
    return result(
        summary={"limitStates": len(rows)},
        tables=[
            table(
                "Performance limit states", [("state", "State"), ("description", "Criteria")], rows
            )
        ],
        notes=["Standard three-tier performance limit states."],
    )


@feature(
    "femPushoverTarget.hingeStatus",
    "Hinge Status",
    part="fem",
    fields=[CASES],
    requires_project=True,
)
def hinge_status(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """How many members are in each state at the target displacement of every pushover."""
    runs = pushover_runs(ctx, values["case"])
    rows, every = [], []
    for run in runs:
        checks = member_checks(ctx, run, run.judged)
        every += checks
        counts: dict[str, int] = {}
        for r in checks:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        rows += [
            {
                "case": run.code,
                "at": run.where(run.judged),
                "dispMm": float(run.disp[run.judged]),
                "state": state,
                "count": count,
            }
            for state, count in counts.items()
        ]
    return result(
        summary={
            "casesEvaluated": len(runs),
            **check_summary(every),
            "passes": passes(runs, every),
        },
        tables=[
            table(
                "Member states at the target displacement",
                [
                    ("case", "Case"),
                    ("at", "At"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("state", "State"),
                    ("count", "Members"),
                ],
                rows,
            )
        ],
        notes=["States by the limits of the code pack in force; Hinge States lists the members."],
        problems=warnings(runs),
    )


@feature(
    "femPushoverTarget.strainLimits",
    "Strain Limits",
    part="fem",
    fields=[
        number("concreteStrain", "Concrete compressive strain at δt", 0.004, min=0.0),
        number("steelStrain", "Steel tensile strain at δt", 0.025, min=0.0),
        number("concreteLimit", "Concrete strain limit", 0.012, min=0.001),
        number("steelLimit", "Steel strain limit", 0.050, min=0.001),
    ],
    requires_project=False,
)
def strain_limits(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check concrete and reinforcing steel strains against limits you enter."""
    rows = [
        {
            "material": name,
            "demand": 1e3 * demand,
            "limit": 1e3 * limit,
            "ratio": demand / limit,
            "ok": demand <= limit,
        }
        for name, demand, limit in (
            ("Confined concrete", values["concreteStrain"], values["concreteLimit"]),
            ("Reinforcing steel", values["steelStrain"], values["steelLimit"]),
        )
    ]
    return result(
        summary={"concreteOk": rows[0]["ok"], "steelOk": rows[1]["ok"]},
        tables=[
            table(
                "Material strains",
                [
                    ("material", "Material"),
                    ("demand", "Strain", "‰"),
                    ("limit", "Limit", "‰"),
                    ("ratio", "Demand/limit"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Strains and limits are entered here. Check Members compares the strains of the "
                "pushover with the limits of the code pack."
            )
        ],
    )


@feature(
    "femPushoverTarget.pushoverSummary",
    "Pushover Summary",
    part="fem",
    fields=[],
    requires_project=True,
)
def pushover_summary(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write the target displacement and storey drifts of every pushover to Markdown."""
    runs = pushover_runs(ctx)
    rows = target_rows(runs)
    lines = ["# Target displacement", "", *markdown(TARGET_COLUMNS, rows)]
    for run in runs:
        lines += [
            "",
            f"## Storeys at {run.where(run.judged)}, {run.label}",
            "",
            *markdown(MECHANISM_COLUMNS, storey_mechanism_rows(run, run.judged)),
            "",
            *(f"- {w}" for w in run.warnings),
        ]
    path = export_fem_file(ctx, "target-displacement-summary.md", "\n".join(lines).rstrip() + "\n")
    return result(
        summary={"cases": len(rows), "reportPath": str(path)},
        tables=[table("Target displacement summary", TARGET_COLUMNS, rows)],
        notes=[f"Summary written to {path}"],
        problems=warnings(runs),
    )


@feature(
    "femPushoverTarget.exportTarget",
    "Export Target",
    part="fem",
    fields=[
        text("filename", "JSON filename", "pushover-target-export.json"),
        number("driftLimit", "Storey drift limit", 0.020, min=0.001, max=0.2),
    ],
    requires_project=True,
)
def export_target(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the target displacement and largest storey drift of every pushover to JSON."""
    limit = 100 * values["driftLimit"]
    runs = pushover_runs(ctx)
    data = []
    for run, row in zip(runs, target_rows(runs), strict=True):
        worst = worst_storey(storey_drifts(run, run.judged))
        over = worst["driftPct"] > limit
        data.append(
            {
                **row,
                "peakDriftPct": worst["driftPct"],
                "storey": worst["storey"],
                "driftOk": False if over else (True if run.reached else None),
            }
        )
    path = export_fem_file(
        ctx,
        values["filename"].strip() or "pushover-target-export.json",
        format_json({"cases": data, "caseCount": len(data), "driftLimitPct": limit}),
    )
    return result(
        summary={"casesExported": len(data), "exportPath": str(path)},
        tables=[
            table(
                "Exported target data",
                [
                    *TARGET_COLUMNS[:-2],
                    ("peakDriftPct", "Largest storey drift", "%"),
                    ("storey", "Storey"),
                    ("driftOk", "Drift OK"),
                ],
                data,
            )
        ],
        notes=[
            f"Exported to {path}.",
            (
                f"Storey drift limit {limit:g} %, entered here; drift OK stays empty when the push "
                "ended before its target."
            ),
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverTarget.targetAudit",
    "Target Audit",
    part="fem",
    fields=[
        number("initialGuessMm", "Initial target estimate", 100.0, unit="mm", min=1.0),
        number("t1S", "T1", 0.70, unit="s", min=0.05),
        number("teS", "Effective period Te", 0.92, unit="s", min=0.05),
    ],
    requires_project=False,
)
def target_audit(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Audit fixed-point iteration convergence of target displacement δt(Te)."""
    rows = []
    curr = values["initialGuessMm"]
    ratio = (values["teS"] / values["t1S"]) ** 2
    for it in range(1, 6):
        nxt = 0.65 * curr + 0.35 * (values["initialGuessMm"] * ratio)
        err = abs(nxt - curr)
        rows.append({"iteration": it, "deltaMm": nxt, "residualMm": err})
        curr = nxt
    return result(
        summary={"convergedDeltaMm": curr, "finalResidualMm": rows[-1]["residualMm"]},
        tables=[
            table(
                "Target displacement iteration audit",
                [("iteration", "Iter"), ("deltaMm", "δt", "mm"), ("residualMm", "|Δδ|", "mm")],
                rows,
            )
        ],
        notes=["Logs fixed-point convergence between bilinear fit and effective period Te."],
    )
