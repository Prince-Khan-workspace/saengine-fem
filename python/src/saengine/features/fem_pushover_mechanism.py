"""Pushover - Plastic Mechanism tab: hinge sequence, collapse load, weak link, P-M interaction, and energy balance."""

from __future__ import annotations

from typing import Any

import numpy as np

from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    number,
    result,
    table,
    text,
)
from saengine.features.fem_capacity import (
    CASE,
    CASES,
    COMPONENT,
    DESIGN_SHEAR_HELP,
    OVERSTRENGTH_COLUMNS,
    STEP,
    PushoverRun,
    of_member,
    overstrength_rows,
    pushover_run,
    pushover_runs,
    storey_drifts,
    storey_mechanism_rows,
    warnings,
    worst_storey,
)
from saengine.features.fem_common import concrete_rebar_defaults
from saengine.fem import nonlinear


def _tangents(run: PushoverRun) -> list[float]:
    """The slope of the curve from each step to the next [kN/m]."""
    return [float(k) for k in 1e3 * np.diff(run.shear) / np.diff(run.disp)]


def _hinge_counts(run: PushoverRun, step: int) -> tuple[int, int]:
    """(beam, column and wall) ends yielded by ``step``."""
    vertical = sum(1 for e in run.yielded(step) if e.vertical)
    return len(run.yielded(step)) - vertical, vertical


def _mechanism(run: PushoverRun, step: int) -> str:
    beams, columns = _hinge_counts(run, step)
    storeys = [r["storey"] for r in storey_mechanism_rows(run, step) if r["mechanism"]]
    if storeys:
        return f"Column sway (soft storey) at {', '.join(storeys)}"
    if not beams + columns:
        return "No hinge has formed"
    if not columns:
        return "Beam hinges only"
    return "Column hinges only, no full storey" if not beams else "Mixed, no storey mechanism"


@feature(
    "femPushoverMechanism.hingeOrder",
    "Hinge Order",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def hinge_order(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The hinges in the order they form, with the roof displacement and base shear at each."""
    run = pushover_run(ctx, values)
    formed = sorted(run.yielded(run.last), key=lambda e: (e.disp, e.label))
    rows = [
        {
            "order": i,
            "hinge": e.label,
            "member": e.hinge.member,
            "component": COMPONENT.get(e.hinge.component, e.hinge.component),
            "step": e.step,
            "dispMm": float(e.disp),
            "shearKn": float(np.interp(e.disp, run.disp, run.shear)),
        }
        for i, e in enumerate(formed, 1)
    ]
    return result(
        summary={
            "case": run.label,
            "stepsRecorded": run.last,
            "hingesFormed": len(rows),
            "firstHinge": rows[0]["hinge"] if rows else None,
        },
        tables=[
            table(
                f"Hinges in the order they form, {run.label}",
                [
                    ("order", "Order"),
                    ("hinge", "Hinge"),
                    ("member", "Member"),
                    ("component", "Component"),
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("shearKn", "Base shear V", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "A hinge forms when the bars (or the steel shape) of the end section reach yield; "
            "the displacement is interpolated between the steps."
            if rows
            else "No member yields in this pushover."
        ],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.stepThrough",
    "Step Through",
    part="fem",
    fields=[
        number(
            "stepIndex",
            "Step (-1 = at the target displacement)",
            -1,
            min=-1,
            help="-1: the step that reaches the target displacement, else the last step.",
        ),
        CASE,
    ],
    requires_project=True,
)
def step_through(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Base shear, roof displacement, stiffness and hinges at a step of a pushover."""
    run = pushover_run(ctx, values)
    idx = run.step_of(values["stepIndex"])
    disp, shear = float(run.disp[idx]), float(run.shear[idx])
    k_sec = 1e3 * shear / disp if idx else None
    beams, columns = _hinge_counts(run, idx)
    worst = worst_storey(storey_drifts(run, idx))
    row = {
        "step": idx,
        "dispMm": disp,
        "shearKn": shear,
        "secantStiffnessKnM": k_sec,
        "beamHinges": beams,
        "columnHinges": columns,
        "driftPct": worst["driftPct"],
        "storey": worst["storey"],
    }
    return result(
        summary={
            "case": run.label,
            "step": idx,
            "dispMm": disp,
            "shearKn": shear,
            "secantStiffnessKnPerM": k_sec,
        },
        tables=[
            table(
                f"State at {run.where(idx)}, {run.label}",
                [
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("shearKn", "Base shear V", "kN"),
                    ("secantStiffnessKnM", "K_sec", "kN/m"),
                    ("beamHinges", "Beam hinges"),
                    ("columnHinges", "Column and wall hinges"),
                    ("driftPct", "Largest storey drift", "%"),
                    ("storey", "at"),
                ],
                [row],
            )
        ],
        notes=[f"The run has steps 0 (gravity) to {run.last}."],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.animateHinges",
    "Animate Hinges",
    part="fem",
    fields=[number("keyframes", "Animation keyframes", 12, min=3, max=50), CASE],
    requires_project=True,
)
def animate_hinges(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Sample the pushover evenly for an animation, with the hinges formed by each frame."""
    run = pushover_run(ctx, values)
    steps = np.unique(np.linspace(0, run.last, int(values["keyframes"])).round().astype(int))
    before = -1
    rows = []
    for k, step in enumerate(int(s) for s in steps):
        fresh = [e.label for e in run.ends if e.step >= 0 and before < e.step <= step]
        rows.append(
            {
                "frame": k,
                "step": step,
                "dispMm": float(run.disp[step]),
                "shearKn": float(run.shear[step]),
                "hinges": len(run.yielded(step)),
                "newHinges": ", ".join(fresh),
            }
        )
        before = step
    return result(
        summary={"case": run.label, "keyframes": len(rows)},
        tables=[
            table(
                f"Hinge growth, {run.label}",
                [
                    ("frame", "Frame"),
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("shearKn", "Base shear V", "kN"),
                    ("hinges", "Hinges formed"),
                    ("newHinges", "New in this frame"),
                ],
                rows,
            )
        ],
        notes=["A run with fewer steps than keyframes gives one frame per step."],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.trackHinges",
    "Track Hinges",
    part="fem",
    fields=[text("elementId", "Member", "", help="Empty: the first member to yield."), CASE],
    requires_project=True,
)
def track_hinges(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The rotation and steel strain of a member's hinges at every step of a pushover."""
    run = pushover_run(ctx, values)
    wanted = values["elementId"].strip()
    if not run.ends:
        raise FeatureInputError("The pushover model has no hinges.")
    if wanted.isdigit():  # the number of an analysis element
        ends = [e for e in run.ends if int(wanted) in (e.hinge.element, *e.hinge.elements)]
        if not ends:
            raise FeatureInputError(f"Element {wanted} has no hinge in the pushover model.")
    elif wanted:
        ends = of_member(run.ends, wanted, lambda e: e.hinge.member)
    else:
        first = min(
            run.ends, key=lambda e: (e.step < 0, e.disp if e.step >= 0 else -e.strain.max())
        )
        ends = [e for e in run.ends if e.hinge.member == first.hinge.member]
    rows = [
        {
            "hinge": e.label,
            "step": i,
            "dispMm": float(run.disp[i]),
            "rotationMrad": float(e.rotation[i]),
            "strainPermil": float(e.strain[i]),
            "yielded": 0 <= e.step <= i,
        }
        for e in ends
        for i in range(len(e.rotation))
    ]
    return result(
        summary={
            "case": run.label,
            "member": ends[0].hinge.member,
            "component": COMPONENT.get(ends[0].hinge.component, ends[0].hinge.component),
            "trackedHinges": len(ends),
            "yielded": ", ".join(f"{e.label} at {e.disp:.1f} mm" for e in ends if e.step >= 0)
            or "none",
        },
        tables=[
            table(
                f"Hinges of {ends[0].hinge.member}, {run.label}",
                [
                    ("hinge", "Hinge"),
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("rotationMrad", "Chord rotation", "mrad"),
                    ("strainPermil", "Steel strain", "‰"),
                    ("yielded", "Yielded"),
                ],
                rows,
            )
        ],
        notes=["Chord rotation about the axis that turns most; steel strain in tension."],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.collapseLoad",
    "Collapse Load",
    part="fem",
    fields=[],
    requires_project=True,
)
def collapse_load(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The peak base shear of every pushover, and whether the push found it."""
    runs = pushover_runs(ctx)
    rows = [
        {
            "case": run.code,
            "peakLoadKn": float(run.shear[run.peak]),
            "dispMm": float(run.disp[run.peak]),
            "endLoadKn": float(run.shear[-1]),
            "found": run.peak < run.last,
        }
        for run in runs
    ]
    least = min(rows, key=lambda r: r["peakLoadKn"])
    return result(
        summary={
            "maxCollapseLoadKn": max(r["peakLoadKn"] for r in rows),
            "weakestCase": least["case"],
            "weakestLoadKn": least["peakLoadKn"],
        },
        tables=[
            table(
                "Largest base shear",
                [
                    ("case", "Case"),
                    ("peakLoadKn", "Peak V", "kN"),
                    ("dispMm", "Roof Δ at the peak", "mm"),
                    ("endLoadKn", "Final V", "kN"),
                    ("found", "Peak passed"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Where the peak was not passed the curve was still rising at its end: the collapse "
                "load is at least that value."
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverMechanism.mechanismType",
    "Mechanism Type",
    part="fem",
    fields=[
        number("beamHinges", "Beam plastic hinges (-1 = of the run)", -1, min=-1),
        number("columnHinges", "Column plastic hinges (-1 = of the run)", -1, min=-1),
        CASES,
        STEP,
    ],
    requires_project=True,
)
def mechanism_type(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Tell beam sway from a soft storey by the hinges that formed, storey by storey."""
    b, c = int(values["beamHinges"]), int(values["columnHinges"])
    columns = [
        ("case", "Case"),
        ("step", "Step"),
        ("beamHinges", "Beam hinges"),
        ("columnHinges", "Column and wall hinges"),
        ("classification", "Mechanism"),
    ]
    if (b < 0) != (c < 0):
        raise FeatureInputError("Enter both hinge counts, or -1 for both to read the run.")
    if b >= 0:
        mech = (
            "No hinge has formed"
            if not b + c
            else "Beam hinges only"
            if not c
            else "More column than beam hinges: check for a soft storey"
            if c > b
            else "Mixed"
        )
        row = {"case": "entered", "beamHinges": b, "columnHinges": c, "classification": mech}
        return result(
            summary={"beamHinges": b, "columnHinges": c, "mechanism": mech},
            tables=[table("Mechanism of the counts entered", columns, [row])],
            notes=["Counts alone cannot prove a storey mechanism; read the run for that."],
        )
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        step = run.step_of(values["step"])
        beams, cols = _hinge_counts(run, step)
        rows.append(
            {
                "case": run.code,
                "step": step,
                "beamHinges": beams,
                "columnHinges": cols,
                "classification": _mechanism(run, step),
            }
        )
    return result(
        summary={
            "beamHinges": rows[0]["beamHinges"],
            "columnHinges": rows[0]["columnHinges"],
            "mechanism": "; ".join(f"{r['case']}: {r['classification']}" for r in rows),
        },
        tables=[table("Mechanism of the pushovers", columns, rows)],
        notes=[
            (
                "A soft storey: every column and wall of a storey has yielded at each of its ends. "
                "Storey Mechanism lists the storeys."
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverMechanism.redundancyFactor",
    "Redundancy Factor",
    part="fem",
    fields=[CASES],
    requires_project=True,
)
def redundancy_factor(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """How much more base shear the frame takes after its first hinge, and over how many."""
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        formed = run.yielded(run.last)
        first = min(formed, key=lambda e: e.disp, default=None)
        at_first = float(np.interp(first.disp, run.disp, run.shear)) if first else None
        peak = float(run.shear[run.peak])
        rows.append(
            {
                "case": run.code,
                "firstHinge": first.label if first else "none",
                "firstShearKn": at_first,
                "peakShearKn": peak,
                "hingesToMechanism": len(run.yielded(run.peak)),
                "redundancy": peak / at_first if at_first else None,
            }
        )
    known = [r for r in rows if r["redundancy"]]
    least = min(known, key=lambda r: r["redundancy"], default=None)
    return result(
        summary={
            "case": least["case"] if least else None,
            "redundancy": least["redundancy"] if least else None,
            "hingesToMechanism": least["hingesToMechanism"] if least else 0,
        },
        tables=[
            table(
                "Reserve after the first hinge",
                [
                    ("case", "Case"),
                    ("firstHinge", "First hinge"),
                    ("firstShearKn", "V at the first hinge", "kN"),
                    ("peakShearKn", "V max", "kN"),
                    ("hingesToMechanism", "Hinges at V max"),
                    ("redundancy", "V max / V first hinge"),
                ],
                rows,
            )
        ],
        notes=["A lower bound where the push ended before the peak."],
        problems=warnings(runs),
    )


@feature(
    "femPushoverMechanism.safetyMargin",
    "Safety Margin",
    part="fem",
    fields=[
        number(
            "designDemandKn",
            "Design seismic base shear (0 = of the model)",
            0.0,
            unit="kN",
            min=0.0,
            help=DESIGN_SHEAR_HELP,
        ),
        CASES,
    ],
    requires_project=True,
)
def safety_margin(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare the largest base shear of every pushover with the design base shear."""
    rows = [
        {**r, "ok": r["overstrengthOmega"] >= 1}
        for r in overstrength_rows(ctx, values, "designDemandKn")
    ]
    least = min(rows, key=lambda r: r["overstrengthOmega"])
    return result(
        summary={
            "case": least["case"],
            "collapseCapacityKn": least["peakPushoverKn"],
            "designDemandKn": least["designShearKn"],
            "safetyMargin": least["overstrengthOmega"],
        },
        tables=[
            table(
                "Reserve above the design shear",
                [*OVERSTRENGTH_COLUMNS, ("ok", "V max ≥ V design")],
                rows,
            )
        ],
        notes=["The summary shows the direction with the least reserve."],
        problems=warnings(pushover_runs(ctx, values["case"])),
    )


@feature(
    "femPushoverMechanism.forceRedistribution",
    "Force Redistribution",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def force_redistribution(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The tangent stiffness of the curve at every step beside the hinges that formed."""
    run = pushover_run(ctx, values)
    slopes = _tangents(run)
    rows = [
        {
            "step": i,
            "dispMm": float(run.disp[i]),
            "tangentStiffnessKnM": k,
            "stiffnessRatio": k / slopes[0],
            "hinges": len(run.yielded(i)),
        }
        for i, k in enumerate(slopes, 1)
    ]
    return result(
        summary={
            "case": run.label,
            "initialStiffnessKnPerM": slopes[0],
            "finalStiffnessRatio": rows[-1]["stiffnessRatio"],
            "steps": len(rows),
        },
        tables=[
            table(
                f"Tangent stiffness, {run.label}",
                [
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("tangentStiffnessKnM", "Kt", "kN/m"),
                    ("stiffnessRatio", "Kt / K0"),
                    ("hinges", "Hinges formed"),
                ],
                rows,
            )
        ],
        notes=["A drop before the first hinge is the cracking of the concrete."],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.weakLink",
    "Weak Link",
    part="fem",
    fields=[CASES],
    requires_project=True,
)
def weak_link(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The member that yields first and the storey that drifts most in every pushover."""
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        first = min(run.yielded(run.last), key=lambda e: e.disp, default=None)
        worst = worst_storey(storey_drifts(run, run.judged))
        rows.append(
            {
                "case": run.code,
                "member": first.hinge.member if first else "none yields",
                "end": first.hinge.end if first else None,
                "firstYieldStep": first.step if first else None,
                "dispAtYieldMm": float(first.disp) if first else None,
                "shearAtYieldKn": float(np.interp(first.disp, run.disp, run.shear))
                if first
                else None,
                "storey": worst["storey"],
                "driftPct": worst["driftPct"],
                "driftStep": run.judged,
            }
        )
    return result(
        summary={
            "case": rows[0]["case"],
            "weakestMember": rows[0]["member"],
            "firstYieldStep": rows[0]["firstYieldStep"],
            "yieldShearKn": rows[0]["shearAtYieldKn"],
            "weakestStorey": rows[0]["storey"],
        },
        tables=[
            table(
                "First yield and largest storey drift",
                [
                    ("case", "Case"),
                    ("member", "First to yield"),
                    ("end", "End"),
                    ("firstYieldStep", "Step"),
                    ("dispAtYieldMm", "Roof Δ", "mm"),
                    ("shearAtYieldKn", "Base shear V", "kN"),
                    ("storey", "Storey that drifts most"),
                    ("driftPct", "Its drift", "%"),
                    ("driftStep", "at step"),
                ],
                rows,
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverMechanism.strengthenMember",
    "Strengthen Member",
    part="fem",
    fields=[
        number(
            "currentCapacityKnm", "Current weak-link moment capacity", 140.0, unit="kN·m", min=1.0
        ),
        number("increasePct", "Capacity strengthening factor", 25.0, unit="%", min=1.0, max=200.0),
    ],
    requires_project=False,
)
def strengthen_member(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate new member flexural capacity and shift in weak-link hierarchy after retrofit."""
    new_cap = values["currentCapacityKnm"] * (1.0 + values["increasePct"] / 100.0)
    rows = [
        {
            "beforeKnm": values["currentCapacityKnm"],
            "increasePct": values["increasePct"],
            "afterKnm": new_cap,
        }
    ]
    return result(
        summary={"newCapacityKnm": new_cap, "gainKnm": new_cap - values["currentCapacityKnm"]},
        tables=[
            table(
                "Weak-link member strengthening effect",
                [
                    ("beforeKnm", "Before", "kN·m"),
                    ("increasePct", "Gain", "%"),
                    ("afterKnm", "After", "kN·m"),
                ],
                rows,
            )
        ],
        notes=[
            "Re-run pushover after updating member section or reinforcement to confirm mechanism shift."
        ],
    )


@feature(
    "femPushoverMechanism.compareMechanisms",
    "Compare Mechanisms",
    part="fem",
    fields=[],
    requires_project=True,
)
def compare_mechanisms(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The strength, displacement, hinges and mechanism of every pushover side by side."""
    runs = pushover_runs(ctx)
    rows = []
    for run in runs:
        beams, columns = _hinge_counts(run, run.last)
        rows.append(
            {
                "case": run.code,
                "maxShearKn": float(run.shear[run.peak]),
                "maxDispMm": float(run.disp[-1]),
                "beamHinges": beams,
                "columnHinges": columns,
                "mechanism": _mechanism(run, run.last),
            }
        )
    least = min(rows, key=lambda r: r["maxShearKn"])
    return result(
        summary={"mechanismsCompared": len(rows), "weakestCase": least["case"]},
        tables=[
            table(
                "Pushovers at their last step",
                [
                    ("case", "Case"),
                    ("maxShearKn", "V max", "kN"),
                    ("maxDispMm", "Last roof Δ", "mm"),
                    ("beamHinges", "Beam hinges"),
                    ("columnHinges", "Column and wall hinges"),
                    ("mechanism", "Mechanism"),
                ],
                rows,
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femPushoverMechanism.hingeCapacity",
    "Hinge Capacity",
    part="fem",
    fields=[
        number("bMm", "Width b", 350.0, unit="mm", min=100.0),
        number("hMm", "Depth h", 500.0, unit="mm", min=150.0),
        number("asMm2", "Tension steel As", 1500.0, unit="mm²", min=50.0),
    ],
    requires_project=False,
)
def hinge_capacity(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Calculate the nominal moment capacity Mn of a rectangular plastic hinge."""
    fc, fy = concrete_rebar_defaults(ctx)
    d = values["hMm"] - 50.0
    a = values["asMm2"] * fy / (0.85 * fc * values["bMm"])
    mn_knm = values["asMm2"] * fy * (d - 0.5 * a) / 1e6
    rows = [{"bMm": values["bMm"], "dMm": d, "fcMpa": fc, "fyMpa": fy, "mnKnm": mn_knm}]
    return result(
        summary={"nominalMomentKnm": mn_knm, "compressionBlockMm": a},
        tables=[
            table(
                "Plastic hinge flexural capacity",
                [
                    ("bMm", "b", "mm"),
                    ("dMm", "d", "mm"),
                    ("fcMpa", "f'c", "MPa"),
                    ("fyMpa", "fy", "MPa"),
                    ("mnKnm", "Mn", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Rectangular stress block; d = h - 50 mm."],
    )


@feature(
    "femPushoverMechanism.momentRotation",
    "Moment Rotation",
    part="fem",
    fields=[
        number("mnKnm", "Plastic moment Mn", 220.0, unit="kN·m", min=1.0),
        number("eiKnm2", "Cracked EI", 35000.0, unit="kN·m²", min=100.0),
        number("spanM", "Clear span", 6.0, unit="m", min=1.0),
    ],
    requires_project=False,
)
def moment_rotation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate tri-linear moment-rotation backbone points for an RC frame hinge."""
    theta_y = values["mnKnm"] * values["spanM"] / (6.0 * values["eiKnm2"])
    rows = [
        {"point": "Origin", "thetaRad": 0.0, "momentKnm": 0.0},
        {"point": "Yield", "thetaRad": theta_y, "momentKnm": values["mnKnm"]},
        {"point": "Capping", "thetaRad": theta_y + 0.025, "momentKnm": 1.08 * values["mnKnm"]},
        {"point": "Ultimate", "thetaRad": theta_y + 0.045, "momentKnm": 0.20 * values["mnKnm"]},
    ]
    return result(
        summary={"yieldRotationRad": theta_y, "cappingMomentKnm": 1.08 * values["mnKnm"]},
        tables=[
            table(
                "Moment-rotation backbone curve",
                [("point", "State"), ("thetaRad", "θ", "rad"), ("momentKnm", "M", "kN·m")],
                rows,
            )
        ],
        notes=["Antisymmetric double-curvature chord yield rotation θy = My L / (6 EI)."],
    )


@feature(
    "femPushoverMechanism.interactionSurface",
    "Interaction Surface",
    part="fem",
    fields=[
        number("bMm", "Column width b", 400.0, unit="mm", min=150.0),
        number("hMm", "Column depth h", 400.0, unit="mm", min=150.0),
        number("astMm2", "Total longitudinal steel Ast", 2400.0, unit="mm²", min=200.0),
    ],
    requires_project=False,
)
def interaction_surface(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Generate key axial-flexural P-M yield interaction points for a column hinge."""
    fc, fy = concrete_rebar_defaults(ctx)
    ag = values["bMm"] * values["hMm"]
    p0_kn = (0.85 * fc * (ag - values["astMm2"]) + fy * values["astMm2"]) / 1000.0
    pb_kn = 0.35 * 0.85 * fc * ag / 1000.0
    mb_knm = (
        pb_kn * (values["hMm"] / 2000.0) * 0.8
        + 0.5 * values["astMm2"] * fy * (values["hMm"] - 100.0) / 1e6
    )
    m0_knm = 0.5 * values["astMm2"] * fy * (values["hMm"] - 80.0) / 1e6
    pt_kn = -values["astMm2"] * fy / 1000.0
    rows = [
        {"point": "Pure compression P0", "axialKn": p0_kn, "momentKnm": 0.0},
        {"point": "Balanced point Pb, Mb", "axialKn": pb_kn, "momentKnm": mb_knm},
        {"point": "Pure bending M0", "axialKn": 0.0, "momentKnm": m0_knm},
        {"point": "Pure tension Pt", "axialKn": pt_kn, "momentKnm": 0.0},
    ]
    return result(
        summary={"p0Kn": p0_kn, "mbKnm": mb_knm, "m0Knm": m0_knm},
        tables=[
            table(
                "Column P-M yield interaction envelope",
                [
                    ("point", "Control Point"),
                    ("axialKn", "Axial P", "kN"),
                    ("momentKnm", "Moment M", "kN·m"),
                ],
                rows,
            )
        ],
        notes=["Defines nominal axial-moment yield surface for column plastic hinges."],
    )


@feature(
    "femPushoverMechanism.fiberDiscretization",
    "Fiber Discretization",
    part="fem",
    fields=[
        number("bMm", "Section width b", 400.0, unit="mm", min=100.0),
        number("hMm", "Section depth h", 600.0, unit="mm", min=100.0),
        number("coverMm", "Clear cover", 40.0, unit="mm", min=15.0),
    ],
    requires_project=False,
)
def fiber_discretization(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compute core/cover concrete fiber counts and fiber patch areas for nonlinear beam-column elements."""
    nf_d, nf_w = nonlinear.FIBERS_DEPTH, nonlinear.FIBERS_WIDTH
    b_core = max(values["bMm"] - 2.0 * values["coverMm"], 50.0)
    h_core = max(values["hMm"] - 2.0 * values["coverMm"], 50.0)
    fiber_area = (b_core * h_core) / (nf_d * nf_w)
    rows = [
        {"zone": "Confined core", "fibers": nf_d * nf_w, "fiberAreaMm2": fiber_area},
        {
            "zone": "Unconfined cover strips",
            "fibers": 4 * nf_d,
            "fiberAreaMm2": (values["bMm"] * values["hMm"] - b_core * h_core) / (4 * nf_d),
        },
    ]
    return result(
        summary={"totalConcreteFibers": nf_d * nf_w + 4 * nf_d, "coreFiberAreaMm2": fiber_area},
        tables=[
            table(
                "Cross-section fibre discretization",
                [("zone", "Zone"), ("fibers", "Fibres"), ("fiberAreaMm2", "Area/Fibre", "mm²")],
                rows,
            )
        ],
        notes=["Follows saengine.fem.nonlinear FIBERS_DEPTH × FIBERS_WIDTH mesh."],
    )


@feature(
    "femPushoverMechanism.hystereticEnergy",
    "Hysteretic Energy",
    part="fem",
    fields=[],
    requires_project=True,
)
def hysteretic_energy(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The work of the lateral loads over every pushover and the part lost in the members."""
    runs = pushover_runs(ctx)
    rows = [{"case": run.code, **_energy(run)} for run in runs]
    return result(
        summary={"maxEnergyDissipatedKj": max(r["plasticKj"] for r in rows)},
        tables=[
            table(
                "Work of the pushovers",
                [
                    ("case", "Case"),
                    ("workKj", "Work of the loads", "kJ"),
                    ("elasticKj", "Recovered on unloading", "kJ"),
                    ("plasticKj", "Dissipated", "kJ"),
                ],
                rows,
            )
        ],
        notes=[_WORK_NOTE, _ELASTIC_NOTE],
        problems=warnings(runs),
    )


_WORK_NOTE = "Each floor's force works through that floor's own movement, not the roof's."
_ELASTIC_NOTE = (
    "Unloading is taken at the stiffness of the first step, so the elastic part is a low estimate."
)


def _energy(run: PushoverRun) -> dict[str, float]:
    """The work up to the last step [kJ], its elastic part and the rest."""
    moved, work = run.work
    elastic = min(0.5 * float(run.shear[-1]) ** 2 * float(moved[1] / run.shear[1]) / 1e3, work[-1])
    return {
        "workKj": float(work[-1]),
        "elasticKj": float(elastic),
        "plasticKj": float(work[-1] - elastic),
    }


@feature(
    "femPushoverMechanism.energyBalance",
    "Energy Balance",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def energy_balance(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Split the work of a pushover into the elastic part and the part dissipated by yielding."""
    run = pushover_run(ctx, values)
    e = _energy(run)
    rows = [
        {"term": "Work of the lateral loads", "energyKj": e["workKj"]},
        {"term": "Elastic, recovered on unloading", "energyKj": e["elasticKj"]},
        {"term": "Dissipated in the members", "energyKj": e["plasticKj"]},
    ]
    return result(
        summary={
            "case": run.label,
            "externalWorkKj": e["workKj"],
            "plasticEnergyKj": e["plasticKj"],
            "plasticSharePct": 100 * e["plasticKj"] / e["workKj"] if e["workKj"] else 0.0,
        },
        tables=[
            table(
                f"Energy balance at the last step, {run.label}",
                [("term", "Energy term"), ("energyKj", "Energy", "kJ")],
                rows,
            )
        ],
        notes=[_WORK_NOTE, _ELASTIC_NOTE],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.workDiagram",
    "Work Diagram",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def work_diagram(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The work of the lateral loads up to every step of a pushover."""
    run = pushover_run(ctx, values)
    _, work = run.work
    rows = [
        {"step": i, "dispMm": float(d), "shearKn": float(v), "cumWorkKj": float(w)}
        for i, (d, v, w) in enumerate(zip(run.disp, run.shear, work, strict=True))
    ]
    return result(
        summary={"case": run.label, "totalWorkKj": float(work[-1]), "points": len(rows)},
        tables=[
            table(
                f"Work against roof displacement, {run.label}",
                [
                    ("step", "Step"),
                    ("dispMm", "Roof Δ", "mm"),
                    ("shearKn", "Base shear V", "kN"),
                    ("cumWorkKj", "Work so far", "kJ"),
                ],
                rows,
            )
        ],
        notes=[_WORK_NOTE],
        problems=run.warnings,
    )


@feature(
    "femPushoverMechanism.yieldLineCheck",
    "Yield Line Check",
    part="fem",
    fields=[
        number("baySpanM", "Beam span L", 6.0, unit="m", min=1.0),
        number("storeyHeightM", "Storey height H", 3.2, unit="m", min=1.5),
        number("mpBeamKnm", "Beam plastic moment Mp,b", 180.0, unit="kN·m", min=1.0),
        number("mpColKnm", "Column plastic moment Mp,c", 260.0, unit="kN·m", min=1.0),
    ],
    requires_project=False,
)
def yield_line_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare virtual-work collapse shear of portal beam-sway vs column-sway mechanisms."""
    # 1-storey portal with 2 columns: column-sway Vc = 4 Mp,c / H; beam-sway Vb = (2 Mp,c_base + 2 Mp,b) / H
    h = values["storeyHeightM"]
    v_col_sway = 4.0 * values["mpColKnm"] / h
    v_beam_sway = (2.0 * values["mpColKnm"] + 2.0 * values["mpBeamKnm"]) / h
    gov = "Beam-sway (desirable)" if v_beam_sway < v_col_sway else "Column-sway (soft-storey risk)"
    rows = [
        {"mechanism": "Beam-sway mechanism", "collapseShearKn": v_beam_sway},
        {"mechanism": "Column-sway mechanism", "collapseShearKn": v_col_sway},
    ]
    return result(
        summary={
            "beamSwayShearKn": v_beam_sway,
            "colSwayShearKn": v_col_sway,
            "governingMechanism": gov,
        },
        tables=[
            table(
                "Virtual-work collapse mechanism bounds",
                [("mechanism", "Mechanism"), ("collapseShearKn", "Collapse V", "kN")],
                rows,
            )
        ],
        notes=["Upper-bound plastic theorem: the mechanism with the lowest collapse load governs."],
    )


@feature(
    "femPushoverMechanism.kinematicValidity",
    "Kinematic Validity",
    part="fem",
    fields=[
        number("plasticHinges", "Number of active plastic hinges", 7, min=1),
        number("degreeIndeterminacy", "Frame static indeterminacy r", 6, min=1),
    ],
    requires_project=False,
)
def kinematic_validity(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Check whether hinge count satisfies r + 1 kinematic collapse mechanism threshold."""
    req = int(values["degreeIndeterminacy"]) + 1
    formed = int(values["plasticHinges"]) >= req
    rows = [
        {
            "indeterminacy": int(values["degreeIndeterminacy"]),
            "requiredHinges": req,
            "activeHinges": int(values["plasticHinges"]),
            "mechanismFormed": formed,
        }
    ]
    return result(
        summary={
            "requiredHinges": req,
            "activeHinges": int(values["plasticHinges"]),
            "isCompleteMechanism": formed,
        },
        tables=[
            table(
                "Kinematic collapse condition",
                [
                    ("indeterminacy", "Redundancy r"),
                    ("requiredHinges", "r + 1"),
                    ("activeHinges", "Active Hinges"),
                    ("mechanismFormed", "Mechanism"),
                ],
                rows,
            )
        ],
        notes=[
            "A complete global mechanism requires at most r + 1 plastic hinges (fewer for partial/local mechanisms)."
        ],
    )


@feature(
    "femPushoverMechanism.kinematicEnergy",
    "Kinematic Energy",
    part="fem",
    fields=[
        number("mpKnm", "Average hinge plastic moment Mp", 180.0, unit="kN·m", min=1.0),
        number("hingeCount", "Participating hinges", 8, min=1),
        number("virtualRotationRad", "Virtual mechanism rotation δθ", 0.01, unit="rad", min=0.001),
        number("lateralForceKn", "Total applied lateral force", 450.0, unit="kN", min=1.0),
        number("virtualRoofDispM", "Virtual roof displacement δΔ", 0.032, unit="m", min=0.001),
    ],
    requires_project=False,
)
def kinematic_energy(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Evaluate virtual internal vs external work balance (Σ Mp δθ vs Σ Fi δΔi)."""
    w_int = values["mpKnm"] * int(values["hingeCount"]) * values["virtualRotationRad"]
    w_ext = values["lateralForceKn"] * values["virtualRoofDispM"]
    rows = [
        {"internalWorkKnm": w_int, "externalWorkKnm": w_ext, "loadFactor": w_int / max(w_ext, 1e-6)}
    ]
    return result(
        summary={
            "internalWorkKnm": w_int,
            "externalWorkKnm": w_ext,
            "collapseMultiplier": w_int / max(w_ext, 1e-6),
        },
        tables=[
            table(
                "Virtual work energy balance",
                [
                    ("internalWorkKnm", "Σ Mp·δθ", "kN·m"),
                    ("externalWorkKnm", "Σ F·δΔ", "kN·m"),
                    ("loadFactor", "λ = W_int/W_ext"),
                ],
                rows,
            )
        ],
        notes=[
            "At plastic collapse initiation, virtual internal work equals virtual external work (λ = 1.0)."
        ],
    )
