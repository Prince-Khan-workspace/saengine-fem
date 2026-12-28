"""Analysis Charts - Charts tab: utilisation, story drift, hinge, force/deflection/histogram charts and exports."""

from __future__ import annotations

import csv
import io
import math
import re
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from saengine.features import (
    FeatureContext,
    FeatureInputError,
    checkbox,
    design_results,
    feature,
    number,
    result,
    select,
    story_results,
    table,
    table_results,
    text,
)
from saengine.features.fem_charts_envelopes import (
    SIGNS,
    STOREY_COLUMNS,
    UNITS,
    collect,
    component_field,
    envelope_rows,
    extremes,
    governing,
    listed,
    matching,
    member_called,
    source_field,
    stack,
    storey_envelope,
    storey_peak,
)
from saengine.features.fem_charts_time_series import (
    axis_field,
    case_field,
    history,
    node_field,
    peaks,
    quantity_field,
    transient_entries,
)
from saengine.features.fem_common import (
    export_fem_file,
    format_json,
    load_manifest,
    require_results,
)

_CASE_HELP = "Code or name of a load case or combination."


def _responses(ctx: FeatureContext) -> dict[str, Any]:
    return story_results.view(*require_results(ctx))


def _any_case(resp: dict[str, Any], name: str) -> dict[str, Any]:
    """The storey response of a load case or a combination by its code or name."""
    return story_results.find([*resp["cases"], *resp["combinations"]], name)


def _elastic_limit(resp: dict[str, Any]) -> float | None:
    """The seismic drift limit brought to the elastic drifts of the curves: the code limits the
    design drift Cd·δ/I. None when the code pack gives none."""
    limit = resp.get("driftLimit") or {}
    if limit.get("ratio") and limit.get("importance") and limit.get("cd"):
        return float(limit["ratio"] * limit["importance"] / limit["cd"])
    return None


# ─────────────────────────────── drawing ───────────────────────────────


def round_step(span: float, divisions: float) -> float:
    """The smallest of 1, 2, 5 × 10ⁿ that covers ``span`` in about ``divisions`` steps."""
    raw = span / max(divisions, 1)
    if not raw > 0:
        return 1.0
    power = 10.0 ** math.floor(math.log10(raw))
    return next((m * power for m in (1, 2, 5, 10) if m * power >= raw * (1 - 1e-9)), 10 * power)


def _ticks(low: float, high: float, divisions: float = 5) -> list[float]:
    step = round_step(high - low, divisions)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [round(i * step, 10) for i in range(first, max(last, first + 1) + 1)]


def profile_svg(
    title: str,
    axis_title: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    levels: list[tuple[str, float]],
) -> str:
    """Curves of (value, elevation) points over the height of the building, with both axes,
    their ticks, the level names and a legend."""
    width, height, left, right, top, bottom = 640, 480, 110, 20, 50, 80
    xs = [x for _, _, points in series for x, _ in points]
    ticks = _ticks(min([0.0, *xs]), max([0.0, *xs]))
    low, high = ticks[0], ticks[-1]
    z0, z1 = min(z for _, z in levels), max(z for _, z in levels)

    def px(x: float) -> float:
        return left + (x - low) / (high - low) * (width - left - right)

    def py(z: float) -> float:
        return height - bottom - (z - z0) / ((z1 - z0) or 1.0) * (height - top - bottom)

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="sans-serif" font-size="11">'
        ),
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="24" font-size="14">{escape(title)}</text>',
    ]
    for x in ticks:
        stroke = "#64748b" if x == 0 else "#e2e8f0"
        parts.append(
            f'<path d="M{px(x):.1f} {top}V{height - bottom}" stroke="{stroke}"/>'
            f'<text x="{px(x):.1f}" y="{height - bottom + 16}" text-anchor="middle">{x:g}</text>'
        )
    parts += [
        f'<path d="M{left} {py(z):.1f}H{width - right}" stroke="#e2e8f0"/>'
        f'<text x="{left - 6}" y="{py(z) + 4:.1f}" text-anchor="end">'
        f"{escape(name)} ({z:g} m)</text>"
        for name, z in levels
    ]
    parts.append(
        f'<text x="{(left + width - right) / 2:.0f}" y="{height - bottom + 36}" '
        f'text-anchor="middle">{escape(axis_title)}</text>'
    )
    for i, (name, colour, points) in enumerate(series):
        line = " ".join(f"{px(x):.1f},{py(z):.1f}" for x, z in points)
        at = left + i * (width - left - right) / max(len(series), 1)
        parts.append(
            f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{line}"/>'
            f'<path d="M{at:.0f} {height - 18}h18" stroke="{colour}" stroke-width="2"/>'
            f'<text x="{at + 23:.0f}" y="{height - 14}">{escape(name)}</text>'
        )
    return "\n".join([*parts, "</svg>"]) + "\n"


_BLUE, _RED, _GREEN, _AMBER = "#1d4ed8", "#dc2626", "#059669", "#d97706"


# ─────────────────────────────── the windows ───────────────────────────────


@feature(
    "femCharts.utilisationChart",
    "Utilisation Chart",
    part="fem",
    fields=[text("memberFilter", "Member filter (blank = all)", "")],
    requires_project=True,
)
def utilisation_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart demand-to-capacity utilisation ratios across designed structural members."""
    checked = design_results.members(ctx)
    wanted = values["memberFilter"].strip()
    names = [m["member"] for m in checked]
    try:
        kept = set(matching(names, wanted))
    except FeatureInputError:
        # A part of the name, such as a storey's.
        kept = {n for n in names if wanted.lower() in n.lower()}
    rows = [
        {
            "member": m["member"],
            "kind": str(m.get("kind", "")),
            "utilisation": m["utilisation"],
            "check": str(m["governingCheck"].get("name") or ""),
            "combination": str(m["governingCheck"].get("combination") or ""),
            "ok": m["ok"],
        }
        for m in checked
        if m["member"] in kept
    ]
    if not rows:
        raise FeatureInputError(f"The design run checked no member with {wanted!r} in its name.")
    rows.sort(key=lambda r: -r["utilisation"])
    bands = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0), (1.0, math.inf)]
    notes = ["Demand to capacity ratios of the design run; each member's governing check."]
    return result(
        summary={
            "memberCount": len(rows),
            "peakUtilisation": rows[0]["utilisation"],
            "governingMember": rows[0]["member"],
            "governingCheck": rows[0]["check"],
            "failing": sum(1 for r in rows if not r["ok"]),
        },
        tables=[
            table(
                "Member utilisation chart series",
                [
                    ("member", "Member"),
                    ("kind", "Kind"),
                    ("utilisation", "DCR"),
                    ("check", "Governing check"),
                    ("combination", "Combination"),
                    ("ok", "OK"),
                ],
                design_results.capped(rows, notes),
            ),
            table(
                "Members by utilisation",
                [("band", "DCR"), ("members", "Members")],
                [
                    {
                        "band": f"over {a:g}" if math.isinf(b) else f"{a:g} to {b:g}",
                        "members": sum(
                            1
                            for r in rows
                            if (a < r["utilisation"] or a == 0) and r["utilisation"] <= b
                        ),
                    }
                    for a, b in bands
                ],
            ),
        ],
        notes=notes,
    )


@feature(
    "femCharts.storyDriftChart",
    "Story Drift Chart",
    part="fem",
    fields=[text("caseFilter", "Load case filter (blank = all lateral)", "")],
    requires_project=True,
)
def story_drift_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart inter-storey drift ratios per floor against the allowable code drift limit."""
    resp = _responses(ctx)
    allow = _elastic_limit(resp)
    filt = values["caseFilter"].strip().lower()
    if filt:
        every = [*resp["cases"], *resp["combinations"]]
        chosen = [c for c in every if filt in (c["code"].lower(), c["label"].lower())] or [
            c for c in every if filt in c["label"].lower()
        ]
        if not chosen:
            story_results.find(resp["cases"], values["caseFilter"])
    else:
        chosen = [
            c for c in resp["cases"] if story_results.is_seismic(c) or story_results.is_wind(c)
        ]
    rows = []
    for c in chosen:
        limit = allow if story_results.is_seismic(c) else None
        for lv in c["levels"]:
            drifts = [abs(lv[k]) for k in ("driftX", "driftY") if lv.get(k) is not None]
            if not drifts:
                continue
            rows.append(
                {
                    "case": c["label"],
                    "level": lv["name"],
                    "elevM": float(lv["z"]),
                    "driftX": abs(lv["driftX"]) if lv.get("driftX") is not None else None,
                    "driftY": abs(lv["driftY"]) if lv.get("driftY") is not None else None,
                    "limit": limit,
                    "ratio": max(drifts) / limit if limit else None,
                    "peak": max(drifts),
                }
            )
    if not rows:
        raise FeatureInputError(
            "The last analysis has no storey drifts of lateral load cases. Name a case, or run the "
            "analysis with wind or earthquake loads."
        )
    top = max(rows, key=lambda r: r["peak"])
    judged = [r for r in rows if r["ratio"] is not None]
    worst = max(judged, key=lambda r: r["ratio"], default=None)
    notes = ["Elastic drift ratios of the unfactored cases, or of the combination named."]
    notes.append(
        "The limit is the allowable seismic design drift times I / Cd, for the seismic cases "
        "only. Storey Drift has the check."
        if allow
        else "The code pack in force gives no seismic drift limit."
    )
    return result(
        summary={
            "points": len(rows),
            "maxDrift": top["peak"],
            "direction": "X" if top["driftX"] == top["peak"] else "Y",
            "governingCase": top["case"],
            "atLevel": top["level"],
            "limit": allow,
            "seismicDriftToLimit": worst["ratio"] if worst else None,
        },
        tables=[
            table(
                "Storey drift chart data",
                [
                    ("case", "Case"),
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("driftX", "Drift X"),
                    ("driftY", "Drift Y"),
                    ("limit", "Elastic limit (seismic)"),
                    ("ratio", "Drift / limit"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femCharts.hingeChart",
    "Hinge Chart",
    part="fem",
    fields=[],
    requires_project=True,
)
def hinge_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart the pushover curve and the state of the hinges at the target displacement."""
    push = _responses(ctx).get("pushover") or []
    if not push:
        raise FeatureInputError(
            "The last analysis has no pushover. Add one (Project Settings, Analysis model, "
            "Pushover) and run the analysis."
        )
    cases, curve, hinges = [], [], []
    notes = ["Displacement of the control point against base shear, step by step."]
    for p in push:
        shear, disp = p["shear"], p["displacement"]
        if not shear:
            notes.append(f"{p['label']} has no converged step.")
            continue
        top = max(range(len(shear)), key=lambda k: abs(shear[k]))
        target, accepted = p.get("target") or {}, p.get("acceptance") or {}
        found = accepted.get("rows") or []
        cases.append(
            {
                "case": p["label"],
                "steps": len(shear),
                "maxShearKn": 1e-3 * abs(shear[top]),
                "maxDispMm": 1e3 * abs(disp[top]),
                "lastDispMm": 1e3 * abs(disp[-1]),
                "targetMm": 1e3 * target["target"] if target.get("available") else None,
                "checked": sum(1 for r in found if r.get("covered", True)),
                "failed": accepted.get("failed") if accepted.get("available") else None,
            }
        )
        for what in (target, accepted):
            if what and not what.get("available"):
                notes.append(f"{p['label']}: {what.get('reason')}.")
        curve += [
            {"case": p["label"], "step": k, "dispMm": 1e3 * d, "shearKn": 1e-3 * v}
            for k, (d, v) in enumerate(zip(disp, shear, strict=True))
        ]
        hinges += [
            {
                "case": p["label"],
                "member": r.get("member") or r.get("name") or r.get("element"),
                "state": r.get("state"),
                "ratio": r.get("ratio"),
                "ok": r.get("ok") if r.get("covered", True) else None,
            }
            for r in found
        ]
    if not cases:
        raise FeatureInputError("No pushover of the last analysis has a converged step.")
    tables = [
        table(
            "Pushover cases",
            [
                ("case", "Case"),
                ("steps", "Steps"),
                ("maxShearKn", "Peak V", "kN"),
                ("maxDispMm", "Δ at peak V", "mm"),
                ("lastDispMm", "Δ at the last step", "mm"),
                ("targetMm", "Target Δ", "mm"),
                ("checked", "Hinges checked"),
                ("failed", "Beyond the limit"),
            ],
            cases,
        ),
        table(
            "Pushover curve",
            [
                ("case", "Case"),
                ("step", "Step"),
                ("dispMm", "Δ", "mm"),
                ("shearKn", "Base shear", "kN"),
            ],
            listed(curve, notes),
        ),
    ]
    if hinges:
        tables.append(
            table(
                "Hinges at the target displacement",
                [
                    ("case", "Case"),
                    ("member", "Member"),
                    ("state", "State"),
                    ("ratio", "Demand / limit"),
                    ("ok", "OK"),
                ],
                listed(hinges, notes),
            )
        )
    best = max(cases, key=lambda c: c["maxShearKn"])
    return result(
        summary={
            "pushoverCases": len(cases),
            "peakShearKn": best["maxShearKn"],
            "peakCase": best["case"],
        },
        tables=tables,
        notes=notes,
    )


_STOREY_QUANTITIES = {
    "displacement": ("maxU{}Mm", "U", "mm", "displacement"),
    "drift": ("drift{}", "Drift ", "", "drift"),
    "shear": ("shear{}Kn", "V", "kN", "storey shear"),
}


@feature(
    "femCharts.compareCases",
    "Compare Cases",
    part="fem",
    fields=[
        text("caseA", "First case label", "EX", help=_CASE_HELP),
        text("caseB", "Second case label", "EY", help=_CASE_HELP),
        select(
            "quantity",
            "Quantity",
            [
                ("displacement", "Storey displacement"),
                ("drift", "Storey drift ratio"),
                ("shear", "Storey shear"),
            ],
            "displacement",
        ),
    ],
    requires_project=True,
)
def compare_cases(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare the same storey response of two load cases, in X and in Y, level by level."""
    resp = _responses(ctx)
    ra, rb = _any_case(resp, values["caseA"]), _any_case(resp, values["caseB"])
    pattern, symbol, unit, name = _STOREY_QUANTITIES[values["quantity"]]
    keys = {
        "X": pattern.format("x" if "U{}" in pattern else "X"),
        "Y": pattern.format("y" if "U{}" in pattern else "Y"),
    }
    others = {(lv["name"], lv["z"]): lv for lv in rb["levels"]}
    rows = []
    for lv in ra["levels"]:
        other = others.get((lv["name"], lv["z"]), {})
        row = {"level": lv["name"], "elevM": lv["z"]}
        for axis, key in keys.items():
            row[f"a{axis}"], row[f"b{axis}"] = lv.get(key), other.get(key)
        rows.append(row)

    def largest(side: str) -> dict[str, Any]:
        found = [
            (abs(r[f"{side}{axis}"]), r[f"{side}{axis}"], axis, r["level"])
            for r in rows
            for axis in keys
            if r[f"{side}{axis}"] is not None
        ]
        if not found:
            case = ra if side == "a" else rb
            raise FeatureInputError(f"{case['label']} has no {name}.")
        _, value, axis, level = max(found, key=lambda f: f[0])
        return {"value": value, "axis": axis, "level": level}

    a, b = largest("a"), largest("b")
    return result(
        summary={
            "caseA": ra["label"],
            "caseB": rb["label"],
            "quantity": f"{name} [{unit}]" if unit else name,
            "largestA": a["value"],
            "largestAAt": f"{a['axis']}, {a['level']}",
            "largestB": b["value"],
            "largestBAt": f"{b['axis']}, {b['level']}",
        },
        tables=[
            table(
                f"Storey {name.removeprefix('storey ')} of the two cases",
                [
                    ("level", "Level"),
                    ("elevM", "Elevation", "m"),
                    *(
                        (f"{side}{axis}", f"{case['code']}: {symbol}{axis.lower()}", unit)
                        if unit
                        else (f"{side}{axis}", f"{case['code']}: {symbol}{axis.lower()}")
                        for axis in keys
                        for side, case in (("a", ra), ("b", rb))
                    ),
                ],
                rows,
            )
        ],
        notes=["The largest value of each level, with its sign. Blank: the case has none there."],
    )


def _chart_sources(ctx: FeatureContext, kind: str) -> tuple[str, list[str]]:
    """What a kind of chart is drawn from, and the results of the run that have it."""
    if kind == "utilisation":
        return "Checked members of the design run", [
            m["member"] for m in design_results.members(ctx)
        ]
    if kind == "moment":
        return "Member forces", [str(e["label"]) for e in table_results.entries(ctx, "members")]
    resp = _responses(ctx)
    keys = ("driftX", "driftY") if kind == "drift" else ("shearXKn", "shearYKn")
    return (
        "Storey drifts" if kind == "drift" else "Storey shears",
        [
            c["label"]
            for c in resp["cases"]
            if (story_results.is_seismic(c) or story_results.is_wind(c))
            and any(lv.get(k) is not None for lv in c["levels"] for k in keys)
        ],
    )


@feature(
    "femCharts.chartTemplates",
    "Chart Templates",
    part="fem",
    fields=[
        text("templateName", "Template name", "storey-drift-standard"),
        select(
            "chartKind",
            "Chart type",
            [
                ("drift", "Storey drift vs limit"),
                ("shear", "Storey shear profile"),
                ("moment", "Member bending diagram"),
                ("utilisation", "DCR bar chart"),
            ],
            "drift",
        ),
    ],
    requires_project=True,
)
def chart_templates(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Save a chart type with the results of the last run it can show as a template."""
    kind = values["chartKind"]
    source, series = _chart_sources(ctx, kind)
    if not series:
        raise FeatureInputError(f"The last analysis has no {source.lower()} to chart.")
    name = values["templateName"].strip() or "chart-template"
    tpl = {
        "name": name,
        "kind": kind,
        "source": source,
        "series": series,
        "gridlines": True,
        "showLimits": True,
    }
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name).strip("-") or "chart"
    path = export_fem_file(ctx, f"chart-template-{safe}.json", format_json(tpl))
    notes = [f"{source}: {len(series)} series. Saved to 08 FEM/exports/{path.name}."]
    return result(
        summary={
            "templateName": name,
            "chartKind": kind,
            "matchingCases": len(series),
            "templatePath": str(path),
        },
        tables=[
            table(
                "Series of the template",
                [("order", "Order"), ("series", source)],
                listed([{"order": i + 1, "series": s} for i, s in enumerate(series)], notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femCharts.annotateChart",
    "Annotate Chart",
    part="fem",
    fields=[
        number(
            "limitValue",
            "Drift ratio of the limit line (0 = the code's, elastic)",
            0.0,
            min=0.0,
            help="Of the elastic drifts. The code's limit is for the seismic cases.",
        ),
        text("annotationText", "Callout label", "Above the drift limit"),
    ],
    requires_project=True,
)
def annotate_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Draw a limit line on the storey drift chart and call out the storeys that reach it."""
    resp = _responses(ctx)
    own = values["limitValue"] > 0
    lim = values["limitValue"] if own else _elastic_limit(resp)
    if lim is None:
        raise FeatureInputError(
            "The code pack in force gives no seismic drift limit. Enter the value of the line."
        )
    drifts = []
    for c in resp["cases"]:
        if not (story_results.is_seismic(c) or (own and story_results.is_wind(c))):
            continue
        drifts += [
            {"case": c["label"], "level": lv["name"], "direction": k[-1], "value": abs(lv[k])}
            for lv in c["levels"]
            for k in ("driftX", "driftY")
            if lv.get(k) is not None
        ]
    if not drifts:
        raise FeatureInputError(
            "The last analysis has no storey drifts of "
            + ("lateral load cases." if own else "seismic cases.")
        )
    callouts = [
        {**d, "ratio": d["value"] / lim, "label": values["annotationText"]}
        for d in sorted(drifts, key=lambda d: -d["value"])
        if d["value"] >= lim
    ]
    top = max(drifts, key=lambda d: d["value"])
    return result(
        summary={
            "limitValue": lim,
            "annotationsGenerated": len(callouts),
            "largestDrift": top["value"],
            "governingCase": top["case"],
            "atLevel": top["level"],
        },
        tables=[
            table(
                "Chart threshold annotations",
                [
                    ("case", "Case"),
                    ("level", "Level"),
                    ("direction", "Direction"),
                    ("value", "Drift ratio"),
                    ("ratio", "Drift / line"),
                    ("label", "Annotation"),
                ],
                callouts,
            )
        ],
        notes=[
            "Elastic drift ratios of the "
            + (
                "lateral load cases; the line is the value entered."
                if own
                else "seismic cases; the line is the allowable design drift times I / Cd."
            ),
            f"{len(callouts)} of {len(drifts)} storey drifts reach the line.",
        ],
    )


@feature(
    "femCharts.exportChart",
    "Export Chart",
    part="fem",
    fields=[
        select("format", "Export format", [("svg", "Vector SVG"), ("csv", "Data CSV")], "svg"),
        text("caseCode", "Case code", "EX", help=_CASE_HELP),
    ],
    requires_project=True,
)
def export_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the storey displacement chart of a case as an SVG drawing or CSV data."""
    case = _any_case(_responses(ctx), values["caseCode"])
    rows = [
        {"level": lv["name"], "z": lv["z"], "ux": lv.get("maxUxMm"), "uy": lv.get("maxUyMm")}
        for lv in case["levels"]
    ]
    found = [
        (abs(r[k]), r[k], k, r["level"]) for r in rows for k in ("ux", "uy") if r[k] is not None
    ]
    if not found:
        raise FeatureInputError(f"{case['label']} has no storey displacements.")
    if values["format"] == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["level", "z_m", "maxUxMm", "maxUyMm"])
        w.writerows(["" if v is None else v for v in r.values()] for r in rows)
        path = export_fem_file(ctx, "chart-export.csv", buf.getvalue())
    else:
        svg = profile_svg(
            f"Storey displacement: {case['label']}",
            "Largest displacement of the level [mm]",
            [
                (name, colour, [(r[k], r["z"]) for r in rows if r[k] is not None])
                for name, colour, k in (("Ux", _BLUE, "ux"), ("Uy", _RED, "uy"))
            ],
            [(str(r["level"]), float(r["z"])) for r in rows],
        )
        path = export_fem_file(ctx, "chart-export.svg", svg)
    _, value, key, level = max(found, key=lambda f: f[0])
    return result(
        summary={
            "case": case["label"],
            "points": len(rows),
            "largestMm": value,
            "largestAt": f"{key.capitalize()}, {level}",
            "exportPath": str(path),
        },
        tables=[
            table(
                "Exported chart series",
                [("level", "Level"), ("z", "Elev", "m"), ("ux", "Ux", "mm"), ("uy", "Uy", "mm")],
                rows,
            )
        ],
        notes=[f"Saved to 08 FEM/exports/{path.name}."],
    )


@feature(
    "femCharts.copyToReport",
    "Copy to Report",
    part="fem",
    fields=[
        text("caption", "Figure caption", "Storey Lateral Displacement Envelope"),
        source_field(),
    ],
    requires_project=True,
)
def copy_to_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Save the storey displacement envelope as a figure with its caption and data."""
    rows, count = storey_envelope(ctx, values["source"])
    caption = values["caption"].strip() or "Storey displacement envelope"
    kind = "load cases" if values["source"] == "cases" else "design combinations"
    svg = profile_svg(
        caption,
        f"Displacement [mm], envelope of {count} {kind}",
        [
            (name, colour, [(r[key], r["elevM"]) for r in rows if key in r])
            for name, colour, key in (
                ("Ux min", _BLUE, "minUxMm"),
                ("Ux max", _GREEN, "maxUxMm"),
                ("Uy min", _RED, "minUyMm"),
                ("Uy max", _AMBER, "maxUyMm"),
            )
        ],
        [(r["level"], r["elevM"]) for r in rows],
    )
    figure = export_fem_file(ctx, "report-chart-figure.svg", svg)
    data = {"caption": caption, "figure": figure.name, "results": count, "levels": rows}
    path = export_fem_file(ctx, "report-chart-figure.json", format_json(data))
    return result(
        summary={
            "caption": caption,
            "casesIncluded": count,
            **storey_peak(rows),
            "figurePath": str(figure),
        },
        tables=[table("Data of the figure", STOREY_COLUMNS, rows)],
        notes=[
            (
                f"Saved to 08 FEM/exports: {figure.name} (the drawing) and {path.name} (caption and "
                "data)."
            )
        ],
    )


@feature(
    "femCharts.chartData",
    "Chart Data",
    part="fem",
    fields=[text("caseFilter", "Case (blank = all load cases)", "", help=_CASE_HELP)],
    requires_project=True,
)
def chart_data(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the numbers behind the storey charts: displacements, drifts and storey shears."""
    resp = _responses(ctx)
    wanted = values["caseFilter"].strip()
    chosen = [_any_case(resp, wanted)] if wanted else resp["cases"]
    rows = [
        {
            "case": c["label"],
            "level": lv["name"],
            "zM": lv["z"],
            "uxMm": lv.get("maxUxMm"),
            "uyMm": lv.get("maxUyMm"),
            "driftX": lv.get("driftX"),
            "driftY": lv.get("driftY"),
            "shearXKn": lv.get("shearXKn"),
            "shearYKn": lv.get("shearYKn"),
        }
        for c in chosen
        for lv in c["levels"]
    ]
    if not rows:
        raise FeatureInputError("The last analysis has no storey results.")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["case", "level", "z_m", "maxUxMm", "maxUyMm", "driftX", "driftY"]
        + ["shearXKn", "shearYKn"]
    )
    w.writerows(["" if v is None else v for v in r.values()] for r in rows)
    path = export_fem_file(ctx, "chart-data.csv", buf.getvalue())
    notes = [f"Saved to 08 FEM/exports/{path.name}. Blank: the result has no such value there."]
    return result(
        summary={"casesExported": len(chosen), "rowsExported": len(rows), "csvPath": str(path)},
        tables=[
            table(
                "Chart data table",
                [
                    ("case", "Case"),
                    ("level", "Level"),
                    ("zM", "Elev", "m"),
                    ("uxMm", "Ux", "mm"),
                    ("uyMm", "Uy", "mm"),
                    ("driftX", "Drift X"),
                    ("driftY", "Drift Y"),
                    ("shearXKn", "Vx", "kN"),
                    ("shearYKn", "Vy", "kN"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


def _member_results(
    ctx: FeatureContext, member: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The deflections along a member at its fine stations, and the results there are, as
    :func:`table_results.choose` reads them."""
    from saengine.fem import member_detail

    try:
        found = member_detail.member_forces(*require_results(ctx), member)
    except ValueError as error:
        raise FeatureInputError(f"{str(error)[0].upper()}{str(error)[1:]}.") from error
    entries = [
        {**r, "group": "case" if r["kind"] == "static" else "combination"} for r in found["results"]
    ]
    if not entries:
        raise FeatureInputError(f"The last analysis has no static results of {member}.")
    return found, entries


@feature(
    "femCharts.forceCharts",
    "Force Charts",
    part="fem",
    fields=[
        text(
            "memberId",
            "Member",
            "",
            help="Blank: the member with the largest moment M3 of the case or envelope.",
        ),
        text(
            "caseFilter",
            "Case or combination",
            "",
            help="Blank: the envelope of all design combinations.",
        ),
    ],
    requires_project=True,
)
def force_charts(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart the axial force, shears, torsion and moments along a member: of a case, or the envelope."""
    wanted = values["caseFilter"].strip()
    if wanted:
        found = table_results.pick(ctx, "members", wanted)
        forces = stack([found], [found.label])
        label, ranged = found.label, found.has("M3min")
    else:
        forces = collect(ctx)
        label, ranged = f"envelope of {len(forces.names)} design combinations", True
    if values["memberId"].strip():
        member = member_called(forces.members, values["memberId"])
    else:
        top = governing(*extremes(forces, "M3", np.arange(len(forces.members))))
        member = forces.members[top.row]
    rows = [
        {
            "station": float(forces.stations[i]),
            **(
                {f"{c}min": float(forces.low[c][:, i].min()) for c in UNITS}
                | {f"{c}max": float(forces.high[c][:, i].max()) for c in UNITS}
                if ranged
                else {c: float(forces.high[c][0, i]) for c in UNITS}
            ),
        }
        for i in forces.rows_of()[member]
    ]
    columns = [("station", "Station", "m")] + [
        (f"{c}{s}", f"{c} {s}".strip(), u)
        for c, u in UNITS.items()
        for s in (("min", "max") if ranged else ("",))
    ]
    peak = {}
    for c, unit in UNITS.items():
        keys = (f"{c}min", f"{c}max") if ranged else (c,)
        value, station = max(
            ((r[k], r["station"]) for r in rows for k in keys),
            key=lambda f: (abs(f[0]), f[0]),
        )
        peak[c] = {"force": c, "value": value, "unit": unit, "station": station}
    return result(
        summary={
            "member": member,
            "case": label,
            "largestM3KnM": peak["M3"]["value"],
            "atStationM": peak["M3"]["station"],
            "largestV2Kn": peak["V2"]["value"],
            "largestPKn": peak["P"]["value"],
        },
        tables=[
            table(f"Forces along {member} ({label})", columns, rows),
            table(
                "Largest magnitudes, with their signs",
                [("force", "Force"), ("value", "Value"), ("unit", "Unit"), ("station", "at", "m")],
                list(peak.values()),
            ),
        ],
        notes=[
            SIGNS,
            "At the ends of the member the forces are those where the rigid zone of the joint begins.",
            *([forces.note] if forces.note else []),
            *(
                ["The least and greatest values of a station need not act together."]
                if ranged
                else []
            ),
        ],
    )


@feature(
    "femCharts.deflectionChart",
    "Deflection Chart",
    part="fem",
    fields=[
        text(
            "caseFilter",
            "Case or combination",
            "",
            help="Blank: the first design combination.",
        ),
        text(
            "memberId",
            "Member",
            "",
            help="Blank: the joints of the building. A member: its deflected shape.",
        ),
    ],
    requires_project=True,
)
def deflection_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart the displacements of the joints, or the deflected shape of one member."""
    member = values["memberId"].strip()
    if member:
        first = table_results.pick(ctx, "members")
        member = member_called(dict.fromkeys(str(r["Member"]) for r in first.rows), member)
        detail, results = _member_results(ctx, member)
        one = table_results.choose(results, values["caseFilter"])
        rows = [
            {
                "station": float(x),
                "u2": 1e3 * float(d[1]) + 0.0,
                "u3": 1e3 * float(d[2]) + 0.0,
                "Ux": 1e3 * float(g[0]) + 0.0,
                "Uy": 1e3 * float(g[1]) + 0.0,
                "Uz": 1e3 * float(g[2]) + 0.0,
            }
            for x, d, g in zip(
                detail["stations"], one["deflection"], one["displacement"], strict=True
            )
        ]
        value, key, station = max(
            ((r[k], k, r["station"]) for r in rows for k in ("u2", "u3")), key=lambda f: abs(f[0])
        )
        return result(
            summary={
                "member": member,
                "case": one["label"],
                "largestDeflectionMm": value,
                "direction": key,
                "atStationM": station,
                "lengthM": float(detail["length"]),
            },
            tables=[
                table(
                    f"Deflected shape of {member} ({one['label']})",
                    [
                        ("station", "Station", "m"),
                        ("u2", "Deflection u2", "mm"),
                        ("u3", "Deflection u3", "mm"),
                        ("Ux", "Ux", "mm"),
                        ("Uy", "Uy", "mm"),
                        ("Uz", "Uz", "mm"),
                    ],
                    rows,
                )
            ],
            notes=[
                (
                    "u2 and u3: from the line between the member's ends, in its own axes (u2 of a beam "
                    "is up). Ux, Uy, Uz: of the point itself, in global axes. From the analysis, "
                    "without creep."
                )
            ],
        )
    found = table_results.pick(ctx, "displacements", values["caseFilter"])
    found.need("Point", "Ux", "Uy", "Uz")
    top = []
    for key in ("Ux", "Uy", "Uz"):
        row = max(found.rows, key=lambda r: abs(r[key]))
        top.append({"component": key, "value": row[key], "point": row["Point"]})
    notes = list(found.notes)
    return result(
        summary={
            "case": found.label,
            "nodes": len(found.rows),
            **{f"largest{t['component']}Mm": t["value"] for t in top},
            "largestUzAt": top[2]["point"],
        },
        tables=[
            table(
                "Largest displacements of the joints",
                [("component", "Direction"), ("value", "Value", "mm"), ("point", "Point")],
                top,
            ),
            table(
                f"Displacements ({found.label})",
                [(k, t, u) if u else (k, t) for k, t, u in found.columns],
                listed(found.rows, notes),
            ),
        ],
        notes=notes,
    )


@feature(
    "femCharts.timeSeriesChart",
    "Time Series Chart",
    part="fem",
    fields=[case_field(), node_field(), quantity_field(), axis_field()],
    requires_project=True,
)
def time_series_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Chart a response of a time history of the last analysis against time."""
    count = len(transient_entries(ctx))
    found = history(ctx, values["caseName"], values["nodeId"], values["quantity"], values["axis"])
    top = peaks(found)
    rows = [
        {"tS": float(t), "value": float(v)} for t, v in zip(found.time, found.values, strict=True)
    ]
    notes = {
        "disp": ["Displacements are from the position under the dead loads."],
        "vel": ["Velocities are relative to the ground."],
        "accel": ["Accelerations are absolute (with the ground's)."],
    }.get(values["quantity"], [])
    return result(
        summary={
            "transientCases": count,
            "case": found.case,
            "response": found.name,
            "point": found.point,
            "unit": found.unit,
            "steps": len(rows),
            **top,
        },
        tables=[
            table(
                found.source,
                [("tS", "t", "s"), ("value", found.name.capitalize(), found.unit)],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femCharts.histogramChart",
    "Histogram Chart",
    part="fem",
    fields=[
        number("bins", "Number of histogram bins", 10, min=3, max=40),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def histogram_chart(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show how many members have a small, middling or large governing force."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    found = envelope_rows(forces, component)
    sizes = [(max(abs(r["minVal"]), abs(r["maxVal"])), r["member"]) for r in found]
    top, member = max(sizes, key=lambda s: s[0])
    if top == 0:
        raise FeatureInputError(f"{component} is zero in every member.")
    counts, edges = np.histogram([v for v, _ in sizes], bins=int(values["bins"]), range=(0.0, top))
    rows, below = [], 0
    for i, count in enumerate(counts):
        below += int(count)
        rows.append(
            {
                "from": float(edges[i]),
                "to": float(edges[i + 1]),
                "count": int(count),
                "cumulativePct": 100.0 * below / len(sizes),
            }
        )
    return result(
        summary={
            "samples": len(sizes),
            "bins": len(rows),
            "component": component,
            "unit": unit,
            "largest": top,
            "governingMember": member,
            "median": float(np.median([v for v, _ in sizes])),
        },
        tables=[
            table(
                f"Members by their largest |{component}|",
                [
                    ("from", "From", unit),
                    ("to", "To", unit),
                    ("count", "Members"),
                    ("cumulativePct", "Members up to here", "%"),
                ],
                rows,
            )
        ],
        notes=[
            f"One value per member: its largest magnitude over {len(forces.names)} "
            + ("load cases." if values["source"] == "cases" else "design combinations."),
            *([forces.note] if forces.note else []),
        ],
    )


@feature(
    "femCharts.scatterPlot",
    "Scatter Plot",
    part="fem",
    fields=[
        text(
            "memberFilter",
            "Member filter (blank = all)",
            "",
            help="Member ids or the start of them (C for the columns), separated by commas.",
        ),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def scatter_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Plot the axial force of each member against the moment that acts with it."""
    component = values["component"]
    if component == "P":
        raise FeatureInputError("Choose the force to plot against the axial force P.")
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    p, m = (forces.low["P"], forces.high["P"]), (forces.low[component], forces.high[component])
    rows: list[dict[str, Any]] = []
    ranged = False
    for member, at in forces.rows_of(values["memberFilter"]).items():
        points = []
        for what, (low, high) in ((f"Largest {component}", m), ("Largest P", p)):
            size = np.maximum(np.abs(low[:, at]), np.abs(high[:, at]))
            k, j = np.unravel_index(int(np.argmax(size)), size.shape)
            points.append((what, int(k), int(at[j])))
        for what, k, i in points:
            # A response spectrum combination has a range of each: its corners.
            corners = dict.fromkeys((float(a[k, i]), float(b[k, i])) for a in p for b in m)
            ranged = ranged or len(corners) > 1
            rows += [
                {
                    "member": member,
                    "axialKn": a,
                    "momentKnm": b,
                    "station": float(forces.stations[i]),
                    "case": forces.names[k],
                    "point": what,
                }
                for a, b in corners
            ]
    xs = np.array([r["axialKn"] for r in rows])
    ys = np.array([abs(r["momentKnm"]) for r in rows])
    # Without a spread in both there is no correlation to speak of; that is not zero.
    corr = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 1e-9 and ys.std() > 1e-9 else None
    low = min(rows, key=lambda r: r["axialKn"])
    top = max(rows, key=lambda r: abs(r["momentKnm"]))
    notes = [
        "Two points per member: its largest moment with the axial force there, and its largest "
        "axial force with the moment there, each pair of one result at one station."
        if unit == "kN·m"
        else f"Two points per member: its largest {component} with P there, and the reverse.",
        SIGNS,
    ]
    if forces.note:
        notes.append(forces.note)
    if ranged:
        notes.append(
            "A response spectrum combination gives a range of each force: its corners are plotted."
        )
    return result(
        summary={
            "points": len(rows),
            "largestCompressionKn": min(low["axialKn"], 0.0),
            "compressionMember": low["member"] if low["axialKn"] < 0 else None,
            f"largest{component}": top["momentKnm"],
            f"largest{component}Member": top["member"],
            "correlation": corr,
        },
        tables=[
            table(
                f"P and {component} acting together",
                [
                    ("member", "Member"),
                    ("point", "Point"),
                    ("axialKn", "P", "kN"),
                    ("momentKnm", component, unit),
                    ("station", "Station", "m"),
                    ("case", "Result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=[*notes, f"The correlation is of P with |{component}|."],
    )


@feature(
    "femCharts.axisScales",
    "Axis Scales",
    part="fem",
    fields=[
        select(
            "xScale",
            "X-axis scale",
            [("linear", "Linear"), ("log", "Logarithmic (base 10)")],
            "linear",
        ),
        select(
            "yScale",
            "Y-axis scale",
            [("linear", "Linear"), ("log", "Logarithmic (base 10)")],
            "linear",
        ),
    ],
    requires_project=True,
)
def axis_scales(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Set the scales of the storey displacement chart and their bounds from the load cases."""
    cases = _responses(ctx)["cases"]
    moves = [
        abs(lv[k])
        for c in cases
        for lv in c["levels"]
        for k in ("maxUxMm", "maxUyMm")
        if lv.get(k) is not None
    ]
    if not moves or max(moves) == 0:
        raise FeatureInputError("The last analysis has no storey displacements of load cases.")
    heights = [float(lv["z"]) for c in cases for lv in c["levels"]]
    rows = []
    for axis, what, unit, found in (
        ("X", "|Displacement|", "mm", moves),
        ("Y", "Elevation", "m", heights),
    ):
        scale = values[f"{axis.lower()}Scale"]
        top = max(found)
        if scale == "log":
            # Numbers a thousand times below the largest are noise of the solution.
            positive = [v for v in found if v > 1e-3 * top]
            low = 10.0 ** math.floor(math.log10(min(positive)))
            high = 10.0 ** math.ceil(math.log10(top) - 1e-9)
        else:
            low, high = min(0.0, min(found)), _ticks(0.0, top)[-1]
        rows.append(
            {"axis": axis, "quantity": what, "unit": unit, "scale": scale}
            | {"dataMax": top, "minVal": low, "maxVal": high}
        )
    return result(
        summary={"xScale": values["xScale"], "yScale": values["yScale"], "cases": len(cases)},
        tables=[
            table(
                "Axes of the storey displacement chart",
                [
                    ("axis", "Axis"),
                    ("quantity", "Quantity"),
                    ("unit", "Unit"),
                    ("scale", "Scale"),
                    ("dataMax", "Largest value"),
                    ("minVal", "Axis from"),
                    ("maxVal", "Axis to"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "A logarithmic axis has no zero: it starts at the power of ten below the smallest "
                "value above a thousandth of the largest."
            )
        ]
        if "log" in (values["xScale"], values["yScale"])
        else [],
    )


@feature(
    "femCharts.dualAxis",
    "Dual Axis",
    part="fem",
    fields=[text("caseCode", "Load case code", "EX", help=_CASE_HELP)],
    requires_project=True,
)
def dual_axis(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Pair storey displacement [mm] with storey shear [kN] on primary and secondary chart axes."""
    case = _any_case(_responses(ctx), values["caseCode"])
    if not case["levels"]:
        raise FeatureInputError(f"{case['label']} has no storey results.")
    top = case["levels"][-1]
    axis = "Y" if abs(top.get("maxUyMm") or 0.0) > abs(top.get("maxUxMm") or 0.0) else "X"
    rows = [
        {
            "level": lv["name"],
            "elevM": lv["z"],
            "dispMm": lv.get(f"maxU{axis.lower()}Mm"),
            "shearKn": lv.get(f"shear{axis}Kn"),
        }
        for lv in case["levels"]
    ]
    shears = [r for r in rows if r["shearKn"] is not None]
    largest = max(shears, key=lambda r: abs(r["shearKn"]), default=None)
    return result(
        summary={
            "case": case["label"],
            "direction": axis,
            "levels": len(rows),
            "roofDisplacementMm": rows[-1]["dispMm"],
            "largestShearKn": largest["shearKn"] if largest else None,
        },
        tables=[
            table(
                "Dual-axis displacement & shear data",
                [
                    ("level", "Level"),
                    ("elevM", "Elev", "m"),
                    ("dispMm", f"Primary: U{axis.lower()}", "mm"),
                    ("shearKn", f"Secondary: V{axis.lower()}", "kN"),
                ],
                rows,
            )
        ],
        notes=[
            "The direction the roof moves most. The shear is of the storey below the level: the "
            "base has none."
            if largest
            else "This result has no storey shears."
        ],
    )


@feature(
    "femCharts.legendSettings",
    "Legend Settings",
    part="fem",
    fields=[
        select(
            "position",
            "Legend placement",
            [("topRight", "Top Right"), ("bottom", "Bottom"), ("outsideRight", "Outside Right")],
            "topRight",
        )
    ],
    requires_project=True,
)
def legend_settings(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Build ordered legend entries from active result cases in 08 FEM/model.results."""
    out_dir, _ = require_results(ctx)
    manifest = load_manifest(out_dir)
    rows = [
        {"order": i + 1, "label": str(c.get("case_name", "")), "position": values["position"]}
        for i, c in enumerate(manifest.get("cases", []))
    ]
    return result(
        summary={"legendEntries": len(rows), "position": values["position"]},
        tables=[
            table(
                "Chart legend series",
                [("order", "Order"), ("label", "Series Label"), ("position", "Placement")],
                rows,
            )
        ],
        notes=["Maintains consistent case ordering across multi-series charts."],
    )


@feature(
    "femCharts.gridlines",
    "Gridlines",
    part="fem",
    fields=[
        checkbox("majorGrid", "Show major gridlines", True),
        checkbox("minorGrid", "Show minor sub-gridlines", False),
        number("majorDivisions", "Target major tick intervals", 5, min=2, max=20),
    ],
    requires_project=True,
)
def gridlines(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Place gridlines at round displacements over the range of the storey displacement chart."""
    moves = [
        (abs(lv[k]), c["label"])
        for c in _responses(ctx)["cases"]
        for lv in c["levels"]
        for k in ("maxUxMm", "maxUyMm")
        if lv.get(k) is not None
    ]
    peak, case = max(moves, default=(0.0, ""))
    if peak == 0:
        raise FeatureInputError("The last analysis has no storey displacements of load cases.")
    ticks = _ticks(0.0, peak, values["majorDivisions"])
    step = round_step(peak, values["majorDivisions"])
    rows = []
    for i, value in enumerate(ticks):
        if values["majorGrid"]:
            rows.append({"line": "Major", "valueMm": value})
        if values["minorGrid"] and i < len(ticks) - 1:
            rows += [{"line": "Minor", "valueMm": value + step * k / 5} for k in range(1, 5)]
    return result(
        summary={
            "majorGrid": values["majorGrid"],
            "minorGrid": values["minorGrid"],
            "stepMm": step,
            "largestMm": peak,
            "governingCase": case,
        },
        tables=[
            table("Gridlines", [("line", "Line"), ("valueMm", "Displacement", "mm")], rows),
        ],
        notes=[
            (
                "Steps of 1, 2 or 5 times a power of ten, at most as many as asked, over the largest "
                "storey displacement of the load cases."
            )
        ],
    )


@feature(
    "femCharts.axisLabels",
    "Axis Labels",
    part="fem",
    fields=[
        text("xTitle", "Horizontal axis title", "Lateral Displacement [mm]"),
        text("yTitle", "Vertical axis title", "Storey Elevation [m]"),
    ],
    requires_project=True,
)
def axis_labels(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Validate and bind SI-unit axis titles to the active chart dataset."""
    require_results(ctx)
    bare = [
        name
        for name, key in (("horizontal", "xTitle"), ("vertical", "yTitle"))
        if not re.search(r"\[[^\]]+\]", values[key])
    ]
    rows = [{"axis": "X", "title": values["xTitle"]}, {"axis": "Y", "title": values["yTitle"]}]
    return result(
        summary={"xTitle": values["xTitle"], "yTitle": values["yTitle"]},
        tables=[table("Chart axis titles", [("axis", "Axis"), ("title", "Title & Units")], rows)],
        problems=[f"The {name} axis title has no unit in brackets, such as [mm]." for name in bare],
    )


@feature(
    "femCharts.colourPalette",
    "Colour Palette",
    part="fem",
    fields=[
        select(
            "palette",
            "Palette scheme",
            [
                ("engineering", "Engineering Blue-Red"),
                ("viridis", "Viridis Perceptual"),
                ("monochrome", "Print Monochrome"),
            ],
            "engineering",
        )
    ],
    requires_project=True,
)
def colour_palette(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Assign series colours to the analysed load cases."""
    out_dir, _ = require_results(ctx)
    manifest = load_manifest(out_dir)
    palettes = {
        "engineering": ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"],
        "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725", "#31688e"],
        "monochrome": ["#111827", "#374151", "#6b7280", "#9ca3af", "#d1d5db", "#4b5563"],
    }
    cols = palettes[values["palette"]]
    rows = [
        {"case": str(c.get("case_name", "")), "hex": cols[i % len(cols)]}
        for i, c in enumerate(manifest.get("cases", []))
    ]
    return result(
        summary={"palette": values["palette"], "seriesStyled": len(rows)},
        tables=[
            table("Series colour assignments", [("case", "Case"), ("hex", "Hex Colour")], rows)
        ],
        notes=[
            (
                f"There are {len(cols)} colours: with more cases they repeat, so tell those apart by "
                "their line styles."
            )
        ]
        if len(rows) > len(cols)
        else [],
    )


@feature(
    "femCharts.lineStyles",
    "Line Styles",
    part="fem",
    fields=[number("strokeWidthPx", "Line weight", 2.0, unit="px", min=0.5, max=6.0)],
    requires_project=True,
)
def line_styles(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Configure line dash patterns and weights distinguishing static, modal, and limit series."""
    out_dir, _ = require_results(ctx)
    manifest = load_manifest(out_dir)
    rows = []
    for c in manifest.get("cases", []):
        rt = str(c.get("result_type", "StaticResults"))
        dash = "solid" if rt == "StaticResults" else ("dashed" if "Spectrum" in rt else "dotted")
        rows.append(
            {
                "case": str(c.get("case_name", "")),
                "dashPattern": dash,
                "widthPx": values["strokeWidthPx"],
            }
        )
    return result(
        summary={"strokeWidthPx": values["strokeWidthPx"], "casesStyled": len(rows)},
        tables=[
            table(
                "Series line styles",
                [("case", "Case"), ("dashPattern", "Dash"), ("widthPx", "Weight", "px")],
                rows,
            )
        ],
        notes=["Differentiates static, response-spectrum, and time-history curves visually."],
    )


@feature(
    "femCharts.markerStyles",
    "Marker Styles",
    part="fem",
    fields=[
        select(
            "marker",
            "Data point marker",
            [
                ("circle", "Circle"),
                ("square", "Square"),
                ("triangle", "Triangle"),
                ("diamond", "Diamond"),
            ],
            "circle",
        ),
        number("markerSizePx", "Marker diameter", 5.0, unit="px", min=1.0, max=16.0),
    ],
    requires_project=True,
)
def marker_styles(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Set discrete data-point marker geometry for floor levels and station plots."""
    require_results(ctx)
    rows = [{"marker": values["marker"], "sizePx": values["markerSizePx"]}]
    return result(
        summary={"marker": values["marker"], "sizePx": values["markerSizePx"]},
        tables=[
            table(
                "Chart marker configuration", [("marker", "Shape"), ("sizePx", "Size", "px")], rows
            )
        ],
        notes=["Highlights discrete floor levels or member integration stations."],
    )


@feature(
    "femCharts.chartTitle",
    "Chart Title",
    part="fem",
    fields=[
        text("title", "Main title", "Structural Response Profile"),
        text("subtitle", "Subtitle", "Model Analysis Envelope"),
    ],
    requires_project=True,
)
def chart_title(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Attach title, subtitle, and project metadata footer to result charts."""
    out_dir, _ = require_results(ctx)
    manifest = load_manifest(out_dir)
    footer = f"Cases: {len(manifest.get('cases', []))} | Source: 08 FEM/model.results"
    rows = [
        {"field": "Title", "value": values["title"]},
        {"field": "Subtitle", "value": values["subtitle"]},
        {"field": "Footnote", "value": footer},
    ]
    return result(
        summary={"title": values["title"], "subtitle": values["subtitle"]},
        tables=[table("Chart title block", [("field", "Field"), ("value", "Text")], rows)],
        notes=["Provides traceable header metadata for exported figures."],
    )


@feature(
    "femCharts.backgroundStyle",
    "Background Style",
    part="fem",
    fields=[
        select(
            "theme",
            "Background theme",
            [
                ("light", "Clean White (#FFFFFF)"),
                ("slate", "Light Slate (#F8FAFC)"),
                ("dark", "Dark Canvas (#0F172A)"),
            ],
            "light",
        )
    ],
    requires_project=True,
)
def background_style(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Configure chart canvas background and border styling for screen or print export."""
    require_results(ctx)
    colors = {
        "light": ("#FFFFFF", "#E2E8F0"),
        "slate": ("#F8FAFC", "#CBD5E1"),
        "dark": ("#0F172A", "#334155"),
    }
    bg, border = colors[values["theme"]]
    rows = [{"theme": values["theme"], "backgroundHex": bg, "borderHex": border}]
    return result(
        summary={"theme": values["theme"], "backgroundHex": bg, "borderHex": border},
        tables=[
            table(
                "Canvas styling",
                [("theme", "Theme"), ("backgroundHex", "Background"), ("borderHex", "Border")],
                rows,
            )
        ],
        notes=["Light background is recommended for printed engineering calculation reports."],
    )
