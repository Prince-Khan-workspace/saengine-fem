"""Analysis Charts - Envelopes tab: envelope creation, SRSS/linear/abs combination, governing case, and statistical envelopes.

Every window works on the member forces of whole results at the stations along each member
(:func:`collect`): the design combinations, the response spectrum ones with their least and
greatest values, or the load cases. An extreme is therefore always a value of one result at one
station, and both are named with it."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    number,
    result,
    select,
    story_results,
    table,
    table_results,
    text,
)
from saengine.features.fem_common import export_fem_file, require_results
from saengine.structural import seismic_design

#: The member forces and their units, in the member axes.
UNITS = {"P": "kN", "V2": "kN", "V3": "kN", "T": "kN·m", "M2": "kN·m", "M3": "kN·m"}
COMPONENT_OPTIONS = [
    ("M3", "Major moment M3"),
    ("V2", "Major shear V2"),
    ("P", "Axial force P"),
    ("V3", "Minor shear V3"),
    ("T", "Torsion T"),
    ("M2", "Minor moment M2"),
]
SIGNS = "Tension and sagging M3 are positive; stations are from the member's start."
#: Rows a window lists at most; the note says how many there are.
MAX_ROWS = 2000


def component_field(default: str = "M3", key: str = "component") -> Any:
    return select(key, "Force component", COMPONENT_OPTIONS, default)


def source_field() -> Any:
    return select(
        "source",
        "Results",
        [("combinations", "Design combinations"), ("cases", "Load cases")],
        "combinations",
    )


def member_filter_field() -> Any:
    return text(
        "memberFilter",
        "Member filter (blank = all)",
        "",
        help="Member ids or the start of them, separated by commas.",
    )


def listed(rows: list[dict[str, Any]], notes: list[str]) -> list[dict[str, Any]]:
    """The rows a window lists; says in ``notes`` when there are more."""
    if len(rows) > MAX_ROWS:
        notes.append(f"The first {MAX_ROWS} of {len(rows)} rows are listed.")
    return rows[:MAX_ROWS]


def matching(names: Iterable[str], wanted: str) -> list[str]:
    """The names a filter keeps, in their order: ids, or the start of them, separated by commas.
    "C1" is C1, else what follows it after a dash (C1-L2), else every name that starts so: it
    does not take C10 along. A part that matches nothing is refused, never left out."""
    found = list(names)
    kept: set[str] = set()
    for part in (p.strip() for p in wanted.split(",") if p.strip()):
        low = part.lower()
        tests: tuple[Callable[[str], bool], ...] = (
            lambda n, p=low: n == p,
            lambda n, p=low: n.startswith(f"{p}-"),
            lambda n, p=low: n.startswith(p),
        )
        chosen = next((c for t in tests if (c := {n for n in found if t(n.lower())})), None)
        if chosen is None:
            raise FeatureInputError(f"The results have no member {part!r}.")
        kept |= chosen
    return [n for n in found if n in kept] if kept else found


def member_called(names: Iterable[str], wanted: str) -> str:
    """The one member of that name, in capitals or not."""
    low = wanted.strip().lower()
    name = next((n for n in names if n.lower() == low), None)
    if name is None:
        raise FeatureInputError(f"The results have no member {wanted.strip()!r}.")
    return name


# ─────────────────────────────── member forces of whole results ───────────────────────────────


@dataclass(frozen=True)
class Forces:
    """The least and greatest member forces of several results: ``low`` and ``high`` by
    component, (results, rows); the same value in both but for a response spectrum combination."""

    names: list[str]  # the results
    members: list[str]  # of each row
    stations: np.ndarray  # of each row [m]
    low: dict[str, np.ndarray]
    high: dict[str, np.ndarray]
    note: str = ""  # what the results leave out

    def rows_of(self, wanted: str = "") -> dict[str, np.ndarray]:
        """The rows of each member the filter keeps, in the order of the tables."""
        found: dict[str, list[int]] = {}
        for i, member in enumerate(self.members):
            found.setdefault(member, []).append(i)
        return {m: np.array(found[m]) for m in matching(found, wanted)}


def bounds(forces: table_results.ResultTable, component: str) -> tuple[np.ndarray, np.ndarray]:
    """The least and greatest values of a component by row: a response spectrum combination and
    an envelope have a column for each, any other result one value."""
    if forces.has(component):
        value = np.array([r[component] for r in forces.rows], dtype=float) + 0.0
        return value, value
    forces.need(f"{component}min", f"{component}max")
    return (
        np.array([r[f"{component}min"] for r in forces.rows], dtype=float) + 0.0,
        np.array([r[f"{component}max"] for r in forces.rows], dtype=float) + 0.0,
    )


def _formed_by_design(found: list[dict[str, Any]]) -> str:
    """The design forms more combinations of its own from the project's (see
    :mod:`saengine.design.check`); the result tables do not have them."""
    codes = {table_results.code(e) for e in found if e["group"] == "case"}
    spectrum = any(e["group"] == "spectrum" for e in found)
    kinds = [
        what
        for what, there in (
            ("the wind with its torsion or from two sides", bool(codes & {"WX", "WY"})),
            ("live load on some of the bays only", any(re.fullmatch(r"LP\d+", c) for c in codes)),
            (
                "the earthquake with the masses shifted",
                not spectrum and bool(codes & {"EXP", "EXN", "EYP", "EYN"}),
            ),
        )
        if there
    ]
    if not kinds:
        return ""
    return (
        f"The design may also check combinations it forms itself ({'; '.join(kinds)}): they are "
        "not among these, and can give a member larger forces."
    )


def stack(tables: list[table_results.ResultTable], names: list[str], note: str = "") -> Forces:
    """Several results' member forces, row by row at the same stations."""
    first = [(str(r["Member"]), float(r["Station"])) for r in tables[0].rows]
    if not first:
        raise FeatureInputError("The last analysis has no member forces.")
    for other in tables[1:]:
        if [(str(r["Member"]), float(r["Station"])) for r in other.rows] != first:
            raise FeatureInputError(
                f"{other.label} is not at the stations of {tables[0].label}. Run the analysis again."
            )
    pairs = {c: [bounds(t, c) for t in tables] for c in UNITS}
    return Forces(
        names=names,
        members=[m for m, _ in first],
        stations=np.array([s for _, s in first]),
        low={c: np.vstack([low for low, _ in found]) for c, found in pairs.items()},
        high={c: np.vstack([high for _, high in found]) for c, found in pairs.items()},
        note=note,
    )


_kept: dict[tuple[Any, ...], Forces] = {}


def _stamp(ctx: FeatureContext) -> tuple[Any, ...] | None:
    out_dir, model_path = require_results(ctx)
    files = [
        Path(out_dir) / "manifest.json",
        Path(out_dir) / seismic_design.RS_FOLDER / seismic_design.SUMMARY_FILE,
        Path(model_path),
        ctx.path(ctx.PART_FILES["settings"]),
    ]
    if not files[0].is_file():
        return None
    return (str(files[0]), *(f.stat().st_mtime_ns if f and f.is_file() else None for f in files))


def collect(ctx: FeatureContext, source: str = "combinations") -> Forces:
    """The member forces of every design combination, or of every load case. Kept while the run
    stays the same: a building has dozens of combinations and every window of this tab reads
    them all."""
    stamp = _stamp(ctx)
    key = (stamp, source)
    if stamp is not None and key in _kept:
        return _kept[key]
    found = table_results.entries(ctx, "members")
    wanted = {"case"} if source == "cases" else {"combination", "spectrum"}
    chosen = [e for e in found if e["group"] in wanted]
    if not chosen:
        raise FeatureInputError(
            "The last analysis has no load cases with member forces."
            if source == "cases"
            else "The last analysis has no design combinations. Choose the load cases, or give the "
            "project its combinations (Project Settings) and run the analysis again."
        )
    forces = stack(
        [table_results.read(ctx, e, "members") for e in chosen],
        [str(e["label"]) for e in chosen],
        "" if source == "cases" else _formed_by_design(found),
    )
    if stamp is not None:
        _kept.clear()  # one set at a time: a tall building's are large
        _kept[key] = forces
    return forces


@dataclass(frozen=True)
class Peak:
    """An extreme value: the result it is of (None for a zero: no result governs it) and the
    station it is at."""

    value: float
    case: str | None
    station: float
    row: int


def extremes(forces: Forces, component: str, rows: np.ndarray) -> tuple[Peak, Peak]:
    """The least and greatest value of a component over the results and the given rows."""

    def peak(values: np.ndarray, at: Callable[..., Any]) -> Peak:
        k, j = np.unravel_index(int(at(values)), values.shape)
        value = float(values[k, j])
        case = forces.names[k] if value else None
        return Peak(value, case, float(forces.stations[rows[j]]), int(rows[j]))

    return (
        peak(forces.low[component][:, rows], np.argmin),
        peak(forces.high[component][:, rows], np.argmax),
    )


def governing(low: Peak, high: Peak) -> Peak:
    """The larger of the two by magnitude, with its sign."""
    return low if abs(low.value) > abs(high.value) else high


def envelope_columns(component: str) -> list[tuple[str, ...]]:
    unit = UNITS[component]
    return [
        ("member", "Member"),
        ("minVal", f"{component} min", unit),
        ("minStation", "at", "m"),
        ("minCase", "Result of min"),
        ("maxVal", f"{component} max", unit),
        ("maxStation", "at", "m"),
        ("maxCase", "Result of max"),
    ]


def envelope_rows(forces: Forces, component: str, wanted: str = "") -> list[dict[str, Any]]:
    """Per member its least and greatest value, each with its result and station."""
    rows = []
    for member, at in forces.rows_of(wanted).items():
        low, high = extremes(forces, component, at)
        rows.append(
            {
                "member": member,
                "minVal": low.value,
                "minStation": low.station,
                "minCase": low.case,
                "maxVal": high.value,
                "maxStation": high.station,
                "maxCase": high.case,
            }
        )
    return rows


def _largest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The governing value of envelope rows: member, value, station and result."""
    worst = max(rows, key=lambda r: max(abs(r["minVal"]), abs(r["maxVal"])))
    side = "min" if abs(worst["minVal"]) > abs(worst["maxVal"]) else "max"
    return {
        "governingMember": worst["member"],
        "governingValue": worst[f"{side}Val"],
        "atStationM": worst[f"{side}Station"],
        "governingCase": worst[f"{side}Case"],
    }


def _of(forces: Forces, source: str) -> str:
    kind = "load cases" if source == "cases" else "design combinations"
    return f"Over {len(forces.names)} {kind} of the last analysis. {forces.note}".strip()


# ─────────────────────────────── storey displacements ───────────────────────────────


def storey_results(ctx: FeatureContext, source: str) -> list[dict[str, Any]]:
    """The storey response of the load cases, or of the design combinations (not the service
    ones)."""
    resp = story_results.view(*require_results(ctx))
    if source == "cases":
        return resp["cases"]
    return [c for c in resp["combinations"] if c["kind"] != "service"]


def _of_case(value: float, case: dict[str, Any]) -> str | None:
    """The result a displacement is of; no result governs a zero."""
    return case["label"] if abs(value) > 1e-6 else None


def storey_envelope(
    ctx: FeatureContext, source: str = "combinations", lowest: float | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Per level its least and greatest displacement in X and Y with the results they are of, and
    how many results there are. A response spectrum's displacement acts both ways."""
    found = storey_results(ctx, source)
    if not found:
        raise FeatureInputError(
            "The last analysis has no storey displacements of "
            + ("load cases." if source == "cases" else "combinations: choose the load cases.")
        )
    levels: dict[tuple[str, float], dict[str, Any]] = {}
    for case in found:
        for lv in case["levels"]:
            if lowest is not None and lv["z"] < lowest - 1e-6:
                continue
            row = levels.setdefault(
                (lv["name"], lv["z"]), {"level": lv["name"], "elevM": float(lv["z"])}
            )
            for axis in ("Ux", "Uy"):
                value = lv.get(f"max{axis}Mm")
                if value is None:
                    continue
                both = case["kind"] == "spectrum"
                low, high = (-abs(value), abs(value)) if both else (value, value)
                if f"min{axis}Mm" not in row or low < row[f"min{axis}Mm"]:
                    row[f"min{axis}Mm"], row[f"min{axis}Case"] = low + 0.0, _of_case(low, case)
                if f"max{axis}Mm" not in row or high > row[f"max{axis}Mm"]:
                    row[f"max{axis}Mm"], row[f"max{axis}Case"] = high + 0.0, _of_case(high, case)
    return sorted(levels.values(), key=lambda r: r["elevM"]), len(found)


STOREY_COLUMNS = [
    ("level", "Level"),
    ("elevM", "Elevation", "m"),
    ("minUxMm", "Ux min", "mm"),
    ("minUxCase", "Result of Ux min"),
    ("maxUxMm", "Ux max", "mm"),
    ("maxUxCase", "Result of Ux max"),
    ("minUyMm", "Uy min", "mm"),
    ("minUyCase", "Result of Uy min"),
    ("maxUyMm", "Uy max", "mm"),
    ("maxUyCase", "Result of Uy max"),
]
_STOREY_NOTE = (
    "Each level's largest joint displacement of every result, with its sign. The response spectrum "
    "combinations have no displacements; the spectrum cases are among the load cases, unscaled."
)


def storey_peak(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The largest displacement of storey envelope rows, with its level and result."""
    found = [
        (abs(r[f"{side}{axis}Mm"]), r[f"{side}{axis}Mm"], axis, r["level"], r[f"{side}{axis}Case"])
        for r in rows
        for axis in ("Ux", "Uy")
        for side in ("min", "max")
        if f"{side}{axis}Mm" in r
    ]
    if not found:
        raise FeatureInputError("The last analysis has no storey displacements there.")
    _, value, axis, level, case = max(found, key=lambda f: f[0])
    return {"peakMm": value, "direction": axis, "atLevel": level, "governingCase": case}


# ─────────────────────────────── the windows ───────────────────────────────


@feature(
    "femChartsEnvelopes.createEnvelope",
    "Create Envelope",
    part="fem",
    fields=[component_field(), source_field(), member_filter_field()],
    requires_project=True,
)
def create_envelope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Build the min/max envelope of a member force, with the result and station of each value."""
    component = values["component"]
    forces = collect(ctx, values["source"])
    rows = envelope_rows(forces, component, values["memberFilter"])
    notes = [_of(forces, values["source"]), SIGNS]
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "casesIncluded": len(forces.names),
            "members": len(rows),
            **_largest(rows),
        },
        tables=[
            table(f"Envelope of {component}", envelope_columns(component), listed(rows, notes))
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.addCases",
    "Add Cases",
    part="fem",
    fields=[
        text(
            "caseFilter",
            "Load cases to add",
            "",
            help="Codes or names, separated by commas (EX, WX). Blank lists what there is.",
        ),
        component_field(),
    ],
    requires_project=True,
)
def add_cases(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Add load cases to the envelope of the design combinations and show what they change."""
    component = values["component"]
    found = table_results.entries(ctx, "members")
    base = collect(ctx)
    names = values["caseFilter"]
    added = []
    for name in names.split(","):
        if name.strip():
            label = str(table_results.choose(found, name)["label"])
            if label not in base.names and label not in added:
                added.append(label)
    results = [
        {
            "key": str(e["key"]),
            "label": str(e["label"]),
            "group": str(e["group"]),
            "included": "Added"
            if e["label"] in added
            else "Yes"
            if e["label"] in base.names
            else "No",
        }
        for e in found
    ]
    tables = [
        table(
            "Results of the envelope",
            [("key", "Key"), ("label", "Result"), ("group", "Group"), ("included", "In it")],
            results,
        )
    ]
    notes = [SIGNS]
    changed: list[dict[str, Any]] = []
    if added:
        before = envelope_rows(base, component)
        # The base stays kept: only the added cases are read.
        extra = stack(
            [table_results.pick(ctx, "members", n) for n in added],
            added,
        )
        more = {r["member"]: r for r in envelope_rows(extra, component)}
        for row in before:
            new = more.get(row["member"])
            if new is None:
                continue
            low, high = new["minVal"] < row["minVal"], new["maxVal"] > row["maxVal"]
            if low or high:
                changed.append(
                    {
                        "member": row["member"],
                        "minBefore": row["minVal"],
                        "minAfter": new["minVal"] if low else row["minVal"],
                        "minCase": new["minCase"] if low else row["minCase"],
                        "maxBefore": row["maxVal"],
                        "maxAfter": new["maxVal"] if high else row["maxVal"],
                        "maxCase": new["maxCase"] if high else row["maxCase"],
                    }
                )
        unit = UNITS[component]
        tables.append(
            table(
                f"Members whose {component} envelope grows",
                [
                    ("member", "Member"),
                    ("minBefore", "Min before", unit),
                    ("minAfter", "Min after", unit),
                    ("minCase", "Result of min"),
                    ("maxBefore", "Max before", unit),
                    ("maxAfter", "Max after", unit),
                    ("maxCase", "Result of max"),
                ],
                listed(changed, notes),
            )
        )
        notes.insert(
            0,
            f"{', '.join(added)} added to {len(base.names)} design combinations: "
            + (f"{len(changed)} members change." if changed else "no member changes."),
        )
    else:
        notes.insert(
            0,
            "The results named are design combinations: the envelope has them already."
            if names.strip()
            else "Name the load cases to add to the envelope of the design combinations.",
        )
    return result(
        summary={
            "addedCases": len(added),
            "combinations": len(base.names),
            "component": component,
            "unit": UNITS[component],
            "membersChanged": len(changed),
        },
        tables=tables,
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.extremaType",
    "Extrema Type",
    part="fem",
    fields=[
        select(
            "extrema",
            "Extrema mode",
            [("max", "Maximum"), ("min", "Minimum"), ("abs", "Largest magnitude")],
            "abs",
        ),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def extrema_type(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the maximum, the minimum or the largest magnitude of a force per member."""
    component, mode = values["component"], values["extrema"]
    forces = collect(ctx, values["source"])
    rows = []
    for member, at in forces.rows_of().items():
        low, high = extremes(forces, component, at)
        peak = {"max": high, "min": low, "abs": governing(low, high)}[mode]
        rows.append(
            {
                "member": member,
                "extremaVal": peak.value,
                "station": peak.station,
                "case": peak.case,
            }
        )
    order = {
        "max": lambda r: -r["extremaVal"],
        "min": lambda r: r["extremaVal"],
        "abs": lambda r: -abs(r["extremaVal"]),
    }[mode]
    rows.sort(key=order)
    notes = [_of(forces, values["source"]), SIGNS]
    title = {"max": "Maximum", "min": "Minimum", "abs": "Largest magnitude"}[mode]
    return result(
        summary={
            "mode": mode,
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "governingMember": rows[0]["member"],
            "governingValue": rows[0]["extremaVal"],
            "atStationM": rows[0]["station"],
            "governingCase": rows[0]["case"],
        },
        tables=[
            table(
                f"{title} of {component}",
                [
                    ("member", "Member"),
                    ("extremaVal", component, UNITS[component]),
                    ("station", "Station", "m"),
                    ("case", "Result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.updateEnvelope",
    "Update Envelope",
    part="fem",
    fields=[source_field()],
    requires_project=True,
)
def update_envelope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Read the last analysis again: the governing value of every force and the roof displacement."""
    from saengine.pipeline.run_state import results_current

    _kept.clear()
    _, model_path = require_results(ctx)
    source = values["source"]
    forces = collect(ctx, source)
    everything = np.arange(len(forces.members))
    rows = []
    for component, unit in UNITS.items():
        for side, peak in zip(("Min", "Max"), extremes(forces, component, everything), strict=True):
            rows.append(
                {
                    "force": f"{component} {side.lower()}",
                    "value": peak.value,
                    "unit": unit,
                    "member": forces.members[peak.row],
                    "station": peak.station,
                    "case": peak.case,
                }
            )
    roofs = [
        {
            "case": c["label"],
            "level": c["levels"][-1]["name"],
            "topUxMm": c["levels"][-1].get("maxUxMm"),
            "topUyMm": c["levels"][-1].get("maxUyMm"),
        }
        for c in storey_results(ctx, source)
        if c["levels"]
    ]
    current = results_current(Path(model_path))
    return result(
        summary={
            "updatedCases": len(forces.names),
            "members": len(set(forces.members)),
            "resultsCurrent": current,
        },
        tables=[
            table(
                "Governing member forces",
                [
                    ("force", "Force"),
                    ("value", "Value"),
                    ("unit", "Unit"),
                    ("member", "Member"),
                    ("station", "Station", "m"),
                    ("case", "Result"),
                ],
                rows,
            ),
            table(
                "Roof displacement",
                [
                    ("case", "Result"),
                    ("level", "Level"),
                    ("topUxMm", "Ux", "mm"),
                    ("topUyMm", "Uy", "mm"),
                ],
                roofs,
            ),
        ],
        notes=[_of(forces, source), SIGNS],
        problems=[]
        if current
        else [
            (
                "The model may have changed since these results were computed. Run the analysis again "
                "to update them."
            )
        ],
    )


def _operand(ctx: FeatureContext, name: str) -> tuple[str, Forces]:
    """One result by its name, or the envelope of the design combinations."""
    if name.strip().lower() == "envelope":
        every = collect(ctx)
        return "Envelope", Forces(
            ["Envelope"],
            every.members,
            every.stations,
            {c: v.min(axis=0, keepdims=True) for c, v in every.low.items()},
            {c: v.max(axis=0, keepdims=True) for c, v in every.high.items()},
        )
    if not name.strip():
        raise FeatureInputError("Name the two results to add (for example D and L).")
    entry = table_results.choose(table_results.entries(ctx, "members"), name)
    label = table_results.code(entry)
    return label, stack([table_results.read(ctx, entry, "members")], [str(entry["label"])])


def factored(factor: float, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least and greatest of ``factor`` times a range: a negative factor swaps the ends."""
    a, b = factor * low, factor * high
    return np.minimum(a, b) + 0.0, np.maximum(a, b) + 0.0


@feature(
    "femChartsEnvelopes.linearAdd",
    "Linear Add",
    part="fem",
    fields=[
        text(
            "caseA",
            "Result A",
            "D",
            help="A load case, a combination, or 'envelope' for all design combinations.",
        ),
        number("factorA", "Scale factor A", 1.2),
        text("caseB", "Result B", "L"),
        number("factorB", "Scale factor B", 1.6),
        component_field(),
        member_filter_field(),
    ],
    requires_project=True,
)
def linear_add(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Add two results with factors at every station, keeping the least and greatest values."""
    component = values["component"]
    unit = UNITS[component]
    fa, fb = values["factorA"], values["factorB"]
    ca, a = _operand(ctx, values["caseA"])
    cb, b = _operand(ctx, values["caseB"])
    if (a.members, a.stations.tolist()) != (b.members, b.stations.tolist()):
        raise FeatureInputError("The two results are not at the same stations.")
    low_a, high_a = factored(fa, a.low[component], a.high[component])
    low_b, high_b = factored(fb, b.low[component], b.high[component])
    title = f"{fa:g}·{ca} + {fb:g}·{cb}"
    both = Forces(
        [title], a.members, a.stations, {component: low_a + low_b}, {component: high_a + high_b}
    )
    rows = []
    for member, at in both.rows_of(values["memberFilter"]).items():
        low, high = extremes(both, component, at)
        rows.append(
            {
                "member": member,
                "minVal": low.value,
                "minStation": low.station,
                "minA": float(low_a[0, low.row]),
                "minB": float(low_b[0, low.row]),
                "maxVal": high.value,
                "maxStation": high.station,
                "maxA": float(high_a[0, high.row]),
                "maxB": float(high_b[0, high.row]),
            }
        )
    worst = max(rows, key=lambda r: max(abs(r["minVal"]), abs(r["maxVal"])))
    side = "min" if abs(worst["minVal"]) > abs(worst["maxVal"]) else "max"
    notes = [
        (
            "Added station by station, so both parts are of the same section. Valid for a linear "
            "analysis."
        ),
        SIGNS,
    ]
    if any((x.low[component] != x.high[component]).any() for x in (a, b)):
        notes.insert(
            1,
            "A range is added least to least and greatest to greatest (a negative factor swaps "
            "its ends): the extremes need not act at the same time.",
        )
    return result(
        summary={
            "caseA": a.names[0],
            "caseB": b.names[0],
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "governingMember": worst["member"],
            "governingValue": worst[f"{side}Val"],
            "atStationM": worst[f"{side}Station"],
        },
        tables=[
            table(
                f"{component} of {title}",
                [
                    ("member", "Member"),
                    ("minVal", "Min", unit),
                    ("minStation", "at", "m"),
                    ("minA", f"{fa:g}·{ca} there", unit),
                    ("minB", f"{fb:g}·{cb} there", unit),
                    ("maxVal", "Max", unit),
                    ("maxStation", "at", "m"),
                    ("maxA", f"{fa:g}·{ca} there", unit),
                    ("maxB", f"{fb:g}·{cb} there", unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.srssCombine",
    "SRSS Combine",
    part="fem",
    fields=[
        text(
            "cases",
            "Results to combine",
            "EX, EY",
            help="Two or more codes or names, separated by commas.",
        ),
        component_field(),
        member_filter_field(),
    ],
    requires_project=True,
)
def srss_combine(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Combine independent responses by the square root of the sum of squares at every station."""
    component = values["component"]
    unit = UNITS[component]
    names = [n for n in values["cases"].split(",") if n.strip()]
    if len(names) < 2:
        raise FeatureInputError("Name at least two results to combine, separated by commas.")
    found = table_results.entries(ctx, "members")
    chosen = [table_results.choose(found, n) for n in names]
    if len({e["key"] for e in chosen}) < len(chosen):
        raise FeatureInputError("A result is named twice.")
    forces = stack(
        [table_results.read(ctx, e, "members") for e in chosen], [str(e["label"]) for e in chosen]
    )
    size = np.maximum(np.abs(forces.low[component]), np.abs(forces.high[component]))
    combined = np.sqrt((size**2).sum(axis=0))
    rows = []
    for member, at in forces.rows_of(values["memberFilter"]).items():
        k = int(at[int(np.argmax(combined[at]))])
        rows.append(
            {
                "member": member,
                "srssVal": float(combined[k]),
                "station": float(forces.stations[k]),
                **{f"case{i}": float(v) for i, v in enumerate(size[:, k])},
            }
        )
    rows.sort(key=lambda r: -r["srssVal"])
    notes = [
        (
            "√(Σ R²) at each station; the result has no sign: it acts both ways. For responses that "
            "do not peak together, such as earthquakes in X and Y, not for gravity loads."
        )
    ]
    return result(
        summary={
            "casesCombined": len(chosen),
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "governingMember": rows[0]["member"],
            "governingValue": rows[0]["srssVal"],
            "atStationM": rows[0]["station"],
        },
        tables=[
            table(
                f"SRSS of {component}",
                [
                    ("member", "Member"),
                    ("srssVal", f"± {component}", unit),
                    ("station", "Station", "m"),
                    *(
                        (f"case{i}", f"|{table_results.code(e)}| there", unit)
                        for i, e in enumerate(chosen)
                    ),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.absoluteMax",
    "Absolute Max",
    part="fem",
    fields=[component_field(), source_field()],
    requires_project=True,
)
def absolute_max(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Rank the members by the largest magnitude of a force over all results."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    rows = []
    for member, at in forces.rows_of().items():
        peak = governing(*extremes(forces, component, at))
        rows.append(
            {
                "member": member,
                "absMax": abs(peak.value),
                "signed": peak.value,
                "station": peak.station,
                "case": peak.case,
            }
        )
    rows.sort(key=lambda r: -r["absMax"])
    notes = [_of(forces, values["source"]), SIGNS]
    return result(
        summary={
            "cases": len(forces.names),
            "component": component,
            "unit": UNITS[component],
            "peakAbs": rows[0]["absMax"],
            "governingMember": rows[0]["member"],
            "atStationM": rows[0]["station"],
            "governingCase": rows[0]["case"],
        },
        tables=[
            table(
                f"Largest |{component}| per member",
                [
                    ("member", "Member"),
                    ("absMax", f"|{component}|", unit),
                    ("signed", f"{component} with its sign", unit),
                    ("station", "Station", "m"),
                    ("case", "Result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.scaleFactor",
    "Scale Factor",
    part="fem",
    fields=[
        number("scale", "Uniform multiplier", 1.15, min=-10.0, max=10.0),
        component_field(),
        member_filter_field(),
    ],
    requires_project=True,
)
def scale_factor(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Multiply the envelope of the design combinations by a factor."""
    component, factor = values["component"], values["scale"]
    unit = UNITS[component]
    forces = collect(ctx)
    rows = []
    for r in envelope_rows(forces, component, values["memberFilter"]):
        low, high = sorted((factor * r["minVal"] + 0.0, factor * r["maxVal"] + 0.0))
        rows.append({**r, "scaledMin": low, "scaledMax": high})
    worst = max(rows, key=lambda r: max(abs(r["scaledMin"]), abs(r["scaledMax"])))
    notes = [_of(forces, "combinations"), SIGNS]
    if factor < 0:
        notes.append("A negative factor turns the greatest value into the least.")
    return result(
        summary={
            "scaleFactor": factor,
            "component": component,
            "unit": UNITS[component],
            "membersScaled": len(rows),
            "governingMember": worst["member"],
            "governingScaledValue": max(worst["scaledMin"], worst["scaledMax"], key=abs),
        },
        tables=[
            table(
                f"Envelope of {component} × {factor:g}",
                [
                    ("member", "Member"),
                    ("minVal", "Min", unit),
                    ("maxVal", "Max", unit),
                    ("scaledMin", "Scaled min", unit),
                    ("scaledMax", "Scaled max", unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.envelopePlot",
    "Envelope Plot",
    part="fem",
    fields=[source_field()],
    requires_project=True,
)
def envelope_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Plot the least and greatest storey displacements with the results that govern them."""
    rows, count = storey_envelope(ctx, values["source"])
    return result(
        summary={"levels": len(rows), "casesEvaluated": count, **storey_peak(rows)},
        tables=[table("Storey displacement envelope", STOREY_COLUMNS, rows)],
        notes=[_STOREY_NOTE],
    )


@feature(
    "femChartsEnvelopes.governingCase",
    "Governing Case",
    part="fem",
    fields=[component_field(), source_field(), member_filter_field()],
    requires_project=True,
)
def governing_case(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Name the result that gives each member its largest force, and how many members each governs."""
    component = values["component"]
    forces = collect(ctx, values["source"])
    rows = []
    for member, at in forces.rows_of(values["memberFilter"]).items():
        peak = governing(*extremes(forces, component, at))
        rows.append(
            {
                "member": member,
                "governingCase": peak.case,
                "value": peak.value,
                "station": peak.station,
            }
        )
    rows.sort(key=lambda r: -abs(r["value"]))
    counts: dict[str, int] = {}
    for r in rows:
        if r["governingCase"]:
            counts[r["governingCase"]] = counts.get(r["governingCase"], 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    notes = [_of(forces, values["source"]), SIGNS]
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "governingMember": rows[0]["member"],
            "governingValue": rows[0]["value"],
            "governingCase": rows[0]["governingCase"],
            "governsMost": ranked[0][0] if ranked else None,
        },
        tables=[
            table(
                f"Governing result of {component} per member",
                [
                    ("member", "Member"),
                    ("governingCase", "Governing result"),
                    ("value", component, UNITS[component]),
                    ("station", "Station", "m"),
                ],
                listed(rows, notes),
            ),
            table(
                "Members each result governs",
                [("case", "Result"), ("members", "Members")],
                [{"case": c, "members": n} for c, n in ranked],
            ),
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.jumpToCase",
    "Jump To Case",
    part="fem",
    fields=[
        text("memberId", "Member", "", help="Blank: the member with the largest value."),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def jump_to_case(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Find the governing result of a member: its force in every result, and along the member."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    wanted = values["memberId"].strip()
    of = forces.rows_of()
    if not wanted:
        everything = governing(*extremes(forces, component, np.arange(len(forces.members))))
        wanted = forces.members[everything.row]
    wanted = member_called(of, wanted)
    at = of[wanted]
    top = governing(*extremes(forces, component, at))
    if top.case is None:
        raise FeatureInputError(f"{component} of {wanted} is zero in every result.")
    rows = []
    for k, name in enumerate(forces.names):
        low, high = forces.low[component][k, at], forces.high[component][k, at]
        i, j = int(np.argmin(low)), int(np.argmax(high))
        rows.append(
            {
                "case": name,
                "minVal": float(low[i]),
                "minStation": float(forces.stations[at[i]]),
                "maxVal": float(high[j]),
                "maxStation": float(forces.stations[at[j]]),
                "governing": name == top.case,
            }
        )
    rows.sort(key=lambda r: -max(abs(r["minVal"]), abs(r["maxVal"])))
    k = forces.names.index(top.case)
    along = [
        {
            "station": float(forces.stations[i]),
            **{f"{c}min": float(forces.low[c][k, i]) for c in UNITS},
            **{f"{c}max": float(forces.high[c][k, i]) for c in UNITS},
        }
        for i in at
    ]
    single = all(r[f"{c}min"] == r[f"{c}max"] for r in along for c in UNITS)
    columns = [("station", "Station", "m")] + (
        [(f"{c}max", c, u) for c, u in UNITS.items()]
        if single
        else [(f"{c}{s}", f"{c} {s}", u) for c, u in UNITS.items() for s in ("min", "max")]
    )
    return result(
        summary={
            "member": wanted,
            "component": component,
            "unit": UNITS[component],
            "governingCase": top.case,
            "peakValue": top.value,
            "atStationM": top.station,
        },
        tables=[
            table(
                f"{component} of {wanted} in each result",
                [
                    ("case", "Result"),
                    ("minVal", "Min", unit),
                    ("minStation", "at", "m"),
                    ("maxVal", "Max", unit),
                    ("maxStation", "at", "m"),
                    ("governing", "Governs"),
                ],
                rows,
            ),
            table(f"{wanted} under {top.case}", columns, along),
        ],
        notes=[_of(forces, values["source"]), SIGNS],
    )


@feature(
    "femChartsEnvelopes.exportEnvelope",
    "Export Envelope",
    part="fem",
    fields=[text("filename", "CSV filename", "force-envelope.csv"), source_field()],
    requires_project=True,
)
def export_envelope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the envelope of all six member forces to CSV inside 08 FEM/exports/."""
    forces = collect(ctx, values["source"])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["member", "component", "unit"]
        + ["min", "min_station_m", "min_result", "max", "max_station_m", "max_result"]
    )
    rows = []
    for member, at in forces.rows_of().items():
        for component, unit in UNITS.items():
            low, high = extremes(forces, component, at)
            r = {
                "member": member,
                "component": component,
                "unit": unit,
                "minVal": low.value,
                "minStation": low.station,
                "minCase": low.case,
                "maxVal": high.value,
                "maxStation": high.station,
                "maxCase": high.case,
            }
            rows.append(r)
            w.writerow(r.values())
    path = export_fem_file(ctx, values["filename"].strip() or "force-envelope.csv", buf.getvalue())
    notes = [_of(forces, values["source"]), SIGNS]
    return result(
        summary={
            "membersExported": len(set(forces.members)),
            "rowsExported": len(rows),
            "exportPath": str(path),
        },
        tables=[
            table(
                "Exported envelope",
                [
                    ("member", "Member"),
                    ("component", "Force"),
                    ("unit", "Unit"),
                    ("minVal", "Min"),
                    ("minStation", "at", "m"),
                    ("minCase", "Result of min"),
                    ("maxVal", "Max"),
                    ("maxStation", "at", "m"),
                    ("maxCase", "Result of max"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.filterComponents",
    "Filter Components",
    part="fem",
    fields=[
        component_field("V2"),
        text("memberId", "Member", "", help="Blank: the member with the largest value."),
        source_field(),
    ],
    requires_project=True,
)
def filter_components(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the envelope of one force along a member, station by station."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    of = forces.rows_of()
    member = values["memberId"].strip()
    if not member:
        peak = governing(*extremes(forces, component, np.arange(len(forces.members))))
        member = forces.members[peak.row]
    member = member_called(of, member)
    rows = []
    for i in of[member]:
        low, high = extremes(forces, component, np.array([i]))
        rows.append(
            {
                "station": low.station,
                "minVal": low.value,
                "minCase": low.case,
                "maxVal": high.value,
                "maxCase": high.case,
            }
        )
    top = governing(*extremes(forces, component, of[member]))
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "member": member,
            "governingValue": top.value,
            "atStationM": top.station,
            "governingCase": top.case,
        },
        tables=[
            table(
                f"Envelope of {component} along {member}",
                [
                    ("station", "Station", "m"),
                    ("minVal", f"{component} min", unit),
                    ("minCase", "Result of min"),
                    ("maxVal", f"{component} max", unit),
                    ("maxCase", "Result of max"),
                ],
                rows,
            )
        ],
        notes=[_of(forces, values["source"]), SIGNS],
    )


@feature(
    "femChartsEnvelopes.nodeFilter",
    "Node Filter",
    part="fem",
    fields=[number("minElevM", "Minimum elevation filter", 0.0, unit="m"), source_field()],
    requires_project=True,
)
def node_filter(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Keep the displacement envelope of the levels at or above an elevation."""
    z_min = values["minElevM"]
    rows, count = storey_envelope(ctx, values["source"], z_min)
    if not rows:
        raise FeatureInputError(f"The model has no level at or above {z_min:g} m.")
    return result(
        summary={
            "minElevM": z_min,
            "levels": len(rows),
            "casesEvaluated": count,
            **storey_peak(rows),
        },
        tables=[
            table(f"Displacement envelope from {z_min:g} m up", STOREY_COLUMNS, rows),
        ],
        notes=[_STOREY_NOTE],
    )


@feature(
    "femChartsEnvelopes.thresholdFilter",
    "Threshold Filter",
    part="fem",
    fields=[
        number("minMagnitude", "Smallest magnitude to show (kN or kN·m)", 10.0, min=0.0),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def threshold_filter(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List only the members whose largest force reaches a threshold."""
    component, least = values["component"], values["minMagnitude"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    of = forces.rows_of()
    rows = []
    for member, at in of.items():
        peak = governing(*extremes(forces, component, at))
        if abs(peak.value) >= least:
            rows.append(
                {
                    "member": member,
                    "value": peak.value,
                    "station": peak.station,
                    "case": peak.case,
                }
            )
    rows.sort(key=lambda r: -abs(r["value"]))
    notes = [_of(forces, values["source"]), SIGNS]
    if not rows:
        notes.insert(0, f"No member reaches {least:g} {unit}.")
    return result(
        summary={
            "threshold": least,
            "component": component,
            "unit": UNITS[component],
            "passingFilter": len(rows),
            "totalMembers": len(of),
            "largest": rows[0]["value"] if rows else None,
        },
        tables=[
            table(
                f"Members with |{component}| ≥ {least:g} {unit}",
                [
                    ("member", "Member"),
                    ("value", component, unit),
                    ("station", "Station", "m"),
                    ("case", "Result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.memberSelector",
    "Member Selector",
    part="fem",
    fields=[
        text(
            "prefix",
            "Members",
            "",
            help="Ids or the start of them, separated by commas (C, B-A1). Blank: all.",
        ),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def member_selector(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Envelope the forces of a chosen group of members: all six, and one per member."""
    component = values["component"]
    prefix = values["prefix"].strip()
    forces = collect(ctx, values["source"])
    of = forces.rows_of(prefix)
    group = np.concatenate(list(of.values()))
    overall = []
    for c, unit in UNITS.items():
        low, high = extremes(forces, c, group)
        overall.append(
            {
                "force": c,
                "unit": unit,
                "minVal": low.value,
                "minMember": forces.members[low.row],
                "minCase": low.case,
                "maxVal": high.value,
                "maxMember": forces.members[high.row],
                "maxCase": high.case,
            }
        )
    rows = envelope_rows(forces, component, prefix)
    notes = [_of(forces, values["source"]), SIGNS]
    return result(
        summary={
            "members": prefix or "all",
            "selectedMembers": len(rows),
            "component": component,
            "unit": UNITS[component],
            **_largest(rows),
        },
        tables=[
            table(
                "Envelope of the group",
                [
                    ("force", "Force"),
                    ("unit", "Unit"),
                    ("minVal", "Min"),
                    ("minMember", "Member of min"),
                    ("minCase", "Result of min"),
                    ("maxVal", "Max"),
                    ("maxMember", "Member of max"),
                    ("maxCase", "Result of max"),
                ],
                overall,
            ),
            table(f"{component} per member", envelope_columns(component), listed(rows, notes)),
        ],
        notes=notes,
    )


def _per_result(forces: Forces, component: str, at: np.ndarray) -> np.ndarray:
    """The largest magnitude of a member in each result."""
    return np.maximum(
        np.abs(forces.low[component][:, at]), np.abs(forces.high[component][:, at])
    ).max(axis=1)


@feature(
    "femChartsEnvelopes.percentileEnvelope",
    "Percentile Envelope",
    part="fem",
    fields=[
        number("percentile", "Target percentile", 90.0, unit="%", min=1.0, max=99.9),
        component_field(),
        source_field(),
    ],
    requires_project=True,
)
def percentile_envelope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare a percentile of each member's peaks over the results with the largest one."""
    component, q = values["component"], values["percentile"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    rows = []
    for member, at in forces.rows_of().items():
        peaks = _per_result(forces, component, at)
        top = float(peaks.max())
        value = float(np.percentile(peaks, q))
        rows.append(
            {
                "member": member,
                "percentileVal": value,
                "maxVal": top,
                "share": 100.0 * value / top if top else None,
                "case": forces.names[int(np.argmax(peaks))] if top else None,
            }
        )
    rows.sort(key=lambda r: -r["percentileVal"])
    notes = [
        _of(forces, values["source"]),
        (
            "Of the largest magnitude of the member in each result, interpolated. For comparing "
            "results only: the design takes the largest."
        ),
    ]
    return result(
        summary={
            "percentile": q,
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "governingMember": rows[0]["member"],
            "governingValue": rows[0]["percentileVal"],
        },
        tables=[
            table(
                f"{q:g} % percentile of |{component}|",
                [
                    ("member", "Member"),
                    ("percentileVal", f"|{component}| at {q:g} %", unit),
                    ("maxVal", f"|{component}| largest", unit),
                    ("share", "Share of the largest", "%"),
                    ("case", "Result of the largest"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


def _at_governing_section(
    forces: Forces, component: str
) -> list[tuple[str, float, np.ndarray, Peak]]:
    """Per member the values of every result at the section of its largest force: a response
    spectrum combination counts with its least and its greatest value."""
    out = []
    for member, at in forces.rows_of().items():
        peak = governing(*extremes(forces, component, at))
        low, high = forces.low[component][:, peak.row], forces.high[component][:, peak.row]
        values = np.concatenate([low, high[high != low]])
        out.append((member, peak.station, values, peak))
    return out


_SECTION_NOTE = (
    "Of the values of all results at one section, where the member's largest force is. A response "
    "spectrum combination counts twice, with its least and its greatest value."
)


@feature(
    "femChartsEnvelopes.standardDeviation",
    "Standard Deviation",
    part="fem",
    fields=[component_field(), source_field()],
    requires_project=True,
)
def standard_deviation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show how far a member's force spreads over the results: mean and standard deviation."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    if len(forces.names) < 2:
        raise FeatureInputError("A standard deviation needs at least two results.")
    rows = [
        {
            "member": member,
            "station": station,
            "mean": float(found.mean()),
            "stdDev": float(found.std(ddof=1)),
            "minVal": float(found.min()),
            "maxVal": float(found.max()),
        }
        for member, station, found, _ in _at_governing_section(forces, component)
    ]
    rows.sort(key=lambda r: -r["stdDev"])
    notes = [_of(forces, values["source"]), _SECTION_NOTE, SIGNS]
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "widestMember": rows[0]["member"],
            "widestStdDev": rows[0]["stdDev"],
        },
        tables=[
            table(
                f"Spread of {component} over the results",
                [
                    ("member", "Member"),
                    ("station", "Station", "m"),
                    ("mean", "Mean", unit),
                    ("stdDev", "Standard deviation", unit),
                    ("minVal", "Min", unit),
                    ("maxVal", "Max", unit),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.meanResponse",
    "Mean Response",
    part="fem",
    fields=[component_field(), source_field()],
    requires_project=True,
)
def mean_response(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Show the mean of a member's force over the results beside its governing value."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    rows = [
        {
            "member": member,
            "station": station,
            "mean": float(found.mean()),
            "meanAbs": float(np.abs(found).mean()),
            "governing": peak.value,
            "case": peak.case,
        }
        for member, station, found, peak in _at_governing_section(forces, component)
    ]
    rows.sort(key=lambda r: -r["meanAbs"])
    notes = [
        _of(forces, values["source"]),
        _SECTION_NOTE,
        "For comparing results only: the design takes the governing value.",
        SIGNS,
    ]
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "largestMeanMember": rows[0]["member"],
            "largestMeanAbs": rows[0]["meanAbs"],
        },
        tables=[
            table(
                f"Mean of {component} over the results",
                [
                    ("member", "Member"),
                    ("station", "Station", "m"),
                    ("mean", "Mean", unit),
                    ("meanAbs", "Mean magnitude", unit),
                    ("governing", "Governing", unit),
                    ("case", "Governing result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.compareEnvelopes",
    "Compare Envelopes",
    part="fem",
    fields=[
        component_field("M3", "componentA"),
        select("componentB", "Compared with", COMPONENT_OPTIONS, "V2"),
        source_field(),
        member_filter_field(),
    ],
    requires_project=True,
)
def compare_envelopes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare the envelopes of two forces member by member, with the results that govern them."""
    a, b = values["componentA"], values["componentB"]
    if a == b:
        raise FeatureInputError("Choose two different forces to compare.")
    forces = collect(ctx, values["source"])
    rows = []
    for member, at in forces.rows_of(values["memberFilter"]).items():
        pa, pb = (governing(*extremes(forces, c, at)) for c in (a, b))
        rows.append(
            {
                "member": member,
                "aVal": pa.value,
                "aStation": pa.station,
                "aCase": pa.case,
                "bVal": pb.value,
                "bStation": pb.station,
                "bCase": pb.case,
                "sameCase": pa.case is not None and pa.case == pb.case,
            }
        )
    rows.sort(key=lambda r: -abs(r["aVal"]))
    top_b = max(rows, key=lambda r: abs(r["bVal"]))
    notes = [
        _of(forces, values["source"]),
        "The two values of a member need not act together: their results and stations are given.",
        SIGNS,
    ]
    return result(
        summary={
            "membersCompared": len(rows),
            f"largest{a}": rows[0]["aVal"],
            f"largest{a}Member": rows[0]["member"],
            f"largest{b}": top_b["bVal"],
            f"largest{b}Member": top_b["member"],
            "sameResultGoverns": sum(r["sameCase"] for r in rows),
        },
        tables=[
            table(
                f"{a} and {b} envelopes",
                [
                    ("member", "Member"),
                    ("aVal", a, UNITS[a]),
                    ("aStation", "at", "m"),
                    ("aCase", f"Result of {a}"),
                    ("bVal", b, UNITS[b]),
                    ("bStation", "at", "m"),
                    ("bCase", f"Result of {b}"),
                    ("sameCase", "Same result"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )


@feature(
    "femChartsEnvelopes.envelopeDifference",
    "Envelope Difference",
    part="fem",
    fields=[component_field(), source_field()],
    requires_project=True,
)
def envelope_difference(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Find the section of each member with the widest envelope and whether its force reverses."""
    component = values["component"]
    unit = UNITS[component]
    forces = collect(ctx, values["source"])
    low, high = forces.low[component].min(axis=0), forces.high[component].max(axis=0)
    rows = []
    for member, at in forces.rows_of().items():
        k = int(at[int(np.argmax(high[at] - low[at]))])
        rows.append(
            {
                "member": member,
                "station": float(forces.stations[k]),
                "minVal": float(low[k]),
                "maxVal": float(high[k]),
                "range": float(high[k] - low[k]),
                "reverses": bool(low[k] < 0 < high[k]),
            }
        )
    rows.sort(key=lambda r: -r["range"])
    notes = [
        _of(forces, values["source"]),
        "The range is of one section: its greatest value less its least.",
        SIGNS,
    ]
    return result(
        summary={
            "component": component,
            "unit": UNITS[component],
            "members": len(rows),
            "maxRange": rows[0]["range"],
            "widestMember": rows[0]["member"],
            "atStationM": rows[0]["station"],
            "reversing": sum(r["reverses"] for r in rows),
        },
        tables=[
            table(
                f"Range of {component} per member",
                [
                    ("member", "Member"),
                    ("station", "Station", "m"),
                    ("minVal", "Min", unit),
                    ("maxVal", "Max", unit),
                    ("range", "Range", unit),
                    ("reverses", "Changes sign"),
                ],
                listed(rows, notes),
            )
        ],
        notes=notes,
    )
