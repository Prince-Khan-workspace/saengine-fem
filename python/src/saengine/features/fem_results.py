"""Analysis Charts - Results display tab: moment/shear/axial diagrams, contours, animations,
probing, and cuts.

The member-force windows (and those of :mod:`saengine.features.fem_tables`) share one reading:
:func:`forces` for the whole building and :func:`member_line` along one member. A value that has
a range (the envelope, a response spectrum combination) keeps its least and greatest value;
:func:`low`, :func:`high` and :func:`peak` read either kind of row."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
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
from saengine.features.fem_common import (
    export_fem_file,
    format_json,
    require_osmodel,
    require_results,
)
from saengine.features.table_results import ResultTable
from saengine.fem import display, member_detail, result_tables
from saengine.structural import seismic_design
from saengine.structural.combinations import DesignCombination, evaluate

#: The section forces and their units, in the order of the result tables.
FORCES = {"P": "kN", "V2": "kN", "V3": "kN", "T": "kN·m", "M2": "kN·m", "M3": "kN·m"}
AXES_NOTE = (
    "Member axes: 1 along the member, 2 up for a beam; tension positive, M3 positive sagging."
)
#: Rows a window lists at most; the note says how many there are.
MAX_ROWS = 2000
#: Section forces the detail of a member gives per analysis piece.
_PER_PIECE = 11

MEMBER = text(
    "memberId",
    "Beam or column",
    "",
    help="Its name on the floor plan. Empty: every member, one row each.",
)
FORCE_CASE = text(
    "caseFilter",
    "Case or combination",
    "",
    help="A load case (EX) or a combination. Empty: the envelope of all design combinations.",
)
CASE = text(
    "caseFilter",
    "Case or combination",
    "",
    help="A load case (EX) or a combination. Empty: the first design combination.",
)


# ─────────────────────────────── reading the member forces ───────────────────────────────


def low(row: dict[str, Any], key: str) -> float:
    """The least value of a force in a row, with or without a range."""
    return row[key] if key in row else row[f"{key}min"]


def high(row: dict[str, Any], key: str) -> float:
    return row[key] if key in row else row[f"{key}max"]


def peak(row: dict[str, Any], key: str) -> float:
    """The value of the largest size, with its sign."""
    return max(high(row, key), low(row, key), key=abs)


def source(row: dict[str, Any], key: str, side: str = "") -> str:
    """The combination a value of the envelope comes from; ``side``: min, max or the larger."""
    if not side:
        side = "max" if abs(high(row, key)) >= abs(low(row, key)) else "min"
    return str(row.get(f"{key}{side}From", ""))


def listed(rows: list[Any], notes: list[str], limit: int = MAX_ROWS) -> list[Any]:
    """The rows a window lists; says in ``notes`` when there are more."""
    if len(rows) > limit:
        notes.append(
            f"The first {limit} of {len(rows)} rows are listed; CSV Export writes them all."
        )
    return rows[:limit]


def export_name(name: str, default: str, suffix: str) -> str:
    """The file name typed, without folders, ending in ``suffix``."""
    plain = re.sub(r'[<>:"|?*]', "-", Path(name.strip().replace("\\", "/")).name).strip(". ")
    if not plain:
        plain = default
    return plain if plain.lower().endswith(suffix) else plain + suffix


def _range(found: ResultTable) -> tuple[np.ndarray, np.ndarray]:
    """The least and greatest forces of a member table, a row per station."""
    if found.has(*FORCES):
        values = np.array([[r[k] for k in FORCES] for r in found.rows], dtype=float)
        return values, values
    found.need(*(f"{k}{side}" for side in ("min", "max") for k in FORCES))
    return tuple(
        np.array([[r[f"{k}{side}"] for k in FORCES] for r in found.rows], dtype=float)
        for side in ("min", "max")
    )  # type: ignore[return-value]


#: The forces of the combinations read, of one run at a time: every window asks for all of them,
#: and a response spectrum combination alone takes about a second to work out.
_kept: dict[str, Any] = {"run": None, "stations": None, "ranges": {}}


def _run_stamp(ctx: FeatureContext) -> tuple[Any, ...]:
    """Changes when the results, the model or the combinations do."""
    out_dir, model_path = require_results(ctx)
    settings = ctx.path(ctx.PART_FILES["settings"])
    found: list[Any] = [str(out_dir)]
    files = [Path(model_path), *([settings] if settings else [])]
    for folder in (out_dir, out_dir / seismic_design.RS_FOLDER):
        if folder.is_dir():
            files += [Path(e.path) for e in os.scandir(folder) if e.is_file()]
    for file in files:
        if file.is_file():
            stat = file.stat()
            found.append((str(file), stat.st_mtime_ns, stat.st_size))
    return tuple(found)


def _ranges(
    ctx: FeatureContext, chosen: list[dict[str, Any]]
) -> tuple[list[tuple[str, float]], list[tuple[np.ndarray, np.ndarray]]]:
    """The (member, station) of the rows, and each combination's least and greatest forces."""
    global _kept
    stamp = _run_stamp(ctx)
    # The app answers several windows at once: this one keeps to its own run's forces even when
    # a window of another project replaces them meanwhile.
    kept = _kept
    if kept["run"] != stamp:
        kept = _kept = {"run": stamp, "stations": None, "ranges": {}}
    ranges = kept["ranges"]
    for entry in chosen:
        if entry["key"] in ranges:
            continue
        try:
            found = table_results.read(ctx, entry, "members")
        except FeatureInputError:
            raise
        except ValueError as error:  # a case the combination needs was not run
            raise FeatureInputError(f"{error}. Run the analysis again.") from error
        stations = [(str(r["Member"]), float(r["Station"])) for r in found.rows]
        if kept["stations"] is None:
            kept["stations"] = stations
        elif kept["stations"] != stations:
            raise FeatureInputError(
                f"{entry['label']} has other member stations than the other combinations: "
                "run the analysis again."
            )
        ranges[entry["key"]] = _range(found)
    return kept["stations"] or [], [ranges[e["key"]] for e in chosen]


def _is_envelope(wanted: str) -> bool:
    return wanted.strip().lower() in ("", "envelope")


def _combinations(ctx: FeatureContext) -> list[dict[str, Any]]:
    """The design combinations with member forces, the response spectrum ones included."""
    found = table_results.entries(ctx, "members")
    chosen = [e for e in found if e["group"] in ("combination", "spectrum")]
    if not chosen:
        raise FeatureInputError(
            "The last analysis has no design combination to envelope. Choose a load case: "
            + ", ".join(table_results.code(e) for e in found)
            + "."
        )
    return chosen


def _envelope_rows(
    stations: Iterable[tuple[str, float]],
    ranges: list[tuple[np.ndarray, np.ndarray]],
    names: list[str],
) -> list[dict[str, Any]]:
    """Per station the least and greatest forces and the combination each comes from."""
    lows = np.stack([r[0] for r in ranges])
    highs = np.stack([r[1] for r in ranges])
    from_low, from_high = lows.argmin(axis=0), highs.argmax(axis=0)
    least, greatest = lows.min(axis=0), highs.max(axis=0)
    rows = []
    for i, (member, station) in enumerate(stations):
        row: dict[str, Any] = {"Member": member, "Station": station}
        for k, key in enumerate(FORCES):
            row[f"{key}min"] = _plain(least[i, k])
            row[f"{key}max"] = _plain(greatest[i, k])
            # A force that is zero comes from no combination.
            row[f"{key}minFrom"] = names[from_low[i, k]] if row[f"{key}min"] else ""
            row[f"{key}maxFrom"] = names[from_high[i, k]] if row[f"{key}max"] else ""
        rows.append(row)
    return rows


def _plain(value: Any) -> float:
    return round(float(value), 2) + 0.0  # no "-0.0"


def _force_columns(ranged: bool) -> list[tuple[str, str, str]]:
    columns = [("Member", "Member", ""), ("Station", "Station", "m")]
    if not ranged:
        return columns + [(k, k, unit) for k, unit in FORCES.items()]
    return columns + [
        (f"{k}{side}", f"{k} {side}", unit) for k, unit in FORCES.items() for side in ("min", "max")
    ]


def _envelope_label(count: int) -> str:
    return f"Envelope of {count} design combination" + ("s" if count != 1 else "")


def forces(ctx: FeatureContext, wanted: str = "") -> ResultTable:
    """The forces of every member at its stations: of the case or combination ``wanted``, or
    the envelope of all design combinations, whose rows also name them (``M3maxFrom``)."""
    if not _is_envelope(wanted):
        return table_results.pick(ctx, "members", wanted)
    chosen = _combinations(ctx)
    stations, ranges = _ranges(ctx, chosen)
    label = _envelope_label(len(chosen))
    return ResultTable(
        key="envelope",
        label=label,
        title=f"Member forces: {label}",
        columns=_force_columns(True),
        rows=_envelope_rows(stations, ranges, [str(e["label"]) for e in chosen]),
        notes=[],
    )


def find_member(ctx: FeatureContext, wanted: str) -> str:
    """The frame member called ``wanted``, or refused in plain words."""
    name = wanted.strip()
    _, model = require_osmodel(ctx)
    names = {
        member_detail.member_of(str(e.get("name") or e.get("id")))
        for e in model.get("elements", [])
        if e.get("type") not in ("Shell", "Solid", "ZeroLength")
    }
    names = {n for n in names if "/" not in n}  # links the derivation adds
    if name in names:
        return name
    found = [n for n in names if n.lower() == name.lower()]
    if found:
        return found[0]
    near = sorted(n for n in names if name.lower() in n.lower()) or sorted(names)
    raise FeatureInputError(
        f"The analysis model has no beam, column or brace called '{name}'. "
        f"There are: {', '.join(near[:8])}{', ...' if len(near) > 8 else ''}."
    )


@dataclass(frozen=True)
class _Line:
    """The forces along one member: its detail, each result's forces (kN, kN·m; a row per
    station), and each station's analysis piece and share of its flexible length."""

    detail: dict[str, Any]
    by_key: dict[str, np.ndarray]
    piece: np.ndarray
    share: np.ndarray


def _line(ctx: FeatureContext, member: str) -> _Line:
    """The detail of a member (:func:`saengine.fem.member_detail.member_forces`)."""
    name = find_member(ctx, member)
    out_dir, model_path = require_results(ctx)
    try:
        detail = member_detail.member_forces(out_dir, model_path, name)
    except ValueError as error:
        raise FeatureInputError(str(error)) from error
    lines = {r["key"]: 1e-3 * np.array(r["forces"], dtype=float) for r in detail["results"]}
    pieces = np.repeat(np.arange(len(detail["elements"])), _PER_PIECE)
    return _Line(detail, lines, pieces, np.array(detail["shares"], dtype=float))


def _line_range(
    ctx: FeatureContext, line: _Line, entry: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """One result's least and greatest forces along the member."""
    member = line.detail["member"]
    if entry["group"] == "spectrum":
        return _spectrum_range(ctx, line, entry)
    if entry["key"] not in line.by_key:
        raise FeatureInputError(f"{entry['label']} has no forces along {member}.")
    return line.by_key[entry["key"]], line.by_key[entry["key"]]


def _spectrum_range(
    ctx: FeatureContext, line: _Line, entry: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """A response spectrum combination along a member. Its table has the ends of the analysis
    pieces: between them the static part S comes from the load cases and the earthquake part E,
    which has no load inside a piece, is taken straight between its ends (never too small: the
    true curve sags below that line)."""
    member = line.detail["member"]
    stations, (found,) = _ranges(ctx, [entry])
    rows = [i for i, (name, _) in enumerate(stations) if name == member]
    if len(rows) != len(line.detail["elements"]) + 1:
        raise FeatureInputError(f"{entry['label']} has no forces along the whole of {member}.")
    half = (found[1][rows] - found[0][rows]) / 2
    static = {
        str(r["label"]).split(":")[0].strip(): line.by_key[r["key"]]
        for r in line.detail["results"]
        if r["kind"] == "static"
    }
    out_dir, _ = require_results(ctx)
    summary = seismic_design.load_summary(out_dir) or {}
    data = (summary.get("combinations") or [])[int(entry["key"].split(":")[1]) - 1]
    combination = DesignCombination.from_json(data, set(static))
    s, _ = evaluate(replace(combination, envelope={}), static)
    share = line.share[:, None]
    e = half[line.piece] * (1 - share) + half[line.piece + 1] * share
    return s - e, s + e


def member_line(
    ctx: FeatureContext, member: str, wanted: str = ""
) -> tuple[ResultTable, dict[str, Any]]:
    """:func:`forces` along one member, also between the ends of its analysis pieces, and the
    member's detail (:func:`saengine.fem.member_detail.member_forces`)."""
    if _is_envelope(wanted):
        chosen = _combinations(ctx)
        key, label, ranged = "envelope", _envelope_label(len(chosen)), True
    else:
        chosen = [table_results.choose(table_results.entries(ctx, "members"), wanted)]
        key, label = chosen[0]["key"], str(chosen[0]["label"])
        ranged = chosen[0]["group"] == "spectrum"
    line = _line(ctx, member)
    name = line.detail["member"]
    stations = [(name, round(float(x), 3)) for x in line.detail["stations"]]
    ranges = [_line_range(ctx, line, e) for e in chosen]
    if key == "envelope":
        rows = _envelope_rows(stations, ranges, [str(e["label"]) for e in chosen])
    else:
        rows = []
        for i, (_, station) in enumerate(stations):
            row: dict[str, Any] = {"Member": name, "Station": station}
            for k, force in enumerate(FORCES):
                for side, values in zip(("min", "max") if ranged else ("",), ranges[0]):
                    row[f"{force}{side}"] = _plain(values[i, k])
            rows.append(row)
    return (
        ResultTable(key, label, f"{name}: {label}", _force_columns(ranged), rows, []),
        line.detail,
    )


# ─────────────────────────────── the diagrams ───────────────────────────────


def governing(rows: list[dict[str, Any]], keys: Iterable[str]) -> list[dict[str, Any]]:
    """The greatest and least value of each force over the rows, where and from what."""
    out = []
    for key in keys:
        for side, read, best in (("max", high, max), ("min", low, min)):
            row = best(rows, key=lambda r, read=read, key=key: read(r, key))
            value = read(row, key)
            out.append(
                {
                    "force": f"{key} {side}",
                    "value": value,
                    "unit": FORCES[key],
                    # Zero everywhere, or at many places: no one station governs.
                    "member": row["Member"] if value else "",
                    "stationM": row["Station"] if value else None,
                    "combination": source(row, key, side),
                }
            )
    return out


def governing_table(rows: list[dict[str, Any]], keys: Iterable[str], label: str) -> dict[str, Any]:
    found = governing(rows, keys)
    return table(
        "Governing values",
        [
            ("force", "Force"),
            ("value", "Value"),
            ("unit", "Unit"),
            ("member", "Member"),
            ("stationM", "Station", "m"),
            ("combination", "Case or combination"),
        ],
        [{**r, "combination": r["combination"] or (label if r["value"] else "")} for r in found],
    )


def _along(rows: list[dict[str, Any]], keys: Iterable[str]) -> list[dict[str, Any]]:
    """The stations a member's diagram lists: all of a short one; of one with many analysis
    pieces their ends and middles, and every governing station. Both sides of a jump stay."""
    keep = set(range(len(rows)))
    if len(rows) > 4 * _PER_PIECE:
        keep = {i for i in keep if i % _PER_PIECE in (0, _PER_PIECE // 2, _PER_PIECE - 1)}
        for key in keys:
            keep.add(max(range(len(rows)), key=lambda i, key=key: high(rows[i], key)))
            keep.add(min(range(len(rows)), key=lambda i, key=key: low(rows[i], key)))
    out: list[dict[str, Any]] = []
    for i in sorted(keep):
        if not out or rows[i] != out[-1]:
            out.append(rows[i])
    return out


def _by_member(
    rows: list[dict[str, Any]], keys: list[str], enveloped: bool
) -> tuple[list[tuple[str, str, str]], list[dict[str, Any]]]:
    """One row per member: each force's least and greatest value, and where the larger one is.
    The members with the largest first force come first."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["Member"], []).append(row)
    columns = [("member", "Member", "")]
    for key in keys:
        unit = FORCES[key]
        columns += [
            (f"{key}min", f"{key} min", unit),
            (f"{key}max", f"{key} max", unit),
            (f"{key}At", f"Largest {key} at", "m"),
        ]
        if enveloped:
            columns.append((f"{key}From", f"Largest {key} from", ""))
    out = []
    for member, own in groups.items():
        record: dict[str, Any] = {"member": member}
        for key in keys:
            top = max(own, key=lambda r, key=key: abs(peak(r, key)))
            record[f"{key}min"] = min(low(r, key) for r in own)
            record[f"{key}max"] = max(high(r, key) for r in own)
            record[f"{key}At"] = top["Station"] if peak(top, key) else None
            record[f"{key}From"] = source(top, key)
        out.append(record)
    first = keys[0]
    out.sort(key=lambda r: -max(abs(r[f"{first}min"]), abs(r[f"{first}max"])))
    return columns, out


def _diagram(
    ctx: FeatureContext, values: dict[str, Any], keys: list[str], what: str, notes: list[str]
) -> dict[str, Any]:
    """A force diagram: along one member, or every member's governing values."""
    wanted, member = values["caseFilter"], values["memberId"].strip()
    summary: dict[str, Any]
    if member:
        found, detail = member_line(ctx, member, wanted)
        ranged = not found.has(keys[0])
        shown = _along(found.rows, keys)
        summary = {
            "member": detail["member"],
            "section": detail["section"] or "",
            "lengthM": detail["length"],
            "case": found.label,
        }
        columns = [
            c for c in found.columns if c[0] == "Station" or re.sub(r"min$|max$", "", c[0]) in keys
        ]
        main = table(f"{what} along {detail['member']} ({found.label})", columns, shown)
        if len(shown) < len(found.rows):
            notes = [
                *notes,
                (
                    f"Listed at the ends and middles of the member's {len(detail['elements'])} "
                    f"analysis pieces; the governing values are looked for at all "
                    f"{len(found.rows)} stations."
                ),
            ]
        notes = [*notes, *detail["notes"]]
        if ranged:
            notes = [*notes, "The least and greatest values need not act together."]
    else:
        found = forces(ctx, wanted)
        if not found.rows:
            raise FeatureInputError("The last analysis has no beams, columns or braces.")
        columns, rows = _by_member(found.rows, keys, found.key == "envelope")
        summary = {"case": found.label, "members": len(rows)}
        notes = [
            *notes,
            "Taken at the ends of each member's analysis pieces; name a member for its diagram.",
        ]
        shown = listed(rows, notes)
        main = table(f"{what} per member ({found.label}), largest first", columns, shown)
    for row in governing(found.rows, keys):
        key, side = row["force"].split()
        summary[f"{side}{key}{'Knm' if FORCES[key] == 'kN·m' else 'Kn'}"] = row["value"]
        if row["value"]:
            where = "" if member else f"{row['member']}, "
            summary[f"{side}{key}At"] = f"{where}{row['stationM']:g} m"
    return result(
        summary=summary,
        tables=[governing_table(found.rows, keys, found.label), main],
        notes=[*notes, AXES_NOTE],
    )


@feature(
    "results.momentDiagram",
    "Moment Diagram",
    part="fem",
    fields=[MEMBER, FORCE_CASE],
    requires_project=True,
)
def moment_diagram(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Bending moments M3 and M2 along a member, or the governing ones of every member."""
    return _diagram(ctx, values, ["M3", "M2"], "Bending moments", [])


@feature(
    "results.shearDiagram",
    "Shear Diagram",
    part="fem",
    fields=[MEMBER, FORCE_CASE],
    requires_project=True,
)
def shear_diagram(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Shear forces V2 and V3 along a member, or the governing ones of every member."""
    return _diagram(ctx, values, ["V2", "V3"], "Shear forces", [])


@feature(
    "results.axialForce",
    "Axial Force",
    part="fem",
    fields=[MEMBER, FORCE_CASE],
    requires_project=True,
)
def axial_force(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Axial force along a member (compression negative), or the governing one of every member."""
    out = _diagram(ctx, values, ["P"], "Axial force", [])
    least, most = out["summary"]["minPKn"], out["summary"]["maxPKn"]
    out["summary"]["maxCompressionKn"] = least if least < 0 else "none"
    out["summary"]["maxTensionKn"] = most if most > 0 else "none"
    return out


@feature(
    "results.envelopeView",
    "Envelope View",
    part="fem",
    fields=[MEMBER],
    requires_project=True,
)
def envelope_view(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Least and greatest member forces over all design combinations, and which one governs."""
    member, notes = values["memberId"].strip(), []
    summary: dict[str, Any] = {}
    if member:
        found, detail = member_line(ctx, member)
        summary["member"] = detail["member"]
        rows = _along(found.rows, FORCES)
        main = table(f"Envelope along {detail['member']}", found.columns, rows)
    else:
        found = forces(ctx)
        columns = [c for c in found.columns if c[0] != "Station"]
        least: dict[str, dict[str, Any]] = {}
        for row in found.rows:
            own = least.setdefault(row["Member"], {"Member": row["Member"]})
            for key in FORCES:
                own[f"{key}min"] = min(own.get(f"{key}min", math.inf), row[f"{key}min"])
                own[f"{key}max"] = max(own.get(f"{key}max", -math.inf), row[f"{key}max"])
        rows = listed(list(least.values()), notes)
        main = table("Envelope per member", columns, rows)
        summary["members"] = len(least)
    names = [str(e["label"]) for e in _combinations(ctx)]
    return result(
        summary={"envelope": found.label, **summary},
        tables=[
            governing_table(found.rows, FORCES, found.label),
            main,
            table(
                "Combinations enveloped",
                [("number", "No."), ("combination", "Combination")],
                [{"number": i, "combination": n} for i, n in enumerate(names, 1)],
            ),
        ],
        notes=[*notes, "The least and greatest values need not act together.", AXES_NOTE],
    )


@feature(
    "results.probeResults",
    "Probe Results",
    part="fem",
    fields=[
        text("memberId", "Beam or column", "", help="Its name on the floor plan."),
        FORCE_CASE,
        text(
            "stationM",
            "Position along the member [m]",
            "",
            help="From its start, a column's bottom. Empty: the whole length.",
        ),
    ],
    requires_project=True,
)
def probe_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Every force of one member along its length, or of every case at one position."""
    member = values["memberId"].strip()
    if not member:
        raise FeatureInputError("Select a beam or column, or type its name.")
    raw = values["stationM"].strip()
    if raw:
        return _probe_at(ctx, member, raw, values["caseFilter"])
    found, detail = member_line(ctx, member, values["caseFilter"])
    rows, columns = found.rows, list(found.columns[1:])
    summary = {
        "member": detail["member"],
        "section": detail["section"] or "",
        "lengthM": detail["length"],
        "case": found.label,
        "stations": len(rows),
    }
    notes = []
    moved = next((r for r in detail["results"] if r["key"] == found.key), None)
    if moved is not None:
        rows = [
            {**r, "u2": 1e3 * d[1], "u3": 1e3 * d[2]}
            for r, d in zip(rows, moved["deflection"], strict=True)
        ]
        columns += [("u2", "Deflection 2", "mm"), ("u3", "Deflection 3", "mm")]
        worst = max(rows, key=lambda r: math.hypot(r["u2"], r["u3"]))
        summary["maxDeflectionMm"] = math.hypot(worst["u2"], worst["u3"])
        summary["maxDeflectionAt"] = f"{worst['Station']:g} m"
        notes.append(
            "Deflections are from the straight line between the member's ends, in its axes 2 and "
            "3, from the elastic analysis (no creep)."
        )
    return result(
        summary=summary,
        tables=[
            governing_table(found.rows, FORCES, found.label),
            table(f"{detail['member']} ({found.label})", columns, rows),
        ],
        notes=[*notes, AXES_NOTE],
    )


def _probe_at(ctx: FeatureContext, member: str, raw: str, wanted: str) -> dict[str, Any]:
    """The forces at one position of a member under every case and combination, or one."""
    try:
        x = float(raw.replace(",", "."))
    except ValueError:
        raise FeatureInputError(f"The position '{raw}' is not a number in metres.") from None
    entries = table_results.entries(ctx, "members")
    if not _is_envelope(wanted):
        entries = [table_results.choose(entries, wanted)]
    line = _line(ctx, member)
    detail = line.detail
    if not 0.0 <= x <= detail["length"] + 1e-6:
        raise FeatureInputError(
            f"{detail['member']} is {detail['length']:g} m long: give a position from 0 to "
            f"{detail['length']:g} m."
        )
    at = np.array(detail["stations"], dtype=float)
    # At a jump both sides are there: the least and the greatest are read.
    near = np.flatnonzero(np.isclose(at, x, atol=5e-4))
    rows = []
    for entry in entries:
        found = _line_range(ctx, line, entry)
        record: dict[str, Any] = {"case": entry["label"]}
        for k, key in enumerate(FORCES):
            for side, values, best in (("min", found[0], min), ("max", found[1], max)):
                record[f"{key}{side}"] = _plain(
                    best(values[near, k]) if len(near) else np.interp(x, at, values[:, k])
                )
        rows.append(record)
    columns = [("case", "Case or combination", ""), *_force_columns(True)[2:]]
    combos = [r for r, e in zip(rows, entries, strict=True) if e["group"] != "case"] or rows
    top = max(combos, key=lambda r: abs(peak(r, "M3")))
    return result(
        summary={
            "member": detail["member"],
            "positionM": x,
            "results": len(rows),
            "largestM3Knm": peak(top, "M3"),
            "largestM3From": top["case"],
        },
        tables=[table(f"Forces in {detail['member']} at {x:g} m", columns, rows)],
        notes=[
            "Min and max differ for a response spectrum combination and where a load makes a jump.",
            "Between the stations the values are read on a straight line.",
            AXES_NOTE,
        ],
    )


# ─────────────────────────────── walls and slabs ───────────────────────────────

_SHELL_FORCES = {
    "N11": "kN/m",
    "N22": "kN/m",
    "N12": "kN/m",
    "M11": "kN·m/m",
    "M22": "kN·m/m",
    "M12": "kN·m/m",
    "Q13": "kN/m",
    "Q23": "kN/m",
}
_SHELL = text(
    "memberId",
    "Wall or slab",
    "",
    help="Its name on the floor plan. Empty: every wall and slab, one row each.",
)
_SHELL_NOTE = (
    "Forces per metre width at the centre of each mesh element, in its local axes 1 and 2; "
    "membrane tension positive."
)


def _shells(ctx: FeatureContext, values: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """The result's label and the forces of every shell element (kN and kN·m per metre), with
    its wall or slab, the centre and the thickness in the model [mm]."""
    _, model = require_osmodel(ctx)
    elements = {e["id"]: e for e in model.get("elements", []) if e.get("type") == "Shell"}
    if not elements:
        raise FeatureInputError(
            "The analysis model has no wall or slab elements: its floors only pass their loads "
            "on. Choose shell slabs in Project Settings, or model walls, and run the analysis."
        )
    out_dir, model_path = require_results(ctx)
    listed_results = [
        {**e, "group": "combination" if e["kind"] == "combination" else "case"}
        for e in display.result_list(out_dir, model_path)["results"]
        if e["kind"] in ("static", "combination")
    ]
    if not listed_results:
        raise FeatureInputError("The last analysis has no static load case.")
    entry = table_results.choose(listed_results, values.get("caseFilter", ""))
    view = display.result_view(out_dir, model_path, entry["key"])
    coords = {n["id"]: n["coords"] for n in model["nodes"]}
    thickness = {s["id"]: s.get("h") for s in model.get("sections", [])}
    wanted = values.get("memberId", "").strip().lower()
    rows = []
    for shell in view["shells"]:
        if "forces" not in shell:
            continue
        name = member_detail.member_of(shell["name"])
        if wanted and wanted != name.lower():
            continue
        x, y, z = np.mean([coords[n] for n in shell["nodes"]], axis=0)
        h = thickness.get(elements[shell["id"]].get("section_id"))
        row = {
            "member": name,
            "element": shell["name"],
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "thicknessMm": 1e3 * h if h else None,
        }
        for key, value in zip(_SHELL_FORCES, shell["forces"], strict=True):
            row[key] = 1e-3 * value + 0.0
        rows.append(row)
    if not rows:
        names = sorted({member_detail.member_of(s["name"]) for s in view["shells"]})
        raise FeatureInputError(
            f"The analysis model has no wall or slab elements called "
            f"'{values['memberId'].strip()}'. There are: {', '.join(names[:12])}"
            f"{', ...' if len(names) > 12 else ''}."
        )
    return str(view["label"]), rows


def _shell_window(
    label: str,
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str, str]],
    single: bool,
    what: str,
    notes: list[str],
) -> dict[str, Any]:
    """The range of each value with its place, then every element of one wall or slab, or one
    row per wall or slab with its values of the largest size."""
    extremes = []
    for key, title, unit in columns:
        for side, best in (("max", max), ("min", min)):
            row = best(rows, key=lambda r, key=key: r[key])
            place = {k: row[k] for k in ("member", "element", "x", "y", "z")}
            extremes.append(
                {"quantity": f"{title} {side}", "value": row[key], "unit": unit, **place}
            )
    where = [("x", "x", "m"), ("y", "y", "m"), ("z", "z", "m")]
    if single:
        listed_rows = listed(rows, notes)
        main = table(f"{what} ({label})", [("element", "Element"), *where, *columns], listed_rows)
    else:
        groups: dict[str, dict[str, Any]] = {}
        for row in rows:
            own = groups.setdefault(row["member"], {"member": row["member"], "elements": 0})
            own["elements"] += 1
            for key, *_ in columns:
                own[key] = max(own.get(key, 0.0), row[key], key=abs)
        main = table(
            f"{what} per wall or slab, largest of each ({label})",
            [("member", "Wall or slab"), ("elements", "Elements"), *columns],
            listed(list(groups.values()), notes),
        )
    first = max(rows, key=lambda r: abs(r[columns[0][0]]))
    return result(
        summary={
            "case": label,
            "shellElements": len(rows),
            "largest": f"{columns[0][1]} = {first[columns[0][0]]:.4g} {columns[0][2]}",
            "largestAt": f"{first['member']}, x {first['x']:.2f}, y {first['y']:.2f}, "
            f"z {first['z']:.2f} m",
        },
        tables=[
            table(
                "Range",
                [
                    ("quantity", "Quantity"),
                    ("value", "Value"),
                    ("unit", "Unit"),
                    ("member", "Wall or slab"),
                    ("element", "Element"),
                    *where,
                ],
                extremes,
            ),
            main,
        ],
        notes=[*notes, _SHELL_NOTE],
    )


@feature(
    "results.stressContours",
    "Stress Contours",
    part="fem",
    fields=[_SHELL, CASE],
    requires_project=True,
)
def stress_contours(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Membrane forces, moments and shears of the wall and slab elements for contours."""
    label, rows = _shells(ctx, values)
    columns = [(k, k, unit) for k, unit in _SHELL_FORCES.items()]
    single = bool(values["memberId"].strip())
    return _shell_window(label, rows, columns, single, "Shell stress resultants", [])


def _principal(a: float, b: float, c: float) -> tuple[float, float]:
    """The principal values of a plane tensor (11, 22, 12), the greater first."""
    middle, radius = (a + b) / 2, math.hypot((a - b) / 2, c)
    return middle + radius, middle - radius


@feature(
    "results.plateMoments",
    "Plate Moments",
    part="fem",
    fields=[_SHELL, CASE],
    requires_project=True,
)
def plate_moments(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Slab and wall bending moments M11, M22, M12 and the principal moments per metre."""
    label, rows = _shells(ctx, values)
    for row in rows:
        row["Mp1"], row["Mp2"] = _principal(row["M11"], row["M22"], row["M12"])
    unit = "kN·m/m"
    columns = [(k, k, unit) for k in ("M11", "M22", "M12")]
    columns += [("Mp1", "Principal 1", unit), ("Mp2", "Principal 2", unit)]
    notes = [
        "These are analysis moments: the design adds the twisting moment M12 to both ways.",
        (
            "A moment's sign follows the element's local axis 3: a slab's moments in the span and "
            "over a support have opposite signs."
        ),
    ]
    single = bool(values["memberId"].strip())
    return _shell_window(label, rows, columns, single, "Plate bending moments", notes)


@feature(
    "results.shellStresses",
    "Shell Stresses",
    part="fem",
    fields=[
        _SHELL,
        CASE,
        number(
            "thicknessMm",
            "Shell thickness, 0 for the model's",
            0.0,
            unit="mm",
            min=0.0,
        ),
    ],
    requires_project=True,
)
def shell_stresses(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Stresses at the two faces of the wall and slab elements: N/t ± 6M/t²."""
    label, rows = _shells(ctx, values)
    own = values["thicknessMm"]
    for row in rows:
        t = (own or row["thicknessMm"] or 0.0) / 1e3
        if t <= 0:
            raise FeatureInputError(
                f"{row['element']} has no thickness in the model: enter one above."
            )
        row["thicknessMm"] = 1e3 * t
        faces = [
            [
                (row[n] / t + side * 6.0 * row[m] / t**2) / 1e3
                for n, m in (("N11", "M11"), ("N22", "M22"), ("N12", "M12"))
            ]
            for side in (1.0, -1.0)
        ]
        row["s11"] = max((f[0] for f in faces), key=abs)
        row["s22"] = max((f[1] for f in faces), key=abs)
        row["tension"] = max(_principal(*f)[0] for f in faces)
        row["compression"] = min(_principal(*f)[1] for f in faces)
        row["mises"] = max(math.sqrt(a * a - a * b + b * b + 3 * c * c) for a, b, c in faces)
    columns = [
        ("mises", "von Mises", "MPa"),
        ("s11", "σ11", "MPa"),
        ("s22", "σ22", "MPa"),
        ("tension", "Principal, greatest", "MPa"),
        ("compression", "Principal, least", "MPa"),
    ]
    notes = [
        "The larger of the two faces, for an uncracked section of one elastic material.",
        f"Thickness entered here: {own:g} mm." if own else "Thickness of each element's section.",
    ]
    single = bool(values["memberId"].strip())
    return _shell_window(label, rows, columns, single, "Shell face stresses", notes)


# ─────────────────────────────── cases, shapes and sets ───────────────────────────────

_GROUPS = {
    "case": "Load case or analysis",
    "combination": "Design combination",
    "spectrum": "Response spectrum combination",
    "envelope": "Envelope",
}


@feature(
    "results.loadCasePicker",
    "Load Case Picker",
    part="fem",
    fields=[],
    requires_project=True,
)
def load_case_picker(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The solved load cases and combinations and the names the result windows take."""
    out_dir, model_path = require_results(ctx)
    entries = result_tables.table_index(out_dir, model_path)["results"]
    if not entries:
        raise FeatureInputError("The last analysis has no results. Run the analysis.")
    rows = [
        {
            "code": table_results.code(e),
            "label": str(e["label"]),
            "group": _GROUPS.get(e["group"], e["group"]),
            "key": str(e["key"]),
            "warning": "; ".join(e.get("warnings", [])),
        }
        for e in entries
    ]
    counts = {
        name: sum(e["group"] == group for e in entries)
        for name, group in (
            ("cases", "case"),
            ("combinations", "combination"),
            ("spectrumCombinations", "spectrum"),
        )
    }
    return result(
        summary={"selectableResults": len(rows), **counts},
        tables=[
            table(
                "Load cases and combinations of the last run",
                [
                    ("code", "Name to enter"),
                    ("label", "Description"),
                    ("group", "Kind"),
                    ("key", "Key"),
                    ("warning", "Warning"),
                ],
                rows,
            )
        ],
        notes=["Enter the name or the key in the case field of any result window."],
        problems=[f"{r['code']}: {r['warning']}" for r in rows if r["warning"]],
    )


def _movement(ctx: FeatureContext, wanted: str) -> dict[str, Any]:
    """The joint that moves most under a case or combination [mm]; of a response spectrum case
    the storey's peak sway, which is all it has."""
    out_dir, model_path = require_results(ctx)
    name = wanted.strip().upper()
    if name:
        for case in story_results.view(out_dir, model_path)["cases"]:
            if case["kind"] == "spectrum" and name in (case["code"].upper(), case["label"].upper()):
                level = max(
                    case["levels"],
                    key=lambda lv: math.hypot(lv.get("maxUxMm", 0.0), lv.get("maxUyMm", 0.0)),
                )
                x, y = level.get("maxUxMm", 0.0), level.get("maxUyMm", 0.0)
                return {"case": case["label"], "at": level["name"], "ux": x, "uy": y, "uz": 0.0,
                        "peak": math.hypot(x, y), "spectrum": True}  # fmt: skip
    found = table_results.pick(ctx, "displacements", wanted)
    found.need("Point", "Ux", "Uy", "Uz")
    if not found.rows:
        raise FeatureInputError(f"{found.label} has no joint displacements.")

    def size(row: dict[str, Any]) -> float:
        return math.sqrt(row["Ux"] ** 2 + row["Uy"] ** 2 + row["Uz"] ** 2)

    top = max(found.rows, key=size)
    return {
        "case": found.label,
        "at": top["Point"],
        "ux": top["Ux"],
        "uy": top["Uy"],
        "uz": top["Uz"],
        "peak": size(top),
        "spectrum": False,
    }


_MOVEMENT_NOTE = (
    "The largest joint displacement; the deflection between a member's ends is not in it."
)


@feature(
    "results.deformedScale",
    "Deformed Scale",
    part="fem",
    fields=[
        CASE,
        number("targetMaxVisualM", "Target visual deflection amplitude", 1.5, unit="m", min=0.1),
    ],
    requires_project=True,
)
def deformed_scale(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The magnification that shows a result's largest displacement at a chosen size."""
    moved = _movement(ctx, values["caseFilter"])
    if moved["peak"] <= 0:
        raise FeatureInputError(f"No joint moves under {moved['case']}: there is nothing to scale.")
    target = values["targetMaxVisualM"] * 1e3
    scale = target / moved["peak"]
    digits = 1 - math.floor(math.log10(scale))
    rows = [
        {
            "at": moved["at"],
            "ux": moved["ux"],
            "uy": moved["uy"],
            "uz": moved["uz"],
            "peakDispMm": moved["peak"],
            "targetVisualMm": target,
            "scaleFactor": scale,
        }
    ]
    return result(
        summary={
            "case": moved["case"],
            "peakDispMm": moved["peak"],
            "peakAt": moved["at"],
            "recommendedScaleFactor": round(scale, digits),
        },
        tables=[
            table(
                "Deformed shape scale factor",
                [
                    ("at", "Joint"),
                    ("ux", "Ux", "mm"),
                    ("uy", "Uy", "mm"),
                    ("uz", "Uz", "mm"),
                    ("peakDispMm", "Resultant", "mm"),
                    ("targetVisualMm", "Shown as", "mm"),
                    ("scaleFactor", "Scale ×"),
                ],
                rows,
            )
        ],
        notes=[_MOVEMENT_NOTE, "The recommended factor is rounded to two figures."],
    )


@feature(
    "results.modeAnimation",
    "Mode Animation",
    part="fem",
    fields=[
        number("mode", "Mode number", 1, min=1, max=30),
        number("frames", "Cycle frames", 16, min=4, max=60),
    ],
    requires_project=True,
)
def mode_animation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The frames of one cycle of a solved vibration mode, with its period and mass shares."""
    out_dir, model_path = require_results(ctx)
    modal = story_results.view(out_dir, model_path)["modes"]
    if not modal:
        raise FeatureInputError("The last analysis has no modal results. Run a modal analysis.")
    wanted = int(values["mode"])
    mode = next((m for m in modal if m["mode"] == wanted), None)
    if mode is None:
        raise FeatureInputError(f"The last analysis has {len(modal)} modes, no mode {wanted}.")
    period = float(mode["period"])
    n_f = int(values["frames"])
    rows = [
        {
            "frame": k,
            "phaseDeg": 360.0 * k / n_f,
            "timeS": period * k / n_f,
            "amplitude": math.sin(2.0 * math.pi * k / n_f) + 0.0,
        }
        for k in range(n_f)
    ]
    shares = {
        key: 100.0 * mode[name]
        for key, name in (("massXPercent", "ux"), ("massYPercent", "uy"))
        if mode.get(name) is not None
    }
    return result(
        summary={
            "mode": wanted,
            "modesSolved": len(modal),
            "periodS": period,
            "frequencyHz": 1.0 / period if period > 0 else None,
            **shares,
            "frames": n_f,
        },
        tables=[
            table(
                f"Mode {wanted} (T = {period:.3f} s) animation cycle",
                [
                    ("frame", "Frame"),
                    ("phaseDeg", "Phase", "°"),
                    ("timeS", "Time", "s"),
                    ("amplitude", "Factor on the mode shape"),
                ],
                rows,
            )
        ],
        notes=["A mode shape has no size of its own: only its form and period are results."],
    )


@feature(
    "results.deflectionAnimation",
    "Deflection Animation",
    part="fem",
    fields=[
        text("caseCode", "Load case code", "EX", help="A load case or a combination."),
        number("frames", "Ramp frames", 10, min=2, max=40),
    ],
    requires_project=True,
)
def deflection_animation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The frames from the undeformed shape to the solved displacements of a case."""
    moved = _movement(ctx, values["caseCode"])
    n_f = int(values["frames"])
    rows = [
        {
            "frame": k,
            "loadFactor": k / n_f,
            **{key: moved[key] * k / n_f for key in ("ux", "uy", "uz", "peak")},
        }
        for k in range(n_f + 1)
    ]
    notes = [_MOVEMENT_NOTE, "Linear from zero to the solved displacement; no load history."]
    if moved["spectrum"]:
        notes.append("Response spectrum displacements are peaks without signs.")
    return result(
        summary={
            "case": moved["case"],
            "peakDispMm": moved["peak"],
            "peakAt": moved["at"],
            "frames": n_f + 1,
        },
        tables=[
            table(
                f"Displacement of {moved['at']}",
                [
                    ("frame", "Frame"),
                    ("loadFactor", "Scale"),
                    ("ux", "Ux", "mm"),
                    ("uy", "Uy", "mm"),
                    ("uz", "Uz", "mm"),
                    ("peak", "Resultant", "mm"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "results.cutSectionResults",
    "Cut Section Results",
    part="fem",
    fields=[number("cutElevationM", "Horizontal cut plane elevation", 3.2, unit="m", min=0.0)],
    requires_project=True,
)
def cut_section_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The storey shear and overturning moment the building passes through a horizontal cut."""
    out_dir, model_path = require_results(ctx)
    found = story_results.view(out_dir, model_path)
    z_cut = values["cutElevationM"]
    rows = []
    storey = ""
    for case in [*found["cases"], *found["combinations"]]:
        levels = case["levels"]
        if not levels:
            continue
        base, top = levels[0]["z"], levels[-1]["z"]
        if not base <= z_cut < top:
            raise FeatureInputError(
                f"The cut at {z_cut:g} m is outside the building: give a level from {base:g} m to "
                f"below {top:g} m."
            )
        k = next(i for i, level in enumerate(levels) if level["z"] > z_cut)
        above = levels[k]
        storey = f"{levels[k - 1]['name']} to {above['name']}"
        row = {"case": case["label"]}
        for axis in ("X", "Y"):
            shear = above.get(f"shear{axis}Kn")
            moment = above.get(f"moment{axis}KnM")
            row[f"v{axis.lower()}Kn"] = shear
            row[f"m{axis.lower()}KnM"] = (
                None if shear is None or moment is None else moment + shear * (above["z"] - z_cut)
            )
        if any(row[k] is not None for k in ("vxKn", "vyKn")):
            rows.append(row)
    if not rows:
        raise FeatureInputError("The last analysis has no storey shears.")

    def largest(key: str) -> dict[str, Any]:
        return max(rows, key=lambda r: abs(r[key] or 0.0))

    vx, vy = largest("vxKn"), largest("vyKn")
    notes = [
        "The horizontal storey forces above the cut and their moments about it.",
        (
            "Response spectrum values are peaks: the moment at the cut adds the storey's peak "
            "shear times its arm, on the safe side."
        ),
    ]
    index = result_tables.table_index(out_dir, model_path)["results"]
    left_out = sum(e["group"] == "spectrum" for e in index)
    if left_out:
        notes.append(
            f"Response spectrum design combinations ({left_out}) have no storey forces here: "
            "the largest values are without them."
        )
    return result(
        summary={
            "cutElevationM": z_cut,
            "storey": storey,
            "casesIntegrated": len(rows),
            "largestVxKn": vx["vxKn"],
            "largestVxFrom": vx["case"],
            "largestVyKn": vy["vyKn"],
            "largestVyFrom": vy["case"],
        },
        tables=[
            table(
                f"Section cut at z = {z_cut:g} m ({storey})",
                [
                    ("case", "Case or combination"),
                    ("vxKn", "Shear along X", "kN"),
                    ("vyKn", "Shear along Y", "kN"),
                    ("mxKnM", "Overturning, X forces", "kN·m"),
                    ("myKnM", "Overturning, Y forces", "kN·m"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "results.resultSets",
    "Result Sets",
    part="fem",
    fields=[
        text("setName", "Result set name", "uls-governing"),
        text(
            "cases",
            "Cases and combinations",
            "",
            help="Names separated by semicolons. Empty: every design combination.",
        ),
    ],
    requires_project=True,
)
def result_sets(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Save a named choice of cases and combinations of the last run."""
    out_dir, model_path = require_results(ctx)
    entries = result_tables.table_index(out_dir, model_path)["results"]
    if not entries:
        raise FeatureInputError("The last analysis has no results. Run the analysis.")
    names = [n for n in values["cases"].split(";") if n.strip()]
    if names:
        chosen = [table_results.choose(entries, n) for n in names]
        chosen = [e for i, e in enumerate(chosen) if e not in chosen[:i]]
    else:
        chosen = [e for e in entries if e["group"] in ("combination", "spectrum")]
        if not chosen:
            raise FeatureInputError("The run has no design combination: name the load cases.")
    rows = [{"key": e["key"], "label": e["label"], "group": e["group"]} for e in chosen]
    name = export_name(values["setName"], "result-set", ".json")
    path = export_fem_file(
        ctx, f"result-set-{name}", format_json({"name": values["setName"], "results": rows})
    )
    return result(
        summary={"setName": values["setName"], "entries": len(rows), "setPath": str(path)},
        tables=[
            table(
                "Saved result set",
                [("key", "Key"), ("label", "Label"), ("kind", "Kind")],
                [{**r, "kind": _GROUPS.get(r["group"], r["group"])} for r in rows],
            )
        ],
        notes=[f"Result set saved to {path}"],
    )


@feature(
    "results.resultViews",
    "Result Views",
    part="fem",
    fields=[
        select(
            "viewPreset",
            "View preset",
            [
                ("iso", "Isometric 3D"),
                ("plan", "Top Plan"),
                ("elevX", "X-Z Elevation"),
                ("elevY", "Y-Z Elevation"),
            ],
            "iso",
        ),
        select(
            "diagram",
            "Active diagram",
            [("M3", "Bending M3"), ("V2", "Shear V2"), ("deformed", "Deflected Shape")],
            "M3",
        ),
        CASE,
    ],
    requires_project=True,
)
def result_views(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Save a camera, a diagram and the result it shows, with the largest value it will show."""
    deformed = values["diagram"] == "deformed"
    needed = "displacements" if deformed else "members"
    entries = table_results.entries(ctx, needed)
    entry = table_results.choose(entries, values["caseFilter"])
    if deformed:
        moved = _movement(ctx, entry["key"])
        largest, unit, at = moved["peak"], "mm", moved["at"]
    else:
        key = values["diagram"]
        found = table_results.read(ctx, entry, "members")
        if not found.rows:
            raise FeatureInputError("The last analysis has no beams, columns or braces.")
        top = max(found.rows, key=lambda r: abs(peak(r, key)))
        largest, unit = peak(top, key), FORCES[key]
        at = f"{top['Member']}, {top['Station']:g} m"
    cameras = {
        "iso": {"azimuthDeg": 45.0, "elevationDeg": 30.0},
        "plan": {"azimuthDeg": 0.0, "elevationDeg": 90.0},
        "elevX": {"azimuthDeg": 0.0, "elevationDeg": 0.0},
        "elevY": {"azimuthDeg": 90.0, "elevationDeg": 0.0},
    }
    view = {
        "camera": values["viewPreset"],
        **cameras[values["viewPreset"]],
        "diagram": values["diagram"],
        "resultKey": entry["key"],
        "result": entry["label"],
        "sourceTable": needed,
    }
    path = export_fem_file(ctx, f"result-view-{values['viewPreset']}.json", format_json(view))
    return result(
        summary={
            "camera": values["viewPreset"],
            "diagram": values["diagram"],
            "case": entry["label"],
            "largestValue": f"{largest:.2f} {unit}",
            "largestAt": at,
            "availableCases": len(entries),
            "viewPath": str(path),
        },
        tables=[
            table(
                "Saved result view",
                [("setting", "Setting"), ("value", "Value")],
                [{"setting": k, "value": str(v)} for k, v in view.items()],
            )
        ],
        notes=[f"The view is saved to {path}."],
    )
