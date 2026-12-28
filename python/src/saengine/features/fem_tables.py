"""Analysis Charts - Tables tab: reaction/member/node tables, filtering, sorting, pivots, Excel/CSV export."""

from __future__ import annotations

import csv
import html
import io
import os
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from saengine.features import (
    FeatureContext,
    FeatureInputError,
    checkbox,
    number,
    result,
    select,
    table,
    table_results,
    text,
)
from saengine.features.fem_common import export_fem_file, format_json, require_results, require_root
from saengine.features.fem_results import (
    AXES_NOTE,
    CASE,
    FORCE_CASE,
    FORCES,
    MEMBER,
    export_name,
    feature,
    forces,
    governing_table,
    high,
    listed,
    low,
    member_line,
    peak,
    source,
)
from saengine.features.table_results import ResultTable
from saengine.fem import result_tables

_FORCE = select(
    "columnKey",
    "Force",
    [
        ("M3", "M3, bending"),
        ("M2", "M2, bending"),
        ("V2", "V2, shear"),
        ("V3", "V3, shear"),
        ("P", "P, axial"),
        ("T", "T, torsion"),
    ],
    "M3",
)
_KINDS = [
    ("members", "Member forces"),
    ("reactions", "Support reactions"),
    ("displacements", "Joint displacements"),
]
_KIND = select("tableKind", "Table type", _KINDS, "members")
_KIND_CASE = text(
    "caseFilter",
    "Case or combination",
    "",
    help="Empty: the envelope of all design combinations for member forces, the first design "
    "combination for reactions and displacements.",
)
_MILLIRAD_NOTE = "Rotations are in thousandths of a radian (mrad)."


def _rows(found: ResultTable) -> list[dict[str, Any]]:
    if not found.rows:
        raise FeatureInputError(f"{found.title} has no rows.")
    return found.rows


def _table_of(ctx: FeatureContext, kind: str, wanted: str) -> ResultTable:
    """Member forces, reactions or displacements of a result."""
    if kind == "members":
        found = forces(ctx, wanted)
    else:
        found = table_results.pick(ctx, kind, wanted)
    _rows(found)
    return found


def _force_key(values: dict[str, Any]) -> str:
    """The force chosen; a name typed by a script is taken whatever its case."""
    key = str(values["columnKey"]).strip().upper()
    if key not in FORCES:
        raise FeatureInputError(f"There is no force '{values['columnKey']}': {', '.join(FORCES)}.")
    return key


def _with_source(
    found: ResultTable, key: str
) -> tuple[list[tuple[str, str, str]], Callable[[dict[str, Any]], dict[str, Any]]]:
    """The columns of a member table and, for the envelope, the combination ``key`` is from."""
    if found.key != "envelope":
        return list(found.columns), lambda row: row
    return (
        [*found.columns, ("from", f"Largest {key} from", "")],
        lambda row: {**row, "from": source(row, key)},
    )


def _with_sources(found: ResultTable) -> list[tuple[str, str, str]]:
    """The columns of a table for a file: the envelope's with every value's combination."""
    if found.key != "envelope":
        return list(found.columns)
    return [
        *found.columns,
        *((f"{k}{side}From", f"{k} {side} from", "") for k in FORCES for side in ("min", "max")),
    ]


def _headings(columns: list[tuple[str, str, str]]) -> list[str]:
    return [f"{title} [{unit}]" if unit else title for _, title, unit in columns]


def _millirad(found: ResultTable) -> ResultTable:
    """The displacements with the rotations in mrad: a window rounds to four decimals, which
    leaves nothing of a rotation in rad."""
    turns = [c[0] for c in found.columns if c[2] == "rad"]
    return ResultTable(
        found.key,
        found.label,
        found.title,
        [(k, title, "mrad" if k in turns else unit) for k, title, unit in found.columns],
        [{k: 1e3 * v if k in turns else v for k, v in r.items()} for r in found.rows],
        found.notes,
    )


@feature(
    "femTables.reactionTable",
    "Reaction Table",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def reaction_table(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Support reactions Fx, Fy, Fz, Mx, My, Mz of a case or combination, with their total."""
    found = _table_of(ctx, "reactions", values["caseFilter"])
    supports = [r for r in found.rows if r["Support"] != "Total"]
    total = next((r for r in found.rows if r["Support"] == "Total"), None)
    if not supports:
        raise FeatureInputError("The analysis model has no supports with reactions.")
    most = max(supports, key=lambda r: high(r, "Fz"))
    least = min(supports, key=lambda r: low(r, "Fz"))
    summary: dict[str, Any] = {"case": found.label, "supports": len(supports)}
    if total is not None:
        summary |= {f"total{k}Kn": total[k] for k in ("Fx", "Fy", "Fz")}
    summary |= {
        "largestFzKn": high(most, "Fz"),
        "largestFzAt": most["Support"],
        "leastFzKn": low(least, "Fz"),
        "leastFzAt": least["Support"],
    }
    notes = [*found.notes, "Forces of the supports on the building, global axes: Fz positive up."]
    uplift = [r["Support"] for r in supports if low(r, "Fz") < 0]
    if uplift:
        notes.append(f"In tension (uplift): {', '.join(uplift)}.")
    if total is None:
        notes.append(
            "No total: the peaks of a response spectrum combination do not act at one time."
        )
    else:
        notes.append("The moments are about each support, so their total is no overturning moment.")
    return result(
        summary=summary,
        tables=[table(f"Support reactions ({found.label})", found.columns, found.rows)],
        notes=notes,
    )


@feature(
    "femTables.memberForces",
    "Member Forces",
    part="fem",
    fields=[MEMBER, FORCE_CASE],
    requires_project=True,
)
def member_forces(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Member forces P, V2, V3, T, M2, M3 at the stations of one or all members."""
    member = values["memberId"].strip()
    if member:
        found, _ = member_line(ctx, member, values["caseFilter"])
    else:
        found = forces(ctx, values["caseFilter"])
    rows, notes = _rows(found), []
    return result(
        summary={
            "case": found.label,
            "members": len({r["Member"] for r in rows}),
            "rows": len(rows),
        },
        tables=[
            governing_table(rows, FORCES, found.label),
            table(f"Member forces ({found.label})", found.columns, listed(rows, notes)),
        ],
        notes=[*notes, AXES_NOTE],
    )


def _holds(point: str, words: str) -> bool:
    """Whether a point's name holds the words, not as a part of a longer number or grid name:
    "Level 1" is not in "Level 10", nor "A-1" in "AA-1"."""
    start = r"(?<![^\W_])" if words[:1].isalnum() else ""
    end = r"(?!\d)" if words[-1:].isdigit() else ""
    return re.search(start + re.escape(words) + end, point, re.IGNORECASE) is not None


@feature(
    "femTables.nodeResults",
    "Node Results",
    part="fem",
    fields=[
        CASE,
        text(
            "pointFilter",
            "Points holding",
            "",
            help="Part of a point's name: a grid (B-3) or a level (Level 2). Empty: all.",
        ),
    ],
    requires_project=True,
)
def node_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Joint displacements Ux, Uy, Uz and rotations of a case or combination."""
    found = _millirad(_table_of(ctx, "displacements", values["caseFilter"]))
    rows = [r for r in found.rows if _holds(str(r["Point"]), values["pointFilter"].strip())]
    if not rows:
        raise FeatureInputError(f"No point's name holds '{values['pointFilter'].strip()}'.")
    summary: dict[str, Any] = {"case": found.label, "points": len(rows)}
    for key in ("Ux", "Uy", "Uz"):
        top = max(rows, key=lambda r, key=key: abs(r[key]))
        summary[f"largest{key}Mm"] = top[key]
        if top[key]:
            summary[f"largest{key}At"] = top["Point"]
    notes = [*found.notes, _MILLIRAD_NOTE]
    return result(
        summary=summary,
        tables=[table(f"Joint displacements ({found.label})", found.columns, listed(rows, notes))],
        notes=notes,
    )


@feature(
    "femTables.filterResults",
    "Filter Results",
    part="fem",
    fields=[
        _FORCE,
        number(
            "minAbsValue",
            "Minimum absolute value",
            5.0,
            min=0.0,
            help="In kN for P, V2, V3; in kN·m for T, M2, M3.",
        ),
        FORCE_CASE,
    ],
    requires_project=True,
)
def filter_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The member stations whose force is at least a value, of either sign."""
    key, limit = _force_key(values), values["minAbsValue"]
    found = forces(ctx, values["caseFilter"])
    rows = [r for r in _rows(found) if abs(peak(r, key)) >= limit]
    columns, full = _with_source(found, key)
    notes: list[str] = []
    if not rows:
        most = max(found.rows, key=lambda r: abs(peak(r, key)))
        notes.append(
            f"No station reaches it. The largest {key} is {peak(most, key):g} {FORCES[key]}, "
            f"in {most['Member']}."
        )
    shown = [full(r) for r in listed(rows, notes)]
    return result(
        summary={
            "case": found.label,
            "matchedRows": len(rows),
            "ofRows": len(found.rows),
            "members": len({r["Member"] for r in rows}),
            "threshold": f"|{key}| >= {limit:g} {FORCES[key]}",
        },
        tables=[table(f"{found.label}, |{key}| >= {limit:g} {FORCES[key]}", columns, shown)],
        notes=[*notes, AXES_NOTE],
    )


@feature(
    "femTables.sortResults",
    "Sort Results",
    part="fem",
    fields=[
        _FORCE,
        checkbox("descending", "Largest first, by |value|", True),
        FORCE_CASE,
    ],
    requires_project=True,
)
def sort_results(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The member stations in the order of the size of a force."""
    key = _force_key(values)
    found = forces(ctx, values["caseFilter"])
    rows = sorted(_rows(found), key=lambda r: abs(peak(r, key)), reverse=bool(values["descending"]))
    columns, full = _with_source(found, key)
    notes: list[str] = []
    first = rows[0]
    return result(
        summary={
            "case": found.label,
            "sortedBy": f"|{key}|",
            "rows": len(rows),
            "firstValue": f"{peak(first, key):g} {FORCES[key]}",
            "firstAt": f"{first['Member']}, {first['Station']:g} m",
        },
        tables=[
            table(
                f"{found.label}, sorted by |{key}|",
                columns,
                [full(r) for r in listed(rows, notes)],
            )
        ],
        notes=[*notes, AXES_NOTE],
    )


@feature(
    "femTables.tableSets",
    "Table Sets",
    part="fem",
    fields=[],
    requires_project=True,
)
def table_sets(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The result tables the last run has, for each case, combination and envelope."""
    out_dir, model_path = require_results(ctx)
    entries = result_tables.table_index(out_dir, model_path)["results"]
    if not entries:
        raise FeatureInputError("The last analysis has no results. Run the analysis.")
    rows = [
        {
            "key": str(e["key"]),
            "label": str(e["label"]),
            "group": str(e["group"]),
            "count": len(e["tables"]),
            "tables": ", ".join(t["title"] for t in e["tables"]),
            "warning": "; ".join(e.get("warnings", [])),
        }
        for e in entries
    ]
    return result(
        summary={"resultSets": len(rows), "tables": sum(r["count"] for r in rows)},
        tables=[
            table(
                "Available result table sets",
                [
                    ("key", "Key"),
                    ("label", "Label"),
                    ("group", "Group"),
                    ("count", "Count"),
                    ("tables", "Tables"),
                    ("warning", "Warning"),
                ],
                rows,
            )
        ],
    )


# ─────────────────────────────── exports ───────────────────────────────

_SCOPE = select(
    "scope",
    "Results",
    [
        ("combinations", "Design combinations and envelope"),
        ("cases", "Load cases"),
        ("all", "Load cases, combinations and envelope"),
    ],
    "combinations",
)
#: Tables of a static result an export takes; the buckling ones are analyses of their own.
_EXPORTED = ("displacements", "reactions", "members", "envelope")


def _scope_entries(ctx: FeatureContext, scope: str) -> list[dict[str, Any]]:
    out_dir, model_path = require_results(ctx)
    entries = [
        e
        for e in result_tables.table_index(out_dir, model_path)["results"]
        if (scope == "all" or (e["group"] == "case") == (scope == "cases"))
        and any(t["id"] in _EXPORTED for t in e["tables"])
    ]
    if not entries:
        raise FeatureInputError("The last analysis has no such result tables to export.")
    return entries


def _export_path(ctx: FeatureContext, name: str, default: str, suffix: str) -> Path:
    folder = require_root(ctx, "an export") / "08 FEM" / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / export_name(name, default, suffix)


@feature(
    "femTables.excelRoundTrip",
    "Excel Round Trip",
    part="fem",
    fields=[_SCOPE, text("filename", "Excel workbook filename", "fem-results.xlsx")],
    requires_project=True,
)
def excel_round_trip(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export every row of the result tables to an Excel workbook and read it back."""
    out_dir, model_path = require_results(ctx)
    entries = _scope_entries(ctx, values["scope"])
    target = _export_path(ctx, values["filename"], "fem-results", ".xlsx")
    names = {str(e["label"]) for e in entries if e["key"] != "envelope"}
    extra = []
    if any(e["key"] == "envelope" for e in entries):
        # The envelope the windows show: with the response spectrum combinations and the names.
        found = forces(ctx)
        names.add(found.label)
        columns = _with_sources(found)
        extra.append(
            {
                "name": "Member forces, envelope",
                "columns": ["Result", *_headings(columns)],
                "rows": [[found.label, *(r[k] for k, *_ in columns)] for r in found.rows],
                "notes": [AXES_NOTE],
            }
        )
    try:
        written = result_tables.export_xlsx(
            out_dir,
            model_path,
            target,
            keys=[e["key"] for e in entries],
            tables=[t for t in _EXPORTED if t != "envelope"],
            extra=extra,
        )
    except (ValueError, OSError) as error:
        raise FeatureInputError(f"The workbook was not written: {error}") from error
    sheets = _read_back(target, names)
    read_back = sum(s["rows"] for s in sheets)
    problems = []
    if read_back != written["rows"]:
        problems.append(f"{written['rows']} rows were written but {read_back} are in the workbook.")
    return result(
        summary={
            "resultsExported": len(entries),
            "sheets": len(sheets),
            "rowsWritten": written["rows"],
            "rowsReadBack": read_back,
            "xlsxPath": str(target),
        },
        tables=[
            table(
                "Sheets of the workbook",
                [("sheet", "Sheet"), ("results", "Results"), ("rows", "Rows")],
                sheets,
            )
        ],
        notes=[
            f"Workbook written to {target}",
            "The buckling tables are not in it: export them from the Result Tables panel.",
        ],
        problems=problems,
    )


def _read_back(path: Path, results: set[str]) -> list[dict[str, Any]]:
    """The rows each sheet holds; the notes below a table are not rows of a result."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True)
    try:
        sheets = []
        for sheet in book.worksheets:
            first = [
                str(row[0])
                for row in sheet.iter_rows(min_row=2, max_col=1, values_only=True)
                if row and str(row[0]) in results
            ]
            sheets.append({"sheet": sheet.title, "results": len(set(first)), "rows": len(first)})
        return sheets
    finally:
        book.close()


def _sql_name(key: str, unit: str) -> str:
    """``M3max`` in kN·m: ``M3max_kNm``."""
    plain = re.sub(r"\W", "", unit)
    return f"{key}_{plain}" if plain else key


@feature(
    "femTables.accessDatabase",
    "Access Database",
    part="fem",
    fields=[_SCOPE, text("filename", "SQLite database filename", "fem-results.sqlite")],
    requires_project=True,
)
def access_database(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export member forces, reactions and displacements to a relational SQLite database."""
    entries = _scope_entries(ctx, values["scope"])
    target = _export_path(ctx, values["filename"], "fem-results", ".sqlite")
    part = target.with_name(f".{target.stem}.{os.getpid()}.partial")
    part.unlink(missing_ok=True)
    counts: dict[str, int] = {}
    base = {"members": "member_forces", "envelope": "member_forces"}
    connection = sqlite3.connect(str(part))
    try:
        connection.execute("CREATE TABLE results (key TEXT PRIMARY KEY, label TEXT, kind TEXT)")
        for entry in entries:
            connection.execute(
                "INSERT INTO results VALUES (?, ?, ?)",
                (entry["key"], entry["label"], entry["group"]),
            )
            for listed_table in entry["tables"]:
                kind = listed_table["id"]
                if kind not in _EXPORTED:
                    continue
                # The database's envelope is the one the windows show: with the spectrum
                # combinations.
                found = forces(ctx) if kind == "envelope" else table_results.read(ctx, entry, kind)
                # A range (envelope, response spectrum) has other columns than one value.
                name = base.get(kind, kind)
                if any(k.endswith("max") for k, *_ in found.columns):
                    name += "_range"
                if name not in counts:
                    columns = ", ".join(
                        f'"{_sql_name(k, unit)}" '
                        + ("TEXT" if k in ("Member", "Support", "Point") else "REAL")
                        for k, _, unit in found.columns
                    )
                    connection.execute(
                        f'CREATE TABLE "{name}" (result TEXT REFERENCES results(key), {columns})'
                    )
                    counts[name] = 0
                keys = [c[0] for c in found.columns]
                marks = ", ".join("?" * (len(keys) + 1))
                connection.executemany(
                    f'INSERT INTO "{name}" VALUES ({marks})',
                    [(entry["key"], *(r[k] for k in keys)) for r in found.rows],
                )
                counts[name] += len(found.rows)
        connection.commit()
    except BaseException:
        connection.close()
        part.unlink(missing_ok=True)
        raise
    connection.close()
    try:
        os.replace(part, target)
    except OSError as error:
        part.unlink(missing_ok=True)
        raise FeatureInputError(
            f"{target.name} is open in another program: close it and export again."
        ) from error
    rows = [{"table": "results", "rows": len(entries)}]
    rows += [{"table": name, "rows": count} for name, count in counts.items()]
    return result(
        summary={
            "results": len(entries),
            "rowsInserted": sum(counts.values()),
            "dbPath": str(target),
        },
        tables=[table("Tables of the database", [("table", "Table"), ("rows", "Rows")], rows)],
        notes=[
            f"SQLite database written to {target}",
            (
                "The tables join on result = results.key; those ending in _range hold the least and "
                "greatest values. Each column's name ends in its unit."
            ),
        ],
    )


@feature(
    "femTables.csvExport",
    "CSV Export",
    part="fem",
    fields=[_KIND, _KIND_CASE, text("filename", "CSV filename", "fem-table.csv")],
    requires_project=True,
)
def csv_export(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export every row of a result table to a UTF-8 CSV file."""
    found = _table_of(ctx, values["tableKind"], values["caseFilter"])
    columns = _with_sources(found)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(_headings(columns))
    writer.writerows([r[k] for k, *_ in columns] for r in found.rows)
    # The mark at the start makes a spreadsheet read "kN·m" as UTF-8; bytes keep the line ends.
    path = export_fem_file(
        ctx,
        export_name(values["filename"], "fem-table", ".csv"),
        buffer.getvalue().encode("utf-8-sig"),
    )
    notes = [f"CSV written to {path}"]
    preview = found.rows[:20]
    if len(preview) < len(found.rows):
        notes.append(f"The first 20 of {len(found.rows)} rows are shown here; the file has all.")
    return result(
        summary={"case": found.label, "rowsExported": len(found.rows), "csvPath": str(path)},
        tables=[table(f"Preview: {found.title}", found.columns, preview)],
        notes=notes,
    )


# ─────────────────────────────── rows and columns ───────────────────────────────


@feature(
    "femTables.selectRows",
    "Select Rows",
    part="fem",
    fields=[
        text("memberPrefix", "Member name starts with", "", help="Empty: every member."),
        _FORCE,
        number(
            "minVal",
            "Minimum size of the force",
            0.0,
            min=0.0,
            help="In kN for P, V2, V3; in kN·m for T, M2, M3.",
        ),
        FORCE_CASE,
    ],
    requires_project=True,
)
def select_rows(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The stations of the members whose name starts with a text, from a least force on."""
    key, prefix = _force_key(values), values["memberPrefix"].strip().lower()
    found = forces(ctx, values["caseFilter"])
    named = [r for r in _rows(found) if r["Member"].lower().startswith(prefix)]
    if not named:
        raise FeatureInputError(
            f"No member's name starts with '{values['memberPrefix'].strip()}', such as "
            f"{found.rows[0]['Member']}."
        )
    rows = [r for r in named if abs(peak(r, key)) >= values["minVal"]]
    return _selection(found, rows, key, "Selected rows")


@feature(
    "femTables.invertRows",
    "Invert Rows",
    part="fem",
    fields=[
        text("excludePrefix", "Leave out members starting with", "B"),
        _FORCE,
        FORCE_CASE,
    ],
    requires_project=True,
)
def invert_rows(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The stations of every member whose name does not start with a text."""
    key, prefix = _force_key(values), values["excludePrefix"].strip().lower()
    if not prefix:
        raise FeatureInputError("Enter the start of the names to leave out.")
    found = forces(ctx, values["caseFilter"])
    rows = [r for r in _rows(found) if not r["Member"].lower().startswith(prefix)]
    return _selection(found, rows, key, f"Without '{values['excludePrefix'].strip()}...'")


def _selection(
    found: ResultTable, rows: list[dict[str, Any]], key: str, title: str
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "case": found.label,
        "selectedRows": len(rows),
        "ofRows": len(found.rows),
        "members": len({r["Member"] for r in rows}),
    }
    notes: list[str] = []
    if rows:
        top = max(rows, key=lambda r: abs(peak(r, key)))
        summary[f"largest{key}"] = f"{peak(top, key):g} {FORCES[key]}"
        summary[f"largest{key}At"] = f"{top['Member']}, {top['Station']:g} m"
    else:
        notes.append("No row is left.")
    columns, full = _with_source(found, key)
    return result(
        summary=summary,
        tables=[table(f"{title} ({found.label})", columns, [full(r) for r in listed(rows, notes)])],
        notes=[*notes, AXES_NOTE],
    )


def _plan_groups(ctx: FeatureContext) -> dict[str, dict[str, str]]:
    """Each member's kind, storey and type in the floor plan."""
    plan = ctx.raw("floorPlan") or {}
    names = {s["id"]: str(s.get("name") or s["id"]) for s in plan.get("stories") or []}
    out = {}
    for group, kind in (("beams", "Beams"), ("columns", "Columns")):
        for member in plan.get(group) or []:
            level = member.get("story") or member.get("top")
            out[str(member["id"])] = {
                "kind": kind,
                "storey": names.get(level, str(level)),
                "type": str(member.get("type") or ""),
            }
    return out


@feature(
    "femTables.rowGroups",
    "Row Groups",
    part="fem",
    fields=[
        select(
            "groupBy",
            "Group by",
            [
                ("member", "Member"),
                ("storey", "Storey and kind"),
                ("type", "Object type"),
                ("kind", "Beams, columns"),
            ],
            "member",
        ),
        FORCE_CASE,
    ],
    requires_project=True,
)
def row_groups(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The governing forces of each member, storey, object type or kind of member."""
    found = forces(ctx, values["caseFilter"])
    by = values["groupBy"]
    plan = _plan_groups(ctx) if by != "member" else {}

    def group(member: str) -> str:
        if by == "member":
            return member
        known = plan.get(member)
        if known is None:
            return "Not on the floor plan"
        return f"{known['storey']}, {known['kind'].lower()}" if by == "storey" else known[by]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _rows(found):
        grouped.setdefault(group(row["Member"]), []).append(row)
    out = []
    for name, rows in grouped.items():
        record: dict[str, Any] = {
            "group": name,
            "members": len({r["Member"] for r in rows}),
            "stations": len(rows),
            "Pmin": min(low(r, "P") for r in rows),
            "Pmax": max(high(r, "P") for r in rows),
        }
        for key in ("V2", "V3", "T", "M2", "M3"):
            record[key] = max(abs(peak(r, key)) for r in rows)
        top = max(rows, key=lambda r: abs(peak(r, "M3")))
        record["at"] = f"{top['Member']}, {top['Station']:g} m"
        record["from"] = source(top, "M3") or found.label
        out.append(record)
    notes: list[str] = []
    title = {"member": "Member", "storey": "Storey", "type": "Object type", "kind": "Kind"}[by]
    return result(
        summary={"case": found.label, "groups": len(grouped), "rows": len(found.rows)},
        tables=[
            table(
                f"Governing forces by {title.lower()} ({found.label})",
                [
                    ("group", title),
                    ("members", "Members"),
                    ("stations", "Stations"),
                    ("Pmin", "P min", "kN"),
                    ("Pmax", "P max", "kN"),
                    *((k, f"Max |{k}|", FORCES[k]) for k in ("V2", "V3", "T", "M2", "M3")),
                    ("at", "Largest M3 at"),
                    ("from", "Largest M3 from"),
                ],
                listed(out, notes),
            )
        ],
        notes=[*notes, "The values of a group need not act together.", AXES_NOTE],
    )


@feature(
    "femTables.columnSets",
    "Column Sets",
    part="fem",
    fields=[
        select(
            "preset",
            "Column preset",
            [
                ("flexure", "Flexure & Axial (P, M2, M3)"),
                ("shear", "Shear & Torsion (V2, V3, T)"),
                ("all", "All Force Columns"),
            ],
            "flexure",
        ),
        MEMBER,
        FORCE_CASE,
    ],
    requires_project=True,
)
def column_sets(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The member force table with the columns of one kind of check."""
    wanted = {
        "flexure": ("P", "M2", "M3"),
        "shear": ("V2", "V3", "T"),
        "all": tuple(FORCES),
    }[values["preset"]]
    found, notes = _members_table(ctx, values), []
    columns = [
        c
        for c in found.columns
        if c[0] in ("Member", "Station") or re.sub(r"min$|max$", "", c[0]) in wanted
    ]
    return result(
        summary={
            "case": found.label,
            "visibleColumns": len(columns),
            "rows": len(found.rows),
        },
        tables=[
            governing_table(found.rows, wanted, found.label),
            table(f"{', '.join(wanted)} ({found.label})", columns, listed(found.rows, notes)),
        ],
        notes=[*notes, AXES_NOTE],
    )


def _members_table(ctx: FeatureContext, values: dict[str, Any]) -> ResultTable:
    """The forces of the member named, or of all of them."""
    member = values["memberId"].strip()
    if member:
        return member_line(ctx, member, values["caseFilter"])[0]
    found = forces(ctx, values["caseFilter"])
    _rows(found)
    return found


@feature(
    "femTables.renameColumns",
    "Rename Columns",
    part="fem",
    fields=[
        text("pLabel", "Label for P", "Axial N"),
        text("m3Label", "Label for M3", "Major Moment My"),
        MEMBER,
        FORCE_CASE,
    ],
    requires_project=True,
)
def rename_columns(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The member force table with your own names for P and M3."""
    found, notes = _members_table(ctx, values), []
    names = {"P": values["pLabel"].strip(), "M3": values["m3Label"].strip()}
    renamed, columns = [], []
    for key, title, unit in found.columns:
        force = re.sub(r"min$|max$", "", key)
        if names.get(force):
            title = title.replace(force, names[force], 1)
            renamed.append(key)
        columns.append((key, title, unit))
    return result(
        summary={"case": found.label, "renamedCount": len(renamed), "rows": len(found.rows)},
        tables=[table(f"Member forces ({found.label})", columns, listed(found.rows, notes))],
        notes=[*notes, "The names are for this table only. " + AXES_NOTE],
    )


@feature(
    "femTables.numberFormats",
    "Number Formats",
    part="fem",
    fields=[
        number("decimals", "Decimal places", 2, min=0, max=3),
        _KIND,
        _KIND_CASE,
    ],
    requires_project=True,
)
def number_formats(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """A result table with the same number of decimals in every value."""
    places = min(max(int(values["decimals"]), 0), 3)
    found = _table_of(ctx, values["tableKind"], values["caseFilter"])
    if values["tableKind"] == "displacements":
        found = _millirad(found)
    notes: list[str] = []
    rows = [{k: _fixed(r[k], places) for k, *_ in found.columns} for r in listed(found.rows, notes)]
    return result(
        summary={"case": found.label, "decimals": places, "rows": len(found.rows)},
        tables=[table(f"{found.title}, {places} decimals", found.columns, rows)],
        notes=[*notes, "The analysis tables keep forces to 0.01 kN and displacements to 0.001 mm."],
    )


def _fixed(value: Any, places: int) -> Any:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    return f"{round(value, places) + 0.0:.{places}f}"


@feature(
    "femTables.conditionalColour",
    "Conditional Colour",
    part="fem",
    fields=[
        number(
            "alertM3Knm",
            "Red from this size on",
            25.0,
            min=0.01,
            help="In kN for P, V2, V3; in kN·m for T, M2, M3.",
        ),
        number("amberPercent", "Amber from", 70.0, unit="%", min=1.0, max=100.0),
        _FORCE,
        FORCE_CASE,
    ],
    requires_project=True,
)
def conditional_colour(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Green, amber or red for each member station by the size of a force."""
    key, red = _force_key(values), values["alertM3Knm"]
    amber = red * values["amberPercent"] / 100.0
    found = forces(ctx, values["caseFilter"])
    counts = {"RED": 0, "AMBER": 0, "GREEN": 0}
    rows = []
    for row in _rows(found):
        value = peak(row, key)
        band = "RED" if abs(value) >= red else "AMBER" if abs(value) >= amber else "GREEN"
        counts[band] += 1
        rows.append(
            {
                "member": row["Member"],
                "stationM": row["Station"],
                "value": value,
                "band": band,
                "from": source(row, key) or found.label,
            }
        )
    rows.sort(key=lambda r: -abs(r["value"]))
    notes: list[str] = []
    return result(
        summary={
            "case": found.label,
            "redFrom": f"{red:g} {FORCES[key]}",
            "amberFrom": f"{amber:g} {FORCES[key]}",
            "criticalRedRows": counts["RED"],
            "amberRows": counts["AMBER"],
            "greenRows": counts["GREEN"],
        },
        tables=[
            table(
                f"{key} by size ({found.label})",
                [
                    ("member", "Member"),
                    ("stationM", "Station", "m"),
                    ("value", key, FORCES[key]),
                    ("band", "Colour"),
                    ("from", "Case or combination"),
                ],
                listed(rows, notes),
            )
        ],
        notes=[*notes, "The colours compare with the value entered here, not with a capacity."],
    )


# ─────────────────────────────── the styled table ───────────────────────────────

_PRINTED = [_KIND, _KIND_CASE, text("filename", "File name", "fem-table.html")]
_HEIGHTS = {"compact": 22, "standard": 28, "print": 36}


def _styled(
    ctx: FeatureContext,
    values: dict[str, Any],
    setting: dict[str, Any],
    *,
    style: str = "zebra",
    height: int = 28,
    freeze_top: bool = True,
    freeze_columns: int = 1,
) -> dict[str, Any]:
    """Writes every row of a result table as a page to read or print with the look chosen."""
    found = _table_of(ctx, values["tableKind"], values["caseFilter"])
    if values["tableKind"] == "displacements":
        found = _millirad(found)
    rules = [
        "body{font:13px sans-serif;margin:16px}table{border-collapse:separate;border-spacing:0}",
        (
            f"th,td{{height:{height}px;padding:0 8px;text-align:right;white-space:nowrap;"
            "background:#fff;min-width:64px;box-sizing:border-box}"
        ),
        "th{background:#1e293b;color:#fff}th:first-child,td:first-child{text-align:left}",
        {
            "zebra": "tbody tr:nth-child(even) td{background:#eef2f7}",
            "grid": "th,td{border:1px solid #94a3b8}",
            "minimal": "td{border-bottom:1px solid #cbd5e1}",
        }[style],
    ]
    if freeze_top:
        rules.append("thead th{position:sticky;top:0;z-index:2}thead{display:table-header-group}")
    # Fixed widths, so that each frozen column knows where the ones before it end.
    left = 0
    for i in range(min(freeze_columns, len(found.columns))):
        width = 200 if i == 0 else 90
        cell = f":nth-child({i + 1})"
        rules.append(
            f"th{cell},td{cell}{{position:sticky;left:{left}px;width:{width}px;"
            f"min-width:{width}px;max-width:{width}px;overflow:hidden;text-overflow:ellipsis;"
            f"z-index:1}}thead th{cell}{{z-index:3}}"
        )
        left += width
    head = "".join(f"<th>{html.escape(h)}</th>" for h in _headings(found.columns))
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(r[k]))}</td>" for k, *_ in found.columns)
        + "</tr>\n"
        for r in found.rows
    )
    page = (
        f'<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>{html.escape(found.title)}'
        f"</title><style>{''.join(rules)}</style></head><body><h3>{html.escape(found.title)}</h3>"
        f"<table><thead><tr>{head}</tr></thead><tbody>\n{body}</tbody></table></body></html>\n"
    )
    path = export_fem_file(ctx, export_name(values["filename"], "fem-table", ".html"), page)
    return result(
        summary={
            "case": found.label,
            **setting,
            "rowsWritten": len(found.rows),
            "pagePath": str(path),
        },
        tables=[
            table(
                "Table page",
                [("setting", "Setting"), ("value", "Value")],
                [
                    {"setting": "Table", "value": found.title},
                    {"setting": "Style", "value": style},
                    {"setting": "Row height", "value": f"{height} px"},
                    {"setting": "Header row stays", "value": "yes" if freeze_top else "no"},
                    {"setting": "Left columns that stay", "value": str(freeze_columns)},
                ],
            )
        ],
        notes=[
            (
                f"The table is written with this look to {path}: open it in a browser to read or "
                "print it. The tables in the windows keep their own look."
            )
        ],
    )


@feature(
    "femTables.rowHeight",
    "Row Height",
    part="fem",
    fields=[
        select(
            "density",
            "Display density",
            [
                ("compact", "Compact (22 px)"),
                ("standard", "Standard (28 px)"),
                ("print", "Print spacious (36 px)"),
            ],
            "standard",
        ),
        *_PRINTED,
    ],
    requires_project=True,
)
def row_height(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write a result table as a page with compact, standard or spacious rows."""
    height = _HEIGHTS[values["density"]]
    return _styled(
        ctx, values, {"density": values["density"], "rowHeightPx": height}, height=height
    )


@feature(
    "femTables.freezeHeaders",
    "Freeze Headers",
    part="fem",
    fields=[
        checkbox("freezeTop", "Freeze header rows", True),
        number("freezeColumns", "Frozen left columns", 1, min=0, max=4),
        *_PRINTED,
    ],
    requires_project=True,
)
def freeze_headers(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write a result table as a page whose header and left columns stay while scrolling."""
    top, columns = bool(values["freezeTop"]), min(max(int(values["freezeColumns"]), 0), 4)
    return _styled(
        ctx,
        values,
        {"freezeTop": top, "frozenLeftColumns": columns},
        freeze_top=top,
        freeze_columns=columns,
    )


@feature(
    "femTables.tableStyles",
    "Table Styles",
    part="fem",
    fields=[
        select(
            "style",
            "Export table style",
            [
                ("zebra", "Alternating Zebra Stripes"),
                ("grid", "Full Engineering Grid"),
                ("minimal", "Horizontal Rules Only"),
            ],
            "zebra",
        ),
        *_PRINTED,
    ],
    requires_project=True,
)
def table_styles(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write a result table as a page with stripes, a full grid or horizontal rules."""
    return _styled(ctx, values, {"style": values["style"]}, style=values["style"])


# ─────────────────────────────── statistics ───────────────────────────────


@feature(
    "femTables.columnTotals",
    "Column Totals",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def column_totals(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Sum, greatest, least and mean of each support reaction column."""
    found = _table_of(ctx, "reactions", values["caseFilter"])
    # The table ends in its own total: counted too, every sum would double.
    supports = [r for r in found.rows if r["Support"] != "Total"]
    if not supports:
        raise FeatureInputError("The analysis model has no supports with reactions.")
    ranged = not found.has("Fz")
    rows = []
    for key, title, unit in found.columns[1:]:
        numbers = [float(r[key]) for r in supports]
        most, least = (best(supports, key=lambda r, key=key: r[key]) for best in (max, min))
        rows.append(
            {
                "column": title,
                "unit": unit,
                "sum": None if ranged else sum(numbers) + 0.0,
                "max": most[key],
                "maxAt": most["Support"],
                "min": least[key],
                "minAt": least["Support"],
                "mean": sum(numbers) / len(numbers) + 0.0,
            }
        )
    summary: dict[str, Any] = {"case": found.label, "supports": len(supports)}
    if ranged:
        notes = ["No sums: the peaks of a response spectrum combination do not act at one time."]
    else:
        summary |= {f"sum{r['column']}Kn": r["sum"] for r in rows if r["unit"] == "kN"}
        notes = [
            "The force sums should equal the loads applied in the case.",
            "The moments are about each support, so their sum is no overturning moment.",
        ]
    return result(
        summary=summary,
        tables=[
            table(
                f"Reaction column totals ({found.label})",
                [
                    ("column", "Column"),
                    ("unit", "Unit"),
                    ("sum", "Sum"),
                    ("max", "Max"),
                    ("maxAt", "Max at"),
                    ("min", "Min"),
                    ("minAt", "Min at"),
                    ("mean", "Mean"),
                ],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femTables.maxMinRows",
    "Max Min Rows",
    part="fem",
    fields=[_FORCE, FORCE_CASE],
    requires_project=True,
)
def max_min_rows(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The two member stations with the greatest and the least value of a force."""
    key = _force_key(values)
    found = forces(ctx, values["caseFilter"])
    rows = _rows(found)
    most = max(rows, key=lambda r: high(r, key))
    least = min(rows, key=lambda r: low(r, key))
    columns = [
        ("extreme", "Extreme"),
        ("value", key, FORCES[key]),
        ("from", "Case or combination"),
        *found.columns,
    ]
    return result(
        summary={
            "case": found.label,
            "column": f"{key} [{FORCES[key]}]",
            "maxValue": high(most, key),
            "maxAt": f"{most['Member']}, {most['Station']:g} m" if high(most, key) else "",
            "minValue": low(least, key),
            "minAt": f"{least['Member']}, {least['Station']:g} m" if low(least, key) else "",
        },
        tables=[
            table(
                f"Extreme rows for {key} ({found.label})",
                columns,
                [
                    {
                        **row,
                        "extreme": name,
                        "value": read(row, key),
                        "from": source(row, key, side) or found.label,
                    }
                    for name, row, read, side in (
                        ("Maximum", most, high, "max"),
                        ("Minimum", least, low, "min"),
                    )
                ],
            )
        ],
        notes=[AXES_NOTE],
    )


@feature(
    "femTables.rowFormulas",
    "Row Formulas",
    part="fem",
    fields=[
        number(
            "capacityKnm",
            "Capacity to divide by",
            0.0,
            min=0.0,
            help="In kN for P, V2, V3; in kN·m for T, M2, M3.",
        ),
        _FORCE,
        MEMBER,
        FORCE_CASE,
    ],
    requires_project=True,
)
def row_formulas(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The ratio of a force to a capacity you enter, at every member station."""
    key, capacity = _force_key(values), values["capacityKnm"]
    if capacity <= 0:
        raise FeatureInputError(
            f"Enter the capacity to divide {key} by, in {FORCES[key]}. The capacities worked out "
            "from the reinforcement and sections are in the design windows."
        )
    found = _members_table(ctx, values)
    rows = [
        {
            "member": r["Member"],
            "stationM": r["Station"],
            "value": peak(r, key),
            "utilRatio": abs(peak(r, key)) / capacity,
            "from": source(r, key) or found.label,
        }
        for r in found.rows
    ]
    rows.sort(key=lambda r: -r["utilRatio"])
    over = {r["member"] for r in rows if r["utilRatio"] > 1.0}
    notes: list[str] = []
    return result(
        summary={
            "case": found.label,
            "maxComputedRatio": rows[0]["utilRatio"],
            "maxAt": f"{rows[0]['member']}, {rows[0]['stationM']:g} m",
            "membersOver": len(over),
        },
        tables=[
            table(
                f"|{key}| / {capacity:g} {FORCES[key]} ({found.label})",
                [
                    ("member", "Member"),
                    ("stationM", "Station", "m"),
                    ("value", key, FORCES[key]),
                    ("utilRatio", "Ratio"),
                    ("from", "Case or combination"),
                ],
                listed(rows, notes),
            )
        ],
        notes=[
            *notes,
            (
                f"Every member is divided by the same {capacity:g} {FORCES[key]} entered here: this "
                "is not a design check."
            ),
        ],
    )


@feature(
    "femTables.pivotTable",
    "Pivot Table",
    part="fem",
    fields=[
        _FORCE,
        select(
            "resultGroup",
            "Columns",
            [("combinations", "Design combinations"), ("cases", "Load cases")],
            "combinations",
        ),
        MEMBER,
    ],
    requires_project=True,
)
def pivot_table(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The largest size of a force in each member under each combination or load case."""
    key, member = _force_key(values), values["memberId"].strip().lower()
    cases = values["resultGroup"] == "cases"
    entries = [e for e in table_results.entries(ctx, "members") if (e["group"] == "case") == cases]
    if not entries:
        raise FeatureInputError("The last analysis has no such results: choose the other columns.")
    pivot: dict[str, dict[str, Any]] = {}
    for entry in entries:
        for row in forces(ctx, entry["key"]).rows:
            if member and row["Member"].lower() != member:
                continue
            record = pivot.setdefault(row["Member"], {"member": row["Member"]})
            record[entry["key"]] = max(record.get(entry["key"], 0.0), abs(peak(row, key)))
    if not pivot:
        raise FeatureInputError(f"The results have no member '{values['memberId'].strip()}'.")
    names = {e["key"]: table_results.code(e) for e in entries}
    for record in pivot.values():
        top = max(names, key=lambda k, record=record: record.get(k, 0.0))
        record["largest"], record["from"] = record.get(top, 0.0), names[top]
    first = max(pivot.values(), key=lambda r: r["largest"])
    notes: list[str] = []
    unit = FORCES[key]
    return result(
        summary={
            "members": len(pivot),
            "caseColumns": len(entries),
            "largest": f"{first['largest']:g} {unit}",
            "largestAt": first["member"],
            "largestFrom": first["from"],
        },
        tables=[
            table(
                f"Largest |{key}| by member and result",
                [
                    ("member", "Member"),
                    ("largest", f"Largest |{key}|", unit),
                    ("from", "From"),
                    *((k, name, unit) for k, name in names.items()),
                ],
                listed(list(pivot.values()), notes),
            )
        ],
        notes=[*notes, "Sizes without signs, at the ends of the members' analysis pieces."],
    )


@feature(
    "femTables.tableSnapshot",
    "Table Snapshot",
    part="fem",
    fields=[text("snapshotName", "Snapshot tag", "baseline-tables"), _KIND_CASE],
    requires_project=True,
)
def table_snapshot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Keep the member forces, reactions and displacements of this run in a JSON file."""
    kept = []
    for kind, title in _KINDS:
        try:
            found = _table_of(ctx, kind, values["caseFilter"])
        except FeatureInputError:
            # A response spectrum combination has no displacements; the others must be there.
            if kind != "displacements":
                raise
            continue
        kept.append(
            {
                "table": title,
                "result": found.label,
                "columns": [{"key": k, "title": t, "unit": u} for k, t, u in found.columns],
                "rows": found.rows,
            }
        )
    path = export_fem_file(
        ctx,
        export_name(values["snapshotName"], "baseline-tables", ".json"),
        format_json({"schema": "saengine.tableSnapshot/1", "tables": kept}),
    )
    notes = [f"Snapshot saved to {path}"]
    if len(kept) < len(_KINDS):
        notes.append("This combination has no joint displacements.")
    return result(
        summary={
            "tables": len(kept),
            "rowsFrozen": sum(len(k["rows"]) for k in kept),
            "snapshotPath": str(path),
        },
        tables=[
            table(
                "Tables kept",
                [("table", "Table"), ("result", "Case or combination"), ("rows", "Rows")],
                [{**k, "columns": None, "rows": len(k["rows"])} for k in kept],
            )
        ],
        notes=notes,
    )
