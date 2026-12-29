# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""The table and diagram windows read the result tables by name, with answers known by hand.

One beam B1 (6 m, two analysis pieces, 4 kN/m under D) and one column C1 (3 m):

- D: the beam is simply supported, V2 = -12 + 4x, M3 = 12x - 2x²; the column has P = -100 kN;
- EX: M3 = 30 - 10x in the beam, P = +150 kN in the column;
- the combinations 1.2D, 1.0D + 1.0EX and a response spectrum one, 1.0D ± E, with E = 5, 1, 5
  kN·m at the beam's three stations."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from saengine import features
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    fem_common,
    fem_results,
    fem_tables,
    story_results,
    table_results,
)
from saengine.fem import display, member_detail, result_tables
from saengine.structural import seismic_design

UNITS = {"P": "kN", "V2": "kN", "V3": "kN", "T": "kN·m", "M2": "kN·m", "M3": "kN·m"}
STATIONS = [("B1", 0.0), ("B1", 3.0), ("B1", 6.0), ("C1", 0.0), ("C1", 3.0)]
LABELS = {
    "case:1": ("D: Dead", "case"),
    "case:2": ("EX: Earthquake in X", "case"),
    "combination:1": ("1.2D", "combination"),
    "combination:2": ("1.0D + 1.0EX", "combination"),
    "spectrum:1": ("1.0D ± 1.0E", "spectrum"),
}
FACTORS = {"case:1": (1, 0), "case:2": (0, 1), "combination:1": (1.2, 0), "combination:2": (1, 1)}


def _forces(member: str, x: float, dead: float, quake: float) -> list[float]:
    """P V2 V3 T M2 M3 [kN, kN·m]."""
    if member == "C1":
        return [-100.0 * dead + 150.0 * quake, 0.0, 0.0, 0.0, 0.0, 0.0]
    v2 = (-12.0 + 4.0 * x) * dead + 10.0 * quake
    return [0.0, v2, 0.0, 0.0, 0.0, (12 * x - 2 * x * x) * dead + (30 - 10 * x) * quake]


def _raw(columns: list[str], rows: list[list[Any]], title: str) -> dict[str, Any]:
    return {"name": title, "title": title, "columns": columns, "rows": rows, "notes": []}


def _result_table(_out: Any, _model: Any, key: str, table: str) -> dict[str, Any]:
    if table == "members" and key == "spectrum:1":
        sides = [f"{k} [{u}] {side}" for side in ("min", "max") for k, u in UNITS.items()]
        rows = []
        for (member, x), e in zip(STATIONS, (5.0, 1.0, 5.0, 0.0, 0.0), strict=True):
            s = _forces(member, x, 1, 0)
            rows.append([member, x, *s[:5], s[5] - e, *s[:5], s[5] + e])
        return _raw(["Member", "Station [m]", *sides], rows, "Member forces")
    if table == "members":
        rows = [[m, x, *(round(v, 2) for v in _forces(m, x, *FACTORS[key]))] for m, x in STATIONS]
        titles = [f"{k} [{u}]" for k, u in UNITS.items()]
        return _raw(["Member", "Station [m]", *titles], rows, "Member forces")
    force = ["Fx [kN]", "Fy [kN]", "Fz [kN]", "Mx [kN·m]", "My [kN·m]", "Mz [kN·m]"]
    if table == "reactions" and key == "spectrum:1":
        sides = [f"{k} {side}" for side in ("min", "max") for k in force]
        row = [-5.0, 0.0, 90.0, 0.0, 0.0, 0.0, 5.0, 0.0, 110.0, 0.0, 0.0, 0.0]
        return _raw(["Support", *sides], [["A-1", *row]], "Support reactions")
    if table == "reactions":
        rows = [
            ["A-1", 4.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            ["A-2", -4.0, 0.0, -20.0, 0.0, 0.0, 0.0],
            ["Total", 0.0, 0.0, 80.0, 0.0, 0.0, 0.0],
        ]
        return _raw(["Support", *force], rows, "Support reactions")
    assert table == "displacements"
    columns = ["Point", "Ux [mm]", "Uy [mm]", "Uz [mm]", "Rx [rad]", "Ry [rad]", "Rz [rad]"]
    rows = [["A-1, Roof", 3.0, 0.0, -4.0, 0.00002, 0.0, 0.0], ["A-1, Base", *[0.0] * 6]]
    return _raw(columns, rows, "Joint displacements")


def _index(_out: Any, _model: Any) -> dict[str, Any]:
    results = []
    for key, (label, group) in LABELS.items():
        ids = ["reactions", "members"] + (["displacements"] if group != "spectrum" else [])
        tables = [{"id": i, "title": i} for i in ids]
        results.append(
            {"key": key, "label": label, "group": group, "warnings": [], "tables": tables}
        )
    tables = [{"id": "envelope", "title": "Envelope"}]
    label = "Envelope of all combinations"
    results.append(
        {"key": "envelope", "label": label, "group": "envelope", "warnings": [], "tables": tables}
    )
    return {"results": results}


def _detail(_out: Any, _model: Any, member: str) -> dict[str, Any]:
    """The beam's detail as the engine gives it: 11 stations a piece, in N and N·m."""
    assert member == "B1"
    x = np.concatenate([np.linspace(0, 3, 11), np.linspace(3, 6, 11)])
    return {
        "member": "B1",
        "section": "B300x500",
        "length": 6.0,
        "elements": ["B1", "B1#2"],
        "axes": {"x": [1.0, 0.0, 0.0]},
        "stations": x.tolist(),
        "shares": [*np.linspace(0, 1, 11), *np.linspace(0, 1, 11)],
        "results": [
            {
                "key": key,
                "label": LABELS[key][0],
                "kind": "static" if key.startswith("case") else "combination",
                "forces": [[1e3 * v for v in _forces("B1", s, *FACTORS[key])] for s in x],
                "deflection": [[0.0, -0.002 if s == 3 else 0.0, 0.0] for s in x],
            }
            for key in FACTORS
        ],
        "notes": [],
    }


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    out = tmp_path / "08 FEM" / "model.results"
    out.mkdir(parents=True)
    model = {
        "nodes": [{"id": i, "coords": [3.0 * i, 0, 0]} for i in range(3)],
        "elements": [
            {"id": 1, "name": "B1", "type": "ElasticBeamColumn", "nodes": [0, 1]},
            {"id": 2, "name": "B1#2", "type": "ElasticBeamColumn", "nodes": [1, 2]},
            {"id": 3, "name": "C1", "type": "ElasticBeamColumn", "nodes": [0, 2]},
        ],
    }
    (out.parent / "model.osmodel").write_text(json.dumps(model), encoding="utf-8")
    (out / "manifest.json").write_text('{"cases": [{"case_id": 1}]}', encoding="utf-8")
    combination = {"name": "RS", "loads": {"patterns": {"D": 1.0}}, "envelope": {"RX": 1.0}}
    monkeypatch.setattr(result_tables, "table_index", _index)
    monkeypatch.setattr(result_tables, "result_table", _result_table)
    monkeypatch.setattr(member_detail, "member_forces", _detail)
    monkeypatch.setattr(
        seismic_design, "load_summary", lambda _out: {"combinations": [combination]}
    )
    return str(tmp_path)


def run(feature: str, project: str, **values: Any) -> dict[str, Any]:
    return features.run(feature, project, values)


# ─────────────────────────────── table_results ───────────────────────────────


@pytest.mark.parametrize(
    ("title", "column"),
    [
        ("M3 [kN·m] max", ("M3max", "M3 max", "kN·m")),
        ("Fz [kN] min", ("Fzmin", "Fz min", "kN")),
        ("Station [m]", ("Station", "Station", "m")),
        ("Member", ("Member", "Member", "")),
        ("K major", ("K major", "K major", "")),
    ],
)
def test_a_column_title_gives_its_name_and_unit(title: str, column: tuple[str, ...]) -> None:
    assert table_results._column(title) == column


def test_a_result_is_chosen_by_its_name_before_a_part_of_a_label(project: str) -> None:
    found = table_results.entries(FeatureContext(project), "members")
    assert [e["key"] for e in found] == list(LABELS)
    for wanted, key in (
        ("", "combination:1"),
        ("ex", "case:2"),
        ("d", "case:1"),
        ("spectrum:1", "spectrum:1"),
        ("1.0D + 1.0EX", "combination:2"),
        ("earthquake", "case:2"),
    ):
        assert table_results.choose(found, wanted)["key"] == key
    with pytest.raises(FeatureInputError, match="No result is called 'EY'. There are: D, EX"):
        table_results.choose(found, "EY")


def test_a_missing_column_or_table_is_refused(project: str) -> None:
    ctx = FeatureContext(project)
    found = table_results.pick(ctx, "members", "D")
    assert found.rows[1]["M3"] == 18.0
    found.need("M3", "Station")
    with pytest.raises(FeatureInputError, match="has no M9; it has Member, Station, P"):
        found.need("M3", "M9")
    with pytest.raises(FeatureInputError, match="no shells table"):
        table_results.entries(ctx, "shells")


def test_without_a_run_the_windows_say_so(tmp_path: Path) -> None:
    for feature in ("results.momentDiagram", "femTables.memberForces", "femTables.csvExport"):
        assert run(feature, str(tmp_path))["problems"] == ["Run the analysis first."]


# ─────────────────────────────── the diagrams ───────────────────────────────


def test_the_moment_diagram_of_the_building_has_one_row_a_member(project: str) -> None:
    out = run("results.momentDiagram", project)
    assert out["summary"]["case"] == "Envelope of 3 design combinations"
    beam, column = out["tables"][1]["rows"]
    # 1.0D + 1.0EX: +30 at the start and -30 at the end, between them 1.2 x 18 = 21.6.
    assert (beam["member"], beam["M3min"], beam["M3max"]) == ("B1", -30.0, 30.0)
    assert beam["M3From"] == "1.0D + 1.0EX"
    assert column["M3max"] == 0.0 and column["M3At"] is None and column["M3From"] == ""


def test_the_moment_diagram_of_a_member_looks_between_the_mesh_points(project: str) -> None:
    out = run("results.momentDiagram", project, memberId="b1")
    most, least = out["tables"][0]["rows"][:2]
    # 30 + 2x - 2x²: 30.48 at x = 0.6, which the two ends of the piece (30 and 18) miss.
    assert (most["value"], most["stationM"]) == (30.48, 0.6)
    assert most["combination"] == "1.0D + 1.0EX"
    assert (least["value"], least["stationM"]) == (-30.0, 6.0)
    stations = out["tables"][1]["rows"]
    assert len(stations) == 21, "the joint between the pieces is listed once"


def test_a_load_case_has_one_value_and_a_spectrum_combination_two(project: str) -> None:
    out = run("results.momentDiagram", project, memberId="B1", caseFilter="D")
    middle = next(r for r in out["tables"][1]["rows"] if r["Station"] == 3.0)
    assert middle["M3"] == 18.0 and out["summary"]["case"] == "D: Dead"
    out = run("results.momentDiagram", project, memberId="B1", caseFilter="spectrum:1")
    row = next(r for r in out["tables"][1]["rows"] if r["Station"] == 0.9)
    # S = 12 x 0.9 - 2 x 0.81 = 9.18; E falls from 5 to 1 over 3 m: 3.8 at 0.9 m.
    assert (row["M3min"], row["M3max"]) == (5.38, 12.98)


def test_the_axial_force_keeps_its_sign(project: str) -> None:
    out = run("results.axialForce", project)["summary"]
    assert (out["maxCompressionKn"], out["maxTensionKn"]) == (-120.0, 50.0)
    assert (out["minPAt"], out["maxPAt"]) == ("C1, 0 m", "C1, 0 m")
    out = run("results.axialForce", project, caseFilter="D")["summary"]
    assert (out["maxCompressionKn"], out["maxTensionKn"]) == (-100.0, "none")


def test_the_envelope_has_the_spectrum_combinations(project: str) -> None:
    out = run("results.envelopeView", project)
    names = [r["combination"] for r in out["tables"][2]["rows"]]
    assert names == ["1.2D", "1.0D + 1.0EX", "1.0D ± 1.0E"]
    rows = fem_results.forces(FeatureContext(project)).rows
    # At the beam's start: 0, +30 and 0 ± 5.
    assert (rows[0]["M3min"], rows[0]["M3minFrom"]) == (-5.0, "1.0D ± 1.0E")
    assert (rows[0]["M3max"], rows[0]["M3maxFrom"]) == (30.0, "1.0D + 1.0EX")


def test_a_probe_reads_one_position_under_every_result(project: str) -> None:
    out = run("results.probeResults", project, memberId="B1", stationM="3")
    rows = {r["case"]: (r["M3min"], r["M3max"]) for r in out["tables"][0]["rows"]}
    assert rows["1.2D"] == (21.6, 21.6) and rows["1.0D ± 1.0E"] == (17.0, 19.0)
    out = run("results.probeResults", project, memberId="B1", caseFilter="D")
    assert out["summary"]["maxDeflectionMm"] == 2.0
    for values, problem in (
        ({}, "Select a beam or column"),
        ({"memberId": "B9"}, "no beam, column or brace called 'B9'. There are: B1, C1"),
        ({"memberId": "B1", "stationM": "7"}, "from 0 to 6 m"),
        ({"memberId": "B1", "stationM": "mid"}, "not a number"),
    ):
        assert problem in run("results.probeResults", project, **values)["problems"][0]


def test_a_deformed_scale_and_animation_use_the_joint_that_moves_most(project: str) -> None:
    out = run("results.deformedScale", project, caseFilter="1.2D", targetMaxVisualM=1.0)["summary"]
    # 3 and -4 mm: 5 mm, shown as 1000 mm.
    assert (out["peakDispMm"], out["recommendedScaleFactor"]) == (5.0, 200.0)
    assert out["peakAt"] == "A-1, Roof"


def test_shell_stresses_of_both_faces(project: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = {
        "nodes": [{"id": i, "coords": c} for i, c in enumerate(([0, 0, 3], [2, 0, 3], [2, 2, 3]))],
        "elements": [
            {"id": 7, "name": "S1#2", "type": "Shell", "nodes": [0, 1, 2], "section_id": 1}
        ],
        "sections": [{"id": 1, "h": 0.2}],
    }
    path = Path(project) / "08 FEM" / "model.osmodel"
    assert "no wall or slab elements" in run("results.stressContours", project)["problems"][0]
    path.write_text(json.dumps(model), encoding="utf-8")
    shell = {"id": 7, "name": "S1#2", "nodes": [0, 1, 2], "forces": [2e5, 0, 0, 1e4, 0, 0, 0, 0]}
    monkeypatch.setattr(
        display,
        "result_list",
        lambda *_: {"results": [{"key": "case:1", "label": "D: Dead", "kind": "static"}]},
    )
    monkeypatch.setattr(display, "result_view", lambda *_: {"label": "D: Dead", "shells": [shell]})
    row = run("results.shellStresses", project, memberId="S1")["tables"][1]["rows"][0]
    # N/t = 200/0.2 = 1 MPa; 6M/t² = 60/0.04 = 1.5 MPa: +2.5 and -0.5 MPa.
    assert (row["s11"], row["tension"], row["compression"]) == (2.5, 2.5, -0.5)
    row = run("results.plateMoments", project)["tables"][1]["rows"][0]
    assert (row["member"], row["M11"], row["Mp1"], row["Mp2"]) == ("S1", 10.0, 10.0, 0.0)


# ─────────────────────────────── the tables ───────────────────────────────


def test_totals_do_not_count_the_total_row(project: str) -> None:
    out = run("femTables.columnTotals", project)
    fz = next(r for r in out["tables"][0]["rows"] if r["column"] == "Fz")
    assert (fz["sum"], fz["max"], fz["min"], fz["mean"]) == (80.0, 100.0, -20.0, 40.0)
    out = run("femTables.columnTotals", project, caseFilter="spectrum:1")
    assert all(r["sum"] is None for r in out["tables"][0]["rows"])


def test_the_reactions_name_the_uplift(project: str) -> None:
    out = run("femTables.reactionTable", project)
    assert out["summary"]["case"] == "1.2D" and out["summary"]["totalFzKn"] == 80.0
    assert "In tension (uplift): A-2." in out["notes"]
    out = run("femTables.reactionTable", project, caseFilter="spectrum:1")
    assert (out["summary"]["leastFzKn"], out["summary"]["largestFzKn"]) == (90.0, 110.0)
    assert "totalFzKn" not in out["summary"]


def test_a_small_rotation_is_not_rounded_away(project: str) -> None:
    out = run("femTables.nodeResults", project, pointFilter="roof")
    assert [r["Rx"] for r in out["tables"][0]["rows"]] == [0.02]
    assert "Rx [mrad]" in [c["title"] for c in out["tables"][0]["columns"]]


def test_filter_sort_and_extremes_read_the_force_by_name(project: str) -> None:
    out = run("femTables.filterResults", project, columnKey="P", minAbsValue=60.0)
    assert {r["Member"] for r in out["tables"][0]["rows"]} == {"C1"}
    out = run("femTables.filterResults", project, columnKey="P", minAbsValue=1e4)
    assert out["tables"][0]["rows"] == []
    assert "The largest P is -120 kN, in C1." in out["notes"][0]
    out = run("femTables.sortResults", project, columnKey="V2", caseFilter="D")
    assert [abs(r["V2"]) for r in out["tables"][0]["rows"]] == [12.0, 12.0, 0.0, 0.0, 0.0]
    out = run("femTables.maxMinRows", project, columnKey="P")["summary"]
    assert (out["maxValue"], out["minValue"]) == (50.0, -120.0)
    out = run("femTables.maxMinRows", project, columnKey="M9")
    assert "There is no force 'M9'" in out["problems"][0]


def test_a_ratio_needs_a_capacity(project: str) -> None:
    assert "Enter the capacity" in run("femTables.rowFormulas", project)["problems"][0]
    out = run("femTables.rowFormulas", project, capacityKnm=20.0)["summary"]
    assert (out["maxComputedRatio"], out["membersOver"]) == (1.5, 1)


def test_the_pivot_has_every_combination(project: str) -> None:
    beam = run("femTables.pivotTable", project)["tables"][0]["rows"][0]
    assert (beam["combination:1"], beam["combination:2"], beam["spectrum:1"]) == (21.6, 30.0, 19.0)
    assert (beam["largest"], beam["from"]) == (30.0, "1.0D + 1.0EX")


def test_exports_hold_every_row(project: str) -> None:
    out = run("femTables.csvExport", project, filename="../../beams")
    path = Path(out["summary"]["csvPath"])
    assert path == Path(project) / "08 FEM" / "exports" / "beams.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5 and rows[0]["M3 max [kN·m]"] == "30.0"
    assert rows[0]["M3 max from"] == "1.0D + 1.0EX"

    out = run("femTables.excelRoundTrip", project, scope="all")
    assert out["problems"] == []
    # Reactions 4 x 3 + 1, displacements 4 x 2, forces 5 x 5 and the envelope's 5 rows.
    assert out["summary"]["rowsWritten"] == out["summary"]["rowsReadBack"] == 51

    out = run("femTables.accessDatabase", project, scope="all")
    connection = sqlite3.connect(out["summary"]["dbPath"])
    try:
        counts = {
            name: connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in ("member_forces", "member_forces_range", "reactions", "displacements")
        }
        top = connection.execute("SELECT MAX(M3_kNm) FROM member_forces").fetchone()[0]
    finally:
        connection.close()
    assert counts == {
        "member_forces": 20,
        "member_forces_range": 10,
        "reactions": 12,
        "displacements": 8,
    }
    assert top == 30.0

    out = run("femTables.tableSnapshot", project)
    kept = json.loads(Path(out["summary"]["snapshotPath"]).read_text(encoding="utf-8"))
    assert [len(t["rows"]) for t in kept["tables"]] == [5, 3, 2]


def test_a_window_says_when_the_model_changed_after_the_run(project: str) -> None:
    windows = {"femTables.memberForces": {}, "results.momentDiagram": {"memberId": "B1"}}
    for window, values in windows.items():
        assert run(window, project, **values)["problems"] == []
    # Without the run's own stamps the model's file time tells.
    fem = Path(project) / "08 FEM"
    later = (fem / "model.results" / "manifest.json").stat().st_mtime + 60
    os.utime(fem / "model.osmodel", (later, later))
    for window, values in windows.items():
        out = run(window, project, **values)
        assert out["problems"] == [fem_common.STALE] and out["summary"], window


@pytest.mark.parametrize(
    ("words", "point", "held"),
    [
        ("Level 1", "A-1, Level 1", True),
        ("level 1", "A-1, Level 10", False),
        ("A-1", "A-10, Roof", False),
        ("A-1", "AA-1, Roof", False),
        ("B-3", "B-3, Level 2 (diaphragm)", True),
        ("Lev", "B-3, Level 2", True),
        ("", "B-3, Level 2", True),
    ],
)
def test_a_level_is_not_found_in_a_longer_number(words: str, point: str, held: bool) -> None:
    assert fem_tables._holds(point, words) is held


def test_two_projects_read_at_once_keep_their_own_members(
    project: str, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app answers several windows at once: a window of another project in the middle of
    this one's reading must not give it that project's members."""
    other = tmp_path_factory.mktemp("other") / "p"
    shutil.copytree(project, other)
    ctx, inside = FeatureContext(project), []

    def read(out: Any, model: Any, key: str, table: str) -> dict[str, Any]:
        raw = _result_table(out, model, key, table)
        if str(other) in str(out):
            return {**raw, "rows": [["Z9", *r[1:]] for r in raw["rows"]]}
        if key == "spectrum:1" and not inside:
            inside.append(True)
            assert fem_results.forces(FeatureContext(str(other))).rows[0]["Member"] == "Z9"
        return raw

    monkeypatch.setattr(result_tables, "result_table", read)
    rows = fem_results.forces(ctx).rows
    assert inside and [r["Member"] for r in rows] == [m for m, _ in STATIONS]


def test_the_cut_names_what_it_leaves_out(project: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # 100 kN at 6 m and 50 kN at 3 m: between them 100 kN, and 100 x (6 - 4) kN·m at 4 m.
    levels = [
        {"name": "Base", "z": 0.0},
        {"name": "L1", "z": 3.0, "shearXKn": 150.0, "momentXKnM": 300.0},
        {"name": "L2", "z": 6.0, "shearXKn": 100.0, "momentXKnM": 0.0},
    ]
    view = {"cases": [{"label": "EX", "levels": levels}], "combinations": []}
    monkeypatch.setattr(story_results, "view", lambda *_: view)
    out = run("results.cutSectionResults", project, cutElevationM=4.0)
    row = out["tables"][0]["rows"][0]
    assert (row["vxKn"], row["mxKnM"], out["summary"]["storey"]) == (100.0, 200.0, "L1 to L2")
    assert "Response spectrum design combinations (1) have no storey forces" in out["notes"][-1]


def test_a_new_run_is_read_again(project: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run("results.momentDiagram", project)["summary"]["maxM3Knm"] == 30.0

    def doubled(*args: Any) -> dict[str, Any]:
        raw = _result_table(*args)
        return {**raw, "rows": [[*r[:-1], 2 * r[-1]] for r in raw["rows"]]}

    monkeypatch.setattr(result_tables, "result_table", doubled)
    manifest = Path(project) / "08 FEM" / "model.results" / "manifest.json"
    manifest.write_text('{"cases": [{"case_id": 1}, {"case_id": 2}]}', encoding="utf-8")
    assert run("results.momentDiagram", project)["summary"]["maxM3Knm"] == 60.0
