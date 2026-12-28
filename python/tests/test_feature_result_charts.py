# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""The chart, envelope, time series and dynamics windows against small results worked by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest

from saengine import features
from saengine.features import (
    design_results,
    fem_charts_envelopes,
    fem_charts_time_series,
    fem_dynamics,
)
from saengine.features.fem_charts import round_step
from saengine.features.fem_charts_envelopes import matching
from saengine.fem import member_detail, result_tables, story_response

FORCES = ("P [kN]", "V2 [kN]", "V3 [kN]", "T [kN·m]", "M2 [kN·m]", "M3 [kN·m]")
STATIONS = [("B1", 0.0), ("B1", 2.0), ("B1", 4.0), ("C1", 0.0), ("C1", 3.0)]
#: Axial force and M3 of each result at STATIONS; the spectrum has a least and a greatest value.
RESULTS: dict[str, tuple[str, str, Any, Any]] = {
    "case:1": ("D: Dead", "case", [0, 0, 0, -100, -90], [-10, 12, -8, 0, 0]),
    "case:2": ("L: Live", "case", [0, 0, 0, -50, -50], [-6, 9, -5, 0, 0]),
    "case:3": ("EX: Earthquake in X", "case", [0, 0, 0, 5, 5], [30, 0, -30, 40, -20]),
    "combination:1": (
        "1.2D + 1.6L",
        "combination",
        [0, 0, 0, -200, -188],
        [-21.6, 28.8, -17.6, 0, 0],
    ),
    "combination:2": (
        "0.9D - 1.0EX",
        "combination",
        [0, 0, 0, -95, -86],
        [-39, 10.8, 22.8, -40, 20],
    ),
    "spectrum:1": (
        "1.2D ± E",
        "spectrum",
        ([0, 0, 0, -150, -140], [0, 0, 0, -70, -60]),
        ([-45, 5, -40, -50, -30], [25, 15, 20, 50, 30]),
    ),
}


def _members(key: str) -> dict[str, Any]:
    _, group, p, m3 = RESULTS[key]
    sides = [("", p, m3)]
    if group == "spectrum":
        sides = [(" min", p[0], m3[0]), (" max", p[1], m3[1])]
    rows = []
    for i, (member, station) in enumerate(STATIONS):
        row: list[Any] = [member, station]
        for _, axial, moment in sides:
            row += [float(axial[i]), 0.0, 0.0, 0.0, 0.0, float(moment[i])]
        rows.append(row)
    columns = ["Member", "Station [m]", *(f"{f}{side}" for side, _, _ in sides for f in FORCES)]
    return {"title": "Member forces", "columns": columns, "rows": rows, "notes": []}


def _joints() -> dict[str, Any]:
    columns = ["Point", "Ux [mm]", "Uy [mm]", "Uz [mm]", "Rx [rad]", "Ry [rad]", "Rz [rad]"]
    rows = [["A-1, Roof", 1.0, 0.0, -2.5, 0, 0, 0], ["B-1, Roof", -3.0, 0.5, -1.0, 0, 0, 0]]
    return {"title": "Displacements", "columns": columns, "rows": rows, "notes": []}


def _storeys(disp: float, drift: float, shear: float | None, axis: str = "X") -> list[Any]:
    blank = dict.fromkeys(
        [f"{k}{a}" for k in ("disp", "drift", "force", "shear", "overturning") for a in "XY"]
    )
    at = {f"disp{a}": 0.0 for a in "XY"}
    return [
        {**blank, "name": "Base", "z": 0.0, **at},
        {
            **blank,
            "name": "Roof",
            "z": 3.0,
            "height": 3.0,
            **at,
            f"disp{axis}": disp,
            f"drift{axis}": drift,
            f"shear{axis}": shear,
        },
    ]


def _response() -> dict[str, Any]:
    def case(label: str, kind: str, storeys: list[Any], fx: float | None) -> dict[str, Any]:
        reaction = None if fx is None else [fx, 0.0, 9e4, 0.0, 0.0, 0.0]
        return {"label": label, "kind": kind, "storeys": storeys, "baseReaction": reaction}

    return {
        "results": [
            case("D: Dead", "static", _storeys(0.0, 0.0, 0.0), 0.0),
            case("EX: Earthquake in X", "static", _storeys(0.006, 0.002, 5e3), -5e3),
            case("EY: Earthquake in Y", "static", _storeys(-0.009, 0.003, 4e3, "Y"), 0.0),
            case("WX: Wind in X", "static", _storeys(0.012, 0.0035, 8e3), -8e3),
            case("RX: Response spectrum X", "spectrum", _storeys(0.004, 0.001, 4.5e3), None),
            case("1.2D + 1.0EX", "combination", _storeys(0.0065, 0.002, 5e3), -5e3),
            case("0.9D - 1.0EX", "combination", _storeys(-0.0055, 0.002, 5e3), 5e3),
            case("D + 0.7WX", "service", _storeys(0.5, 0.1, 5e3), None),
        ],
        "modal": {
            "required": 0.9,
            "modes": [
                {"number": 1, "period": 0.5, "uX": 0.80, "uY": 0.0},
                {"number": 2, "period": 0.4, "uX": 0.0, "uY": 0.70},
                {"number": 3, "period": 0.1, "uX": 0.15, "uY": 0.0},
            ],
        },
        "driftLimit": {"ratio": 0.02, "cd": 5.0, "importance": 1.0},
        "spectrum": None,
        "pushover": [],
        "histories": [
            {"key": "case:9", "label": "TH: Rec", "node": 7, "time": [], "displacement": []}
        ],
    }


TIMES = np.array([0.5, 1.0, 1.5, 2.0])


class _Shaken:
    """Node 7 starts 1 mm off, under the dead loads, and moves 3 mm back in X from there."""

    def time(self) -> np.ndarray:
        return TIMES

    def _of(self, x: list[float]) -> np.ndarray:
        return np.column_stack([x, *[[0.0] * 4] * 5])

    def node_disp_history(self, node: int) -> np.ndarray:
        return self._of([1e-3, 2e-3, -2e-3, 1e-3])

    def node_vel_history(self, node: int) -> np.ndarray:
        return self._of([0.0, 0.01, -0.02, 0.0])

    def node_accel_history(self, node: int) -> np.ndarray:
        return self._of([0.1, -0.3, 0.2, 0.0])


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    results = tmp_path / "08 FEM/model.results"
    results.mkdir(parents=True)
    manifest = {
        "cases": [{"case_id": 9, "case_name": "TH: Rec", "result_type": "TransientResults"}]
    }
    (tmp_path / "08 FEM/model.osmodel").write_text("{}", encoding="utf-8")
    (results / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    index = [
        {"key": k, "label": v[0], "group": v[1], "tables": [{"id": "members"}]}
        for k, v in RESULTS.items()
    ]
    index[3]["tables"].append({"id": "displacements"})
    index.append(
        {"key": "case:9", "label": "TH: Rec", "group": "case", "tables": [{"id": "history:0"}]}
    )
    peaks = {
        "title": "Peaks",
        "columns": ["Node", "|ux| max", "|uy| max", "|uz| max", "At time (s)"],
        "rows": [["3", 0.0, 0.0, 0.0, 0.5], ["7", 0.003, 0.0, 0.0001, 1.5]],
        "notes": [],
    }

    def read(_out: Any, _model: Any, key: str, table_id: str) -> dict[str, Any]:
        if table_id == "members":
            return _members(key)
        return peaks if table_id == "history:0" else _joints()

    monkeypatch.setattr(result_tables, "table_index", lambda *_: {"results": index})
    monkeypatch.setattr(result_tables, "result_table", read)
    monkeypatch.setattr(story_response, "story_response", lambda *_: _response())
    monkeypatch.setattr("saengine.structural.results.load_cached", lambda *_: _Shaken())
    for module in (fem_charts_time_series, fem_dynamics):
        monkeypatch.setattr(module, "point_name", lambda _ctx, node: f"node {node}")
    ground = np.column_stack([[0.4, 0.8, -0.2, 0.0], [0.0] * 4, [0.0] * 4])
    monkeypatch.setattr(fem_charts_time_series, "ground_acceleration", lambda *_: ground)
    return tmp_path


def run(feature_id: str, root: Path | None, **values: Any) -> dict[str, Any]:
    found = features.run(feature_id, root, values)
    assert found["problems"] == []
    return found


def rows_of(found: dict[str, Any], table: int = 0, key: str = "member") -> dict[Any, Any]:
    return {r[key]: r for r in found["tables"][table]["rows"]}


# ─────────────────────────────── envelopes ───────────────────────────────


def test_envelope_names_the_result_and_station_of_both_ends(project: Path) -> None:
    found = run("femChartsEnvelopes.createEnvelope", project)
    beam = rows_of(found)["B1"]
    assert (beam["minVal"], beam["minStation"], beam["minCase"]) == (-45.0, 0.0, "1.2D ± E")
    assert (beam["maxVal"], beam["maxStation"], beam["maxCase"]) == (28.8, 2.0, "1.2D + 1.6L")
    assert found["summary"]["casesIncluded"] == 3
    assert found["summary"]["governingMember"] == "C1"
    cases = rows_of(run("femChartsEnvelopes.createEnvelope", project, source="cases"))["B1"]
    assert (cases["minVal"], cases["maxVal"], cases["maxCase"]) == (
        -30.0,
        30.0,
        "EX: Earthquake in X",
    )


def test_linear_add_adds_at_the_same_station(project: Path) -> None:
    beam = rows_of(run("femChartsEnvelopes.linearAdd", project))["B1"]  # 1.2 D + 1.6 L
    assert (beam["minVal"], beam["minStation"]) == (-21.6, 0.0)
    assert (beam["maxVal"], beam["maxStation"]) == (28.8, 2.0)
    assert (beam["minA"], beam["minB"]) == (-12.0, -9.6)
    # D - EX: -10 - 30, 12 - 0, -8 + 30.
    beam = rows_of(
        run("femChartsEnvelopes.linearAdd", project, caseB="EX", factorA=1.0, factorB=-1.0)
    )["B1"]
    assert (beam["minVal"], beam["maxVal"], beam["maxStation"]) == (-40.0, 22.0, 4.0)


def test_a_negative_factor_swaps_the_ends_of_a_range(project: Path) -> None:
    # D - E with E from -45 to 25 at the start: -10 - 25 and -10 + 45.
    values = {"caseB": "1.2D ± E", "factorA": 1.0, "factorB": -1.0}
    beam = rows_of(run("femChartsEnvelopes.linearAdd", project, **values))["B1"]
    assert (beam["minVal"], beam["maxVal"]) == (-35.0, 35.0)
    # The envelope at the start is -45 to 25, in the middle 5 to 28.8.
    values["caseB"] = "envelope"
    assert rows_of(run("femChartsEnvelopes.linearAdd", project, **values))["B1"]["maxVal"] == 35.0
    scaled = rows_of(run("femChartsEnvelopes.scaleFactor", project, scale=-2.0))["B1"]
    assert (scaled["scaledMin"], scaled["scaledMax"]) == (-57.6, 90.0)


def test_srss_combines_the_same_section(project: Path) -> None:
    found = run("femChartsEnvelopes.srssCombine", project, cases="D, EX", memberFilter="B1")
    assert found["summary"]["governingValue"] == pytest.approx(31.6228)  # √(10² + 30²)
    assert found["summary"]["atStationM"] == 0.0
    assert features.run("femChartsEnvelopes.srssCombine", project, {"cases": "EX"})["problems"]


def test_compare_difference_and_governing(project: Path) -> None:
    beam = rows_of(run("femChartsEnvelopes.compareEnvelopes", project, componentB="P"))["B1"]
    assert (beam["aVal"], beam["aCase"], beam["bVal"], beam["bCase"]) == (
        -45.0,
        "1.2D ± E",
        0,
        None,
    )
    wide = rows_of(run("femChartsEnvelopes.envelopeDifference", project))["B1"]
    assert (wide["range"], wide["station"], wide["reverses"]) == (70.0, 0.0, True)
    axial = run("femChartsEnvelopes.governingCase", project, component="P")
    assert rows_of(axial)["C1"]["governingCase"] == "1.2D + 1.6L"
    assert rows_of(axial)["B1"]["governingCase"] is None, "no result governs a zero"
    jump = run("femChartsEnvelopes.jumpToCase", project, memberId="B1")
    assert jump["summary"]["governingCase"] == "1.2D ± E"
    assert [r["maxVal"] for r in jump["tables"][0]["rows"]] == [25.0, 22.8, 28.8]


def test_statistics_over_the_results(project: Path) -> None:
    half = rows_of(run("femChartsEnvelopes.percentileEnvelope", project, percentile=50.0))["B1"]
    assert (half["percentileVal"], half["maxVal"]) == (39.0, 45.0)  # of 28.8, 39 and 45
    spread = rows_of(run("femChartsEnvelopes.standardDeviation", project))["B1"]
    assert spread["mean"] == pytest.approx(-20.15)  # -21.6, -39, and the range -45 to 25
    mean = rows_of(run("femChartsEnvelopes.meanResponse", project))["B1"]
    assert (mean["meanAbs"], mean["governing"]) == (pytest.approx(32.65), -45.0)


def test_adding_a_case_shows_what_it_changes(project: Path) -> None:
    found = run("femChartsEnvelopes.addCases", project, caseFilter="EX")
    changed = rows_of(found, 1)
    assert list(changed) == ["B1"]
    assert (changed["B1"]["maxBefore"], changed["B1"]["maxAfter"]) == (28.8, 30.0)
    assert changed["B1"]["minBefore"] == changed["B1"]["minAfter"] == -45.0


def test_filters_refuse_what_is_not_there(project: Path) -> None:
    for values in ({"memberId": "B9"}, {"memberId": "B"}):
        found = features.run("femChartsEnvelopes.filterComponents", project, values)
        assert found["problems"] == [f"The results have no member '{values['memberId']}'."]
    few = run("femChartsEnvelopes.thresholdFilter", project, minMagnitude=46.0)
    assert list(rows_of(few)) == ["C1"]
    group = run("femChartsEnvelopes.memberSelector", project, prefix="C")
    assert rows_of(group, 0, "force")["P"]["minVal"] == -200.0


def test_storey_envelope_leaves_the_service_combinations_out(project: Path) -> None:
    roof = run("femChartsEnvelopes.envelopePlot", project)["tables"][0]["rows"][-1]
    assert (roof["minUxMm"], roof["minUxCase"]) == (-5.5, "0.9D - 1.0EX")
    assert (roof["maxUxMm"], roof["maxUxCase"]) == (6.5, "1.2D + 1.0EX")
    cases = run("femChartsEnvelopes.envelopePlot", project, source="cases")
    roof = cases["tables"][0]["rows"][-1]
    assert (roof["minUxMm"], roof["maxUxMm"]) == (-4.0, 12.0), "a spectrum acts both ways"
    assert run("femChartsEnvelopes.nodeFilter", project, minElevM=1.0)["summary"]["levels"] == 1


# ─────────────────────────────── charts ───────────────────────────────


def test_force_chart_of_a_member(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = run("femCharts.forceCharts", project)
    assert found["summary"]["member"] == "C1", "blank: the member with the largest M3"
    row = run("femCharts.forceCharts", project, memberId="B1")["tables"][0]["rows"][0]
    assert (row["M3min"], row["M3max"]) == (-45.0, 25.0)
    row = run("femCharts.forceCharts", project, memberId="B1", caseFilter="1.2D ± E")
    assert row["tables"][0]["rows"][1]["M3max"] == 15.0
    forces = [[-1e3, 2e3, 0.0, 0.0, 0.0, -1e4], [-1e3, 0.0, 0.0, 0.0, 0.0, 9e4]]
    one = {"key": "case:1", "label": "D: Dead", "kind": "static", "forces": forces}
    one |= {"deflection": [[0, 0, 0], [0, -2e-3, 0]], "displacement": [[0, 0, 0], [0, 0, -3e-3]]}
    detail = {"stations": [0.0, 2.0], "length": 4.0, "results": [one]}
    monkeypatch.setattr(member_detail, "member_forces", lambda *_: detail)
    found = run("femCharts.forceCharts", project, memberId="B1", caseFilter="D")
    # Of the result table (12 at 2 m): the fine diagram runs on through the joint's rigid zone.
    assert (found["summary"]["largestM3KnM"], found["summary"]["atStationM"]) == (12.0, 2.0)
    assert [r["M3"] for r in found["tables"][0]["rows"]] == [-10.0, 12.0, -8.0]
    bent = run("femCharts.deflectionChart", project, memberId="b1", caseFilter="D")["summary"]
    assert (bent["largestDeflectionMm"], bent["direction"], bent["atStationM"]) == (-2.0, "u2", 2.0)


def test_force_chart_picks_the_member_of_the_case_named(project: Path) -> None:
    # C1 governs the envelope but has no moment under D: B1 has.
    assert run("femCharts.forceCharts", project, caseFilter="D")["summary"]["member"] == "B1"
    assert run("femCharts.forceCharts", project, memberId="c1")["summary"]["member"] == "C1"
    assert features.run("femCharts.forceCharts", project, {"memberId": "C"})["problems"] == [
        "The results have no member 'C'."
    ]
    # -50 and 50 at the same station: every window shows the same side.
    peak = run("femCharts.forceCharts", project)["summary"]["largestM3KnM"]
    assert peak == run("femChartsEnvelopes.createEnvelope", project)["summary"]["governingValue"]


def test_a_member_filter_drops_no_part_and_takes_no_longer_number() -> None:
    names = ["C-B1-L1", "C-B10-L1", "C-B2-L1", "B-B1-C1-L1"]
    assert matching(names, "c-b1") == ["C-B1-L1"], "not C-B10"
    assert matching(names, "C-B2-L1, B") == ["C-B2-L1", "B-B1-C1-L1"], "an id and a start"
    assert matching(names, "C") == names[:3]
    assert matching(names, " ") == names
    with pytest.raises(features.FeatureInputError, match="'X9'"):
        matching(names, "C-B2-L1, X9")


def test_the_envelope_says_what_the_design_adds(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "forms itself" not in run("femChartsEnvelopes.createEnvelope", project)["notes"][0]
    index = result_tables.table_index(project, project)["results"]
    arranged = {**index[0], "key": "case:1", "label": "LP1: Live load on alternate bays"}
    monkeypatch.setattr(result_tables, "table_index", lambda *_: {"results": [*index, arranged]})
    fem_charts_envelopes._kept.clear()
    for name in ("femChartsEnvelopes.createEnvelope", "femCharts.forceCharts"):
        assert any("live load on some of the bays" in n for n in run(name, project)["notes"])
    cases = run("femChartsEnvelopes.createEnvelope", project, source="cases")
    assert "forms itself" not in cases["notes"][0]


def test_deflection_chart_names_the_point(project: Path) -> None:
    found = run("femCharts.deflectionChart", project)["summary"]
    assert (found["case"], found["largestUxMm"]) == ("1.2D + 1.6L", -3.0)
    assert (found["largestUzMm"], found["largestUzAt"]) == (-2.5, "A-1, Roof")


def test_histogram_counts_members_and_scatter_keeps_pairs(project: Path) -> None:
    found = run("femCharts.histogramChart", project, bins=5)
    assert [r["count"] for r in found["tables"][0]["rows"]] == [0, 0, 0, 0, 2]  # 45 and 50 of 50
    found = run("femCharts.scatterPlot", project, memberFilter="C1")
    pairs = {(r["axialKn"], r["momentKnm"]) for r in found["tables"][0]["rows"]}
    assert pairs == {(-150, -50), (-150, 50), (-70, -50), (-70, 50), (-200, 0)}
    beams = run("femCharts.scatterPlot", project, memberFilter="B1")["summary"]
    assert beams["correlation"] is None, "no axial force: no correlation, not a zero one"


def test_story_drift_limits_the_seismic_cases_only(project: Path) -> None:
    found = run("femCharts.storyDriftChart", project)
    rows = rows_of(found, 0, "case")
    assert rows["WX: Wind in X"]["limit"] is None
    assert rows["EY: Earthquake in Y"]["ratio"] == 0.75  # 0.003 of 0.02 / 5
    assert found["summary"]["governingCase"] == "WX: Wind in X"
    assert "D: Dead" not in rows
    called = run("femCharts.annotateChart", project, limitValue=0.0025)["tables"][0]["rows"]
    assert [r["case"] for r in called] == ["WX: Wind in X", "EY: Earthquake in Y"]
    assert run("femCharts.annotateChart", project)["summary"]["annotationsGenerated"] == 0


def test_cases_are_compared_in_the_same_direction(project: Path) -> None:
    roof = run("femCharts.compareCases", project)["tables"][0]["rows"][-1]
    assert (roof["aX"], roof["bX"], roof["aY"], roof["bY"]) == (6.0, 0.0, 0.0, -9.0)
    base = run("femCharts.compareCases", project, quantity="drift")["tables"][0]["rows"][0]
    assert base["aX"] is None, "the base has no drift; that is not zero"


def test_exports_hold_the_curves(project: Path) -> None:
    found = run("femCharts.exportChart", project, caseCode="EY")
    assert (found["summary"]["largestMm"], found["summary"]["largestAt"]) == (-9.0, "Uy, Roof")
    run("femCharts.copyToReport", project, caption="Drift < limit & more")
    for name in ("chart-export.svg", "report-chart-figure.svg"):
        drawing = ElementTree.parse(project / "08 FEM/exports" / name)
        assert len(drawing.findall("{http://www.w3.org/2000/svg}polyline")) in (2, 4)
    data = run("femCharts.chartData", project, caseFilter="EX")["tables"][0]["rows"]
    assert data[0]["shearXKn"] is None
    assert data[1]["shearXKn"] == 5.0
    template = run("femCharts.chartTemplates", project)
    assert template["summary"]["matchingCases"] == 4


def test_utilisation_names_the_check(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    check = {"name": "Flexure", "combination": "1.2D + 1.6L"}
    member = {"kind": "beam", "ok": True, "governingCheck": check}
    checked = [{"member": "B1", "utilisation": 0.4, **member}]
    checked.append({"member": "B2", "utilisation": 0.8, **member})
    monkeypatch.setattr(design_results, "members", lambda _ctx: checked)
    found = run("femCharts.utilisationChart", project)["summary"]
    assert (found["governingMember"], found["governingCheck"]) == ("B2", "Flexure")
    assert features.run("femCharts.utilisationChart", project, {"memberFilter": "Z"})["problems"]


def test_gridlines_are_round() -> None:
    assert [round_step(s, 5) for s in (38.2, 0.9, 10.0, 26.0)] == [10, 0.2, 2, 10]


# ─────────────────────────────── time histories ───────────────────────────────


def test_history_is_from_the_position_under_the_dead_loads(project: Path) -> None:
    found = run("femCharts.timeSeriesChart", project)
    assert [r["value"] for r in found["tables"][0]["rows"]] == [0.0, 1.0, -3.0, 0.0]
    summary = found["summary"]
    assert (summary["peakAbs"], summary["tPeakS"], summary["unit"]) == (3.0, 1.5, "mm")
    # Absolute: the ground's added.
    found = run("femCharts.timeSeriesChart", project, quantity="accel")
    assert [r["value"] for r in found["tables"][0]["rows"]] == [0.5, 0.5, 0.0, 0.0]
    peaks = run("femDynamics.timeHistoryPlots", project)["summary"]
    assert (peaks["peakMm"], peaks["atPoint"], peaks["atTimeS"]) == (3.0, "node 7", 1.5)


def test_the_peak_time_is_of_the_direction_named(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X peaks at 1.0 s, X and Y together at 1.5 s: the peak of X has its own time."""

    class Paired(_Shaken):
        def node_disp_history(self, node: int) -> np.ndarray:
            y = [0.0, 0.0, 2.9e-3, 0.0]
            return np.column_stack([[0.0, 3e-3, 2e-3, 0.0], y, *[[0.0] * 4] * 4])

    monkeypatch.setattr("saengine.structural.results.load_cached", lambda *_: Paired())
    peaks = run("femDynamics.timeHistoryPlots", project)["summary"]
    assert (peaks["direction"], peaks["peakMm"], peaks["atTimeS"]) == ("X", 3.0, 1.0)


def test_the_spectrum_of_a_run_starts_at_rest(project: Path) -> None:
    # The run keeps no step at time 0: the typed values with that zero give the same spectrum.
    values = [v / 9.80665 for v in (0.4, 0.8, -0.2, 0.0)]
    typed = ", ".join(repr(v) for v in [0.0, *values])
    own = run("femChartsTimeSeries.responseSpectrum", project)["tables"][0]["rows"]
    same = run("femChartsTimeSeries.responseSpectrum", project, series=typed, dtS=0.5)
    assert [r["saG"] for r in own] == [r["saG"] for r in same["tables"][0]["rows"]]


def test_typed_values_win_over_the_run_and_nothing_is_invented(project: Path) -> None:
    peak = run("femChartsTimeSeries.timePeakSummary", project, series="0, 5, -7", dtS=0.1)
    assert (peak["summary"]["minNeg"], peak["summary"]["tMinNegS"]) == (-7.0, 0.2)
    peak = run("femChartsTimeSeries.timePeakSummary", project)
    assert (peak["summary"]["minNeg"], peak["summary"]["tMinNegS"]) == (-3.0, 1.5)
    for name in ("timeWindow", "fftSpectrum", "transferFunction", "responseSpectrum"):
        found = features.run(f"femChartsTimeSeries.{name}", None, {})
        assert found["problems"], name
        assert not found["tables"], name


def test_the_last_bin_of_a_spectrum_is_not_doubled() -> None:
    # +1, -1, ... is the highest frequency of its samples, with amplitude 1 and mean square 1.
    series = ", ".join(["1", "-1"] * 8)
    found = run("femChartsTimeSeries.fftSpectrum", None, series=series, dtS=0.1)["summary"]
    assert (found["dominantFreqHz"], found["peakAmplitude"]) == (5.0, 1.0)
    found = run("femChartsTimeSeries.powerSpectrum", None, series=series, dtS=0.1)["summary"]
    assert found["rms"] == pytest.approx(1.0)


def test_cursor_and_silent_input_are_refused() -> None:
    late = {"series": "0, 1, 2", "dtS": 0.1, "cursorTimeS": 0.5}
    assert features.run("femChartsTimeSeries.cursorRead", None, late)["problems"]
    still = {"inputSeries": "0, 0, 0, 0", "outputSeries": "0, 1, 0, 1"}
    assert features.run("femChartsTimeSeries.transferFunction", None, still)["problems"]


# ─────────────────────────────── dynamics ───────────────────────────────


def test_floor_shape_tells_a_sway_from_a_twist() -> None:
    masses = {1: 2.0, 2: 2.0}
    sway = {1: [0, 0.5, 0, 0, 0, 0], 2: [0, 0.5, 0, 0, 0, 0]}
    twist = {1: [0, -0.2, 0, 0, 0, 0.1], 2: [0, 0.2, 0, 0, 0, 0.1]}
    (floor, empty) = fem_dynamics.floor_shape(sway, [[1, 2], []], masses)
    assert floor == {"ux": 0.0, "uy": 1.0, "rz": 0.0, "largest": 1.0}
    assert empty is None
    (floor,) = fem_dynamics.floor_shape(twist, [[1, 2]], masses)
    assert floor is not None
    assert (floor["uy"], floor["largest"], floor["rz"]) == (0.0, 1.0, pytest.approx(0.5))


def test_mass_participation_is_judged(project: Path) -> None:
    found = features.run("femDynamics.massParticipation", project, {})
    assert found["summary"]["cumulativeUxPct"] == pytest.approx(95.0)
    assert found["summary"]["ok"] is False
    assert len(found["problems"]) == 1, "70 % in Y only"
    count = run("femDynamics.modeCount", project)
    assert (count["summary"]["storeys"], count["summary"]["modesOfLastRun"]) == (1, 3)
    assert count["summary"]["modesNeededInLastRun"] is None
    assert run("femDynamics.timeStep", project)["summary"]["recommendedDtS"] == 0.005


def test_base_reactions_and_directions(project: Path) -> None:
    found = run("femDynamics.baseReaction", project)
    assert "RX: Response spectrum X" not in rows_of(found, 0, "case")
    assert any("RX" in n for n in found["notes"])
    assert (found["summary"]["largestFxKn"], found["summary"]["largestFzKn"]) == (-8.0, 90.0)
    rows = rows_of(run("femDynamics.directionResults", project), 0, "case")
    assert rows["RX: Response spectrum X"]["vxKn"] == 4.5, "the lowest storey's, not zero"
    # ½ · 5 kN · 6 mm of EX against ½ · 4 kN · 9 mm of EY.
    energy = run("femDynamics.energyBalance", project)["summary"]
    assert energy["source"] == "EY: Earthquake in Y, Y"
    assert energy["strainEnergyKnm"] == pytest.approx(0.018)


def test_elastic_and_design_spectra_differ_by_r_over_i() -> None:
    found = run("femDynamics.spectrumCurves", None)
    ratio = found["summary"]["R"] / found["summary"]["I"]
    for row in found["tables"][0]["rows"][4:9]:
        assert row["elasticSaG"] / row["designCs"] == pytest.approx(ratio, rel=2e-3)


def test_peak_floor_acceleration_scales_with_the_ground(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    curves = [
        {"level": "Roof", "z": 3.0, "direction": d, "raw": np.array([a, 9.0])}
        for d, a in (("X", 0.3), ("Y", 0.4))
    ]
    kept = (None, None, np.array([0.02, 1.0]), 0.2, curves)
    monkeypatch.setattr(fem_dynamics, "floor_curves", lambda *_: kept)
    roof = run("femDynamics.peakAcceleration", project, pgaG=0.1)["tables"][0]["rows"][0]
    assert (roof["pfaXG"], roof["pfaG"], roof["ratio"]) == (0.15, 0.2, 2.0)


def test_a_run_without_a_pushover_says_so(project: Path) -> None:
    assert "no pushover" in features.run("femCharts.hingeChart", project, {})["problems"][0]


def test_hinge_chart_reads_the_curve(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    curve = {"key": "case:8", "label": "Push X", "displacement": [0.0, 0.01, 0.03]}
    curve |= {"shear": [0.0, 4e5, 3e5], "target": {"available": True, "target": 0.02}}
    hinges = [{"member": "B1", "covered": True, "state": "IO", "ratio": 0.6, "ok": True}]
    hinges.append({"member": "W1", "covered": False, "ratio": None, "ok": True})
    curve["acceptance"] = {"available": True, "failed": 0, "rows": hinges}
    response = {**_response(), "pushover": [curve]}
    monkeypatch.setattr(story_response, "story_response", lambda *_: response)
    found = run("femCharts.hingeChart", project)
    row = found["tables"][0]["rows"][0]
    assert row["checked"] == 1, "a hinge the code pack does not cover is not checked"
    assert [h["ok"] for h in found["tables"][2]["rows"]] == [True, None]
    assert (row["maxShearKn"], row["maxDispMm"], row["lastDispMm"]) == (400.0, 10.0, 30.0)
    assert (row["targetMm"], row["failed"]) == (20.0, 0)
