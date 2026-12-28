# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""The load, service, sizing, detailing and connection windows give the numbers of the results
they read: small hand-made results whose answers are known."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from saengine import features
from saengine.design import bbs, detailing
from saengine.features import (
    fem_code,
    fem_common,
    fem_design_connections,
    fem_design_optimisation,
    fem_design_seismic_detailing,
    fem_detailing,
    fem_loads,
    table_results,
)
from saengine.fem import cost_optimisation

FORCES = ("P [kN]", "V2 [kN]", "V3 [kN]", "T [kN·m]", "M2 [kN·m]", "M3 [kN·m]")
SIGNED = tuple(force + side for force in FORCES for side in (" min", " max"))


def _forces(p: float, m3: float) -> list[float]:
    return [p, 0.0, 0.0, 0.0, 0.0, m3]


def _signed(p: float, m3: float) -> list[float]:
    return [v for force in _forces(p, m3) for v in (-force, force)]


#: Two static combinations and a response spectrum one, whose tables have a min and a max side.
TABLES: dict[tuple[str, str], tuple[list[str], list[list[Any]]]] = {
    ("C1", "members"): (
        ["Member", "Station [m]", *FORCES],
        [
            ["B1", 0.0, *_forces(0, -80)],
            ["B1", 2.0, *_forces(0, 20)],
            ["B1", 4.0, *_forces(0, 60)],
            ["B1", 6.0, *_forces(0, -20)],
            ["B1", 8.0, *_forces(0, -80)],
        ],
    ),
    ("RS", "members"): (
        ["Member", "Station [m]", *SIGNED],
        [["B1", 0.0, *_signed(5, 100)], ["B1", 4.0, *_signed(5, 10)]],
    ),
    ("C1", "reactions"): (
        ["Support", "Fz [kN]"],
        [["S1", 50.0], ["S2", 90.0], ["Total", 140.0]],
    ),
    ("RS", "reactions"): (
        ["Support", "Fz [kN] min", "Fz [kN] max"],
        [["S1", -12.0, 80.0], ["S2", 30.0, 95.0], ["Total", -500.0, 175.0]],
    ),
    ("C1", "displacements"): (
        ["Point", "Rx [rad]", "Ry [rad]"],
        [["J1", 0.001, -0.004], ["J2", 0.002, 0.0], ["L1 (diaphragm)", 0.5, 0.5]],
    ),
}
GROUPS = {"C1": "combination", "RS": "spectrum"}


def _results(ctx: Any) -> tuple[Path, Path]:
    if ctx is not None:
        ctx._cache["results"] = (Path("out"), Path("model"))
    return Path("out"), Path("model")


@pytest.fixture
def tables(monkeypatch: pytest.MonkeyPatch) -> None:
    index = {
        "results": [
            {
                "key": key,
                "label": key,
                "group": group,
                "tables": [{"id": t, "title": t} for k, t in TABLES if k == key],
            }
            for key, group in GROUPS.items()
        ]
    }

    def read(_out: Any, _model: Any, key: str, table_id: str) -> dict[str, Any]:
        columns, rows = TABLES[key, table_id]
        return {"title": table_id, "columns": columns, "rows": rows}

    monkeypatch.setattr(table_results, "require_results", _results)
    monkeypatch.setattr(fem_common, "_judged", (None, False))
    monkeypatch.setattr(table_results.result_tables, "table_index", lambda *_: index)
    monkeypatch.setattr(table_results.result_tables, "result_table", read)


def _run(feature_id: str, **values: Any) -> dict[str, Any]:
    return features.run(feature_id, None, values)


def _rows(out: dict[str, Any], table: int = 0) -> list[dict[str, Any]]:
    return out["tables"][table]["rows"]


def test_the_envelope_takes_both_sides_of_the_spectrum_combination(tables: None) -> None:
    out = _run("femLoads.envelopes")
    assert out["problems"] == []
    row = _rows(out)[0]
    assert (row["maxVal"], row["maxAt"], row["maxCase"]) == (100, 0, "RS")
    assert (row["minVal"], row["minAt"], row["minCase"]) == (-100, 0, "RS")
    alone = _rows(_run("femLoads.envelopes", caseCode="C1"))[0]
    assert (alone["maxVal"], alone["maxAt"], alone["minVal"]) == (60, 4, -80)


def test_an_unknown_member_or_case_is_said_not_replaced(tables: None) -> None:
    assert "B9" in _run("femLoads.envelopes", memberId="B9")["problems"][0]
    assert "XX" in _run("femLoads.envelopes", caseCode="XX")["problems"][0]


def test_uplift_hidden_in_the_spectrum_combination_is_found(tables: None) -> None:
    out = _run("femServiceability.baseUplift")
    assert out["summary"]["casesChecked"] == 2
    assert out["summary"]["supports"] == 2, "the total is not a support"
    assert out["summary"]["supportsWithUplift"] == 1
    worst = _rows(out)[0]
    assert (worst["support"], worst["fzKn"], worst["case"]) == ("S1", -12, "RS")
    assert out["problems"], "an uplift is a problem"
    calm = _run("femServiceability.baseUplift", caseCode="C1")
    assert calm["summary"]["supportsWithUplift"] == 0 and calm["problems"] == []


def test_joint_rotations_against_the_limit(tables: None) -> None:
    out = _run("femServiceability.rotationCheck", limitRad=0.002)
    assert [(r["node"], r["axis"], r["maxRotMrad"], r["ok"]) for r in _rows(out)] == [
        ("J1", "Ry", 4, False),
        ("J2", "Rx", 2, True),
    ]
    assert out["summary"]["passes"] is False
    assert any("response spectrum" in n for n in out["notes"])


def test_applied_loads_are_forces_not_intensities() -> None:
    model = {
        "nodes": [{"id": 1, "coords": [0, 0, 0]}, {"id": 2, "coords": [6, 0, 0]}],
        "elements": [
            {"id": 1, "type": "elasticBeamColumn", "nodes": [1, 2], "vecxz": [0, 0, 1]},
        ],
        "load_patterns": [
            {
                "name": "D",
                "nodal_loads": [{"node_id": 2, "forces": [1e3, 0, -5e3, 0, 0, 0]}],
                "element_loads": [{"element_id": 1, "wy": 0.0, "wz": -2e3, "wx": 0.0}],
            }
        ],
    }
    found = fem_loads.applied_resultants(model)["D"]
    assert found["nodal"] == pytest.approx([1, 0, -5])
    assert found["member"] == pytest.approx([0, 0, -12]), "2 kN/m over 6 m"
    assert found["total"] == pytest.approx([1, 0, -17])


def test_stations_keep_the_extremes_of_every_result(tables: None) -> None:
    rows = fem_loads.station_forces(None, table_results.entries(None, "members"), lambda n: True)
    first = next(r for r in rows if r["station"] == 0)
    assert (first["M3min"], first["M3max"], first["Pmax"]) == (-100, 100, 5)


def test_curtailment_stops_the_bars_where_the_moment_allows(
    tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        detailing, "extension_beyond_cutoff", lambda d, db: detailing.Rule(500.0, "500", "")
    )
    monkeypatch.setitem(GROUPS, "RS", "envelope")
    for entry in table_results.result_tables.table_index()["results"]:
        entry["group"] = GROUPS[entry["key"]]
    out = _run(
        "femDesignOptimisation.curtailment",
        beamId="B1",
        continuousShare=0.5,
        effectiveDepthMm=400,
    )
    assert out["problems"] == []
    start, end = _rows(out)[:2]
    # From -80 at 0 m to 0 at 2 m: half of it is left at 1 m, then the extension.
    assert (start["notNeededMm"], start["cutoffFromSupportMm"]) == (1000, 1500)
    # From -80 at the end to -20 at 2 m: 40 is left at 2 x 40 / 60 m.
    assert end["notNeededMm"] == pytest.approx(1333.3333)


def _option(label: str, cost: float, bars: float) -> dict[str, Any]:
    return {
        "label": label,
        "cost": cost,
        "passes": True,
        "priced": True,
        "bars": "2Ø20",
        "quantities": {"concrete": 10.0, "reinforcement": bars},
    }


OPTIMISED = {
    "currency": "BDT",
    "rateSchedule": "Test rates",
    "notes": ["1 RC column type(s) not optimised yet"],
    "limits": ["Run the analysis again after applying."],
    "total": {"current": 1000.0, "best": 700.0, "delta": -300.0},
    "groups": [
        {
            "type": "B1",
            "kind": "beam",
            "name": "Beam",
            "members": ["a", "b", "c"],
            "length": 18.0,
            "current": _option("300 x 600", 1000.0, 120.0),
            "best": _option("300 x 500", 700.0, 150.0),
            "delta": -300.0,
            "status": "cheaper",
        },
        {"type": "S1", "kind": "slab", "skipped": "slabs are not sized here"},
    ],
}


@pytest.fixture
def optimised(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    now = {"found": OPTIMISED}
    module = fem_design_optimisation
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "require_results", lambda ctx: (tmp_path, tmp_path / "m.json"))
    monkeypatch.setattr(module, "load_objects", lambda ctx: (None, {"B1": None, "S1": None}))
    monkeypatch.setattr(module, "_KEPT", {})
    monkeypatch.setattr(cost_optimisation, "optimise", lambda *a, **k: now["found"])
    return now


def test_the_sizing_shows_the_optimisers_own_sections_and_total(optimised) -> None:
    out = _run("femDesignOptimisation.iterateSizes")
    assert out["problems"] == []
    summary = out["summary"]
    assert (summary["groupsOptimised"], summary["withCheaperOption"]) == (1, 1)
    assert (summary["currentCost"], summary["totalCost"], summary["saving"]) == (1000, 700, 300)
    row = _rows(out)[0]
    assert (row["group"], row["members"], row["chosen"], row["cost"]) == ("B1", 3, "300 x 500", 700)
    assert _rows(out, 1) == [{"type": "S1", "kind": "slab", "reason": "slabs are not sized here"}]


def test_weight_vs_cost_compares_now_with_the_cheapest(optimised) -> None:
    summary = _run("femDesignOptimisation.weightVsCost")["summary"]
    assert (summary["steelChangeKg"], summary["concreteChangeM3"]) == (30, 0)
    assert summary["costChange"] == -300


def test_a_cost_without_a_rate_is_not_called_the_cheapest(optimised) -> None:
    group = OPTIMISED["groups"][0]
    unpriced = {**group, "best": {**group["best"], "priced": False}}
    optimised["found"] = {**OPTIMISED, "groups": [unpriced]}
    out = _run("femDesignOptimisation.iterateSizes")
    assert out["problems"] and "incomplete" in _rows(out)[0]["status"]


def test_nothing_sized_is_refused(optimised) -> None:
    optimised["found"] = {**OPTIMISED, "groups": OPTIMISED["groups"][1:]}
    out = _run("femDesignOptimisation.iterateSizes")
    assert "slabs are not sized here" in out["problems"][0] and not out["tables"]


@pytest.fixture
def bars(monkeypatch: pytest.MonkeyPatch) -> None:
    def bar(member: str, mark: str, dia: float, cut: float, count: int, shape: str) -> Any:
        length = count * cut / 1000
        return SimpleNamespace(
            element=member, member=member, bim=(member,), kind="beam", story="L1", mark=mark,
            material="B500", dia=dia, size=f"B500 Ø{dia:g}", shape=shape, dims={"A": cut},
            role="top", cutting_length=cut, total_count=count, total_length=length,
            mass=2 * length, remarks="",
        )  # fmt: skip

    rows = [
        bar("B1", "T1", 20.0, 3000.0, 2, "00"),
        bar("B2", "T1", 20.0, 3000.0, 4, "00"),
        bar("B2", "T2", 20.0, 3000.0, 1, "11"),
    ]
    schedule = SimpleNamespace(
        rows=rows, total=42.0, notes=[], standard=SimpleNamespace(name="Test standard")
    )
    shapes = [
        {"code": "00", "name": "straight", "formula": "L = A", "letters": "A", "sketch": {}},
        {"code": "11", "name": "L bar", "formula": "L = A + B", "letters": "AB", "sketch": {}},
    ]
    det = {"marks": {"T1": {}, "T2": {}}, "notes": []}
    monkeypatch.setattr(fem_detailing, "_schedule", lambda ctx: (det, schedule))
    monkeypatch.setattr(bbs, "shape_key", lambda s: shapes)


def test_bar_shapes_have_their_code_name_and_formula(bars: None) -> None:
    rows = _rows(_run("femDetailing.barShapeTable"))
    assert [(r["shape"], r["description"], r["letters"], r["bars"]) for r in rows] == [
        ("00", "straight", "A", 6),
        ("11", "L bar", "A, B", 1),
    ]
    assert rows[1]["formula"] == "L = A + B"


def test_bars_are_grouped_by_mark_and_by_cage(bars: None) -> None:
    marks = _rows(_run("femDetailing.barMarking"))
    assert [(r["mark"], r["bars"], r["members"], r["massKg"]) for r in marks] == [
        ("T1", 6, 2, 36),
        ("T2", 1, 1, 6),
    ]
    cages = _rows(_run("femDetailing.deliveryMarks"))
    assert [(r["deliveryTag"], r["bars"], r["massKg"]) for r in cages] == [
        ("CAGE-B1", 2, 12),
        ("CAGE-B2", 5, 30),
    ]
    one = _run("femDetailing.rebarSchedule", memberId="B1")
    assert one["summary"]["bars"] == 2 and one["summary"]["totalMassKg"] == 12


def test_a_project_without_connections_has_an_empty_schedule() -> None:
    out = _run("femDesignConnections.connectionSchedule")
    assert _rows(out) == [] and out["summary"]["connections"] == 0
    assert any("No object type" in n for n in out["notes"])


def test_the_connection_schedule_shows_the_worst_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(name: str, u: float) -> dict[str, Any]:
        return {"name": name, "utilisation": u, "ok": u <= 1}

    def member(name: str, *checks: dict[str, Any]) -> dict[str, Any]:
        run = {"connection": "finPlate", "checks": list(checks)}
        return {"member": name, "type": "IPE", "connections": [run]}

    joint = SimpleNamespace(
        type="finPlate", rows=3, boltDiameter=20, boltGrade="8.8", plateThickness=10, weldSize=6
    )
    objects = {"IPE": SimpleNamespace(connection=joint, basePlate=SimpleNamespace())}
    checked = [
        member("B1", check("Bolt shear", 0.6), check("Weld", 0.4)),
        member("B2", check("Bolt shear", 1.2)),
    ]
    monkeypatch.setattr(fem_design_connections, "load_objects", lambda ctx: (None, objects))
    monkeypatch.setattr(fem_design_connections, "members", lambda ctx: checked)
    out = _run("femDesignConnections.connectionSchedule")
    fin, base = _rows(out)
    assert (fin["members"], fin["member"], fin["check"]) == (2, "B2", "Bolt shear")
    assert (fin["utilisation"], fin["status"]) == (1.2, "Fail")
    assert base["status"] == "Not checked", "never OK without a check"


def test_overstrength_combinations_show_their_factors() -> None:
    text = fem_design_seismic_detailing._factor_text(
        {"name": "x", "D": 1.29, "L": 1.0, "Lr": 0.0, "EX": -3.0, "clause": "c"}
    )
    assert text == "1.29 D + 1 L - 3 EX"
    out = _run("femDesignSeismicDetailing.overstrengthFactor", omega0Override=2)
    assert out["summary"]["omega0"] == 2
    assert all(r["factors"] for r in _rows(out))


def test_every_column_of_the_shear_demand_has_its_value() -> None:
    out = _run("femDesignSeismicDetailing.shearDemand")
    keys = {c["key"] for c in out["tables"][0]["columns"]}
    assert keys == set(_rows(out)[0])


def test_force_envelopes_per_station(tables: None) -> None:
    rows = _rows(_run("femCode.forceEnvelopes", memberPrefix="b"))
    first = next(r for r in rows if r["station"] == 0)
    assert (first["M3min"], first["M3max"]) == (-100, 100)


# ── found by the independent review ──


def test_a_member_name_is_not_the_start_of_a_longer_one(
    tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    columns, _ = TABLES["C1", "members"]
    rows = [[name, 0.0, *_forces(0, m)] for name, m in (("C-L1", 5), ("C-L10", 99), ("C-L11", 7))]
    monkeypatch.setitem(TABLES, ("C1", "members"), (columns, rows))
    one = _rows(_run("femCode.forceEnvelopes", memberPrefix="c-l1", caseCode="C1"))
    assert [(r["member"], r["M3max"]) for r in one] == [("C-L1", 5)]
    several = _rows(_run("femCode.forceEnvelopes", memberPrefix="C-L", caseCode="C1"))
    assert len(several) == 3, "the start of the names still lists them all"

    columns, _ = TABLES["C1", "displacements"]
    turned = [["A, Level 1", 0.001, 0.0], ["A, Level 10", 0.009, 0.0]]
    monkeypatch.setitem(TABLES, ("C1", "displacements"), (columns, turned))
    joints = _rows(_run("femServiceability.rotationCheck", jointFilter="A, Level 1"))
    assert [r["node"] for r in joints] == ["A, Level 1"]


def test_results_of_an_older_model_are_not_shown_as_current(
    tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = ("femLoads.envelopes", "femServiceability.baseUplift", "femCode.forceEnvelopes")
    assert not any("model changed" in p for w in windows for p in _run(w)["problems"])
    monkeypatch.setattr("saengine.structural.results.results_stale", lambda out, model: True)
    monkeypatch.setattr(fem_common, "_judged", (None, False))
    for window in windows:
        assert any("model changed" in p for p in _run(window)["problems"]), window


def test_the_envelope_names_the_combinations_it_does_not_read(
    tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not any("Not read" in n for n in _run("femLoads.envelopes")["notes"])
    index = table_results.result_tables.table_index()
    index["results"] += [
        {"key": k, "label": f"{k}: x", "group": "case", "tables": [{"id": "members"}]}
        for k in ("L", "LP1", "WX")
    ]
    for window in ("femLoads.envelopes", "femCode.designEnvelopes", "femServiceability.baseUplift"):
        note = next(n for n in _run(window)["notes"] if "Not read" in n)
        assert "live load arrangements" in note and "torsion" in note
    alone = _run("femLoads.envelopes", caseCode="C1")
    assert not any("Not read" in n for n in alone["notes"])


def test_the_first_piece_of_a_beam_starts_at_the_column_face(
    tables: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def element(name: str, nodes: list[int], rigid: list[float]) -> dict[str, Any]:
        return {"name": name, "nodes": nodes, "joint_offsets": rigid}

    # Drawn from the far end: the stations still count from the end nearer the origin.
    model = {
        "nodes": [{"id": i, "coords": [x, 0.0, 3.0]} for i, x in ((1, 8.0), (2, 6.0), (3, 0.0))],
        "elements": [
            element("B1", [1, 2], [-0.2, 0, 0, 0, 0, 0]),
            element("B1#2", [2, 3], [0, 0, 0, 0.5, 0, 0]),
            element("B10", [1, 2], [-0.9, 0, 0, 0, 0, 0]),
        ],
    }
    module = fem_design_optimisation
    monkeypatch.setattr(module, "optional_osmodel", lambda ctx: (None, model))
    monkeypatch.setattr(
        detailing, "extension_beyond_cutoff", lambda d, db: detailing.Rule(500.0, "500", "")
    )
    monkeypatch.setattr(module, "chosen_results", lambda ctx, table: ["C1"])
    monkeypatch.setattr(
        module,
        "station_forces",
        lambda *_: [
            {"station": x, "M3min": min(m, 0.0), "M3max": max(m, 0.0)}
            for x, m in ((0.0, -80.0), (2.0, 0.0), (4.0, 60.0), (6.0, 0.0), (8.0, -80.0))
        ],
    )
    out = _run(
        "femDesignOptimisation.curtailment", beamId="B1", continuousShare=0.5, effectiveDepthMm=400
    )
    start, end = _rows(out)[:2]
    # -80 acts at the face, 0.5 m from the joint: half of it is left midway to the 2 m station.
    assert (start["notNeededMm"], start["cutoffFromSupportMm"]) == (1250, 1750)
    assert end["notNeededMm"] == pytest.approx(1100), "midway from the face at 0.2 m to 2 m"
    assert out["summary"]["lengthMm"] == 8000


def test_the_lightest_bars_are_the_least_steel() -> None:
    out = _run("femDesignOptimisation.barSelection", requiredAsMm2=1150, beamWidthMm=300)
    assert out["summary"]["lightestAreaMm2"] == min(r["areaMm2"] for r in _rows(out))
    assert out["summary"]["best"] == _rows(out)[0]["bars"]
    narrow = _rows(_run("femDesignOptimisation.barSelection", requiredAsMm2=2000, beamWidthMm=200))
    assert any("in 2 rows" in r["bars"] for r in narrow), "a second row is said"


def _checked(name: str, u: float, ok: bool, combination: str | None) -> dict[str, Any]:
    check = {"name": "Check", "utilisation": u, "ok": ok, "combination": combination}
    return {
        "member": name, "kind": "beam", "type": "B", "utilisation": u, "ok": ok,
        "checks": [check], "governingCheck": check,
    }  # fmt: skip


def test_a_failure_below_the_threshold_and_a_rule_are_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = [
        _checked("B1", 0.9, True, "C1"),
        _checked("B2", 0.8, False, None),
        _checked("B3", 0.7, True, None),
    ]
    monkeypatch.setattr(fem_code.design_results, "members", lambda ctx: found)
    over = _run("femCode.overstressList")

    # The real reader also notes the run it read, which the warning about an old model needs.
    monkeypatch.setattr(fem_code.design_results, "members", lambda ctx: _results(ctx) and found)
    monkeypatch.setattr(table_results, "require_results", _results)
    monkeypatch.setattr("saengine.structural.results.results_stale", lambda out, model: True)
    monkeypatch.setattr(fem_common, "_judged", (None, False))
    for window in ("utilisationMap", "failedMembers", "governingCase", "checkDetails"):
        assert any("model changed" in p for p in _run(f"femCode.{window}")["problems"]), window
    assert not _rows(over) and any("1 other member fails" in n for n in over["notes"])
    summary = _run("femCode.governingCase")["summary"]
    assert (summary["governsMost"], summary["governedByRule"]) == ("C1", 2)
    bim = SimpleNamespace(elements=[SimpleNamespace(id=i, kind="beam") for i in ("B1", "B2")])
    monkeypatch.setattr(fem_code, "load_bim", lambda ctx: bim)
    scope = _run("femCode.checkScope")
    assert any("B3" in n for n in scope["notes"]), "a checked part outside the model is said"
