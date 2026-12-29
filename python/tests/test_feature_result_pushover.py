# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""The pushover windows read the pushover's own model and results, in their own units.

One frame line of two storeys (3 m each) pushed to 40 mm at the roof, small enough to work out by
hand: the base shear is 100, 200, 250 and 260 kN at 10, 20, 30 and 40 mm, the target displacement
is 25 mm (reached at step 3), and column C1 yields at its base at 15 mm."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from saengine import features
from saengine.features import fem_capacity
from saengine.fem import acceptance, display, hinges, pushover_target, story_response

ROOF = np.array([0.0, 10.0, 20.0, 30.0, 40.0]) / 1e3
SHEAR = np.array([0.0, 100.0, 200.0, 250.0, 260.0]) * 1e3
#: The state under gravity is not zero, and the engine's base shear and displacement hold it.
LEAN = 0.002


def _node(number: int, z: float, mass: float, fixed: bool = False) -> dict[str, Any]:
    return {
        "id": number,
        "coords": [0.0, 0.0, z],
        "mass": [mass, mass, 0.0, 0.0, 0.0, 0.0],
        "restraint": [1 if fixed else 0] * 6,
    }


def _pattern(number: int, name: str, forces: dict[int, float]) -> dict[str, Any]:
    loads = [{"node_id": n, "forces": [f, 0.0, 0.0, 0.0, 0.0, 0.0]} for n, f in forces.items()]
    return {"id": number, "name": name, "nodal_loads": loads}


MODEL: dict[str, Any] = {
    "nodes": [_node(1, 0.0, 0.0, fixed=True), _node(2, 3.0, 1e4), _node(3, 6.0, 1e4)],
    "sections": [{"id": 1, "name": "C300x300 column fibers", "type": "FiberSection"}],
    "materials": [],
    "elements": [
        {"id": 1, "name": "C1", "type": "ForceBeamColumn", "nodes": [1, 2], "section_id": 1},
        {"id": 2, "name": "C2", "type": "ForceBeamColumn", "nodes": [2, 3], "section_id": 1},
        {"id": 3, "name": "X9", "type": "ElasticBeamColumn", "nodes": [2, 3]},
    ],
    "load_patterns": [
        _pattern(1, "MX", {2: 1000.0, 3: 3000.0}),
        _pattern(2, "EX", {2: 20e3, 3: 30e3}),
    ],
    "analyses": [
        {"id": 1, "name": "G: Gravity (D + SD)", "type": "Static"},
        {
            "id": 2,
            "name": "PX: Pushover X",
            "type": "Pushover",
            "pattern_ids": [1],
            "control_node": 3,
            "control_dof": 1,
            "target_disp": 0.05,
            "step_size": 0.01,
        },
    ],
}

TARGET: dict[str, Any] = {
    "available": True,
    "method": "coefficient",
    "target": 0.025,
    "targetStep": 3,
    "T1": 0.5,
    "Te": 0.6,
    "Sa": 0.3,
    "C0": 1.2,
    "Vy": 200e3,
    "dy": 0.020,
    "Ke": 10e6,
    "Vt": 225e3,
    "W": 196133.0,
    "required": 0.0375,
    "reached": True,
    "noDrop": True,
    "bilinear": [[0.0, 0.0], [0.020, 200e3], [0.025, 225e3]],
    "pattern": "firstMode",
    "clauses": {},
    "notes": [],
}


def _row(member: str, strain: float) -> dict[str, Any]:
    return {
        "member": member,
        "element": 1,
        "end": "i",
        "fibre": "bar",
        "strain": strain,
        "limit": 0.04,
        "ratio": strain / 0.04,
        "gravity": False,
        "ok": strain <= 0.04,
    }


def _hinge(member: str, end: str, element: int, near: int, far: int) -> Any:
    return SimpleNamespace(
        id=f"{member} {end}",
        member=member,
        end=end,
        component="rcColumn",
        element=element,
        elements=[element],
        near=near,
        far=far,
        store="start",
        length=3.0,
        section=SimpleNamespace(concrete=True, fy=400.0, es=200000.0),
    )


HINGES = [
    _hinge("C1", "i", 1, 1, 2),
    _hinge("C1", "j", 1, 2, 1),
    _hinge("C2", "i", 2, 2, 3),
    _hinge("C2", "j", 2, 3, 2),
]


def _history(hinge: Any, _: Any) -> Any:
    # Yield strain 2 per mille: C1 i passes it halfway from step 1 to step 2.
    strain = [0.0, 1.0, 3.0, 8.0, 50.0] if hinge.id == "C1 i" else [0.0, 0.2, 0.4, 0.6, 0.8]
    theta = np.outer([0.0, 1.0, 2.0, 3.0, 4.0], [1e-3, 0.0])
    return SimpleNamespace(theta=theta, bar_strain=np.array(strain) / 1e3)


@pytest.fixture
def state() -> dict[str, Any]:
    return {"stale": False, "target": dict(TARGET)}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]) -> str:
    fem = tmp_path / "08 FEM"
    (fem / "pushover.results").mkdir(parents=True)
    (fem / "pushover.osmodel").write_text(json.dumps(MODEL), encoding="utf-8")
    case = {
        "case_id": 2,
        "case_name": "PX: Pushover X",
        "result_type": "PushoverResults",
        "completed_steps": 4,
        "n_steps_requested": 5,
        "early_stop": True,
        "warnings": ["Pushover stopped at step 4 of 5."],
    }
    (fem / "pushover.results" / "manifest.json").write_text(
        json.dumps({"cases": [case]}), encoding="utf-8"
    )
    moved = np.zeros((5, 6))
    first, roof = moved.copy(), moved.copy()
    first[:, 0] = LEAN + 0.4 * ROOF
    roof[:, 0] = LEAN + ROOF
    results = SimpleNamespace(
        control_disp=LEAN + ROOF, base_shear=SHEAR, node_disp={1: moved, 2: first, 3: roof}
    )

    def evaluated(*_: Any) -> list[dict[str, Any]]:
        rows = [_row("C1", 0.008), _row("C2", 0.0006)]
        accepted = {"available": True, "rows": rows, "failed": 0, "ok": True, "notes": []}
        accepted["hazards"] = state.get("hazards", [])
        return [
            {
                "key": "case:2",
                "label": "PX: Pushover X",
                "target": state["target"],
                "acceptance": accepted,
            }
        ]

    def strains(_: Any, __: Any, step: int, ___: Any) -> list[dict[str, Any]]:
        return [_row("C1", (0.0, 0.001, 0.003, 0.008, 0.05)[step]), _row("C2", 0.0002 * step)]

    levels = [{"z": 0.0, "name": "Base"}, {"z": 3.0, "name": "L1"}, {"z": 6.0, "name": "Roof"}]
    rule = SimpleNamespace(method="fibreStrain")
    monkeypatch.setattr(display, "results_stale", lambda *_: state["stale"])
    monkeypatch.setattr(acceptance, "pushover_results", evaluated)
    monkeypatch.setattr(acceptance, "table", lambda: rule)
    monkeypatch.setitem(acceptance.METHODS, "fibreStrain", strains)
    monkeypatch.setattr(story_response, "load_cached", lambda *_: results)
    monkeypatch.setattr(story_response, "storey_levels", lambda *_: levels)
    monkeypatch.setattr(hinges, "assign", lambda *_: HINGES)
    monkeypatch.setattr(hinges, "history", _history)
    return str(tmp_path)


def _run(name: str, root: str, **values: Any) -> dict[str, Any]:
    return features.run(name, root, values)


def _rows(out: dict[str, Any], table: int = 0) -> list[dict[str, Any]]:
    return out["tables"][table]["rows"]


# ───────────────────────────── the curve ─────────────────────────────


def test_the_curve_starts_from_gravity_in_mm_and_kn(root: str) -> None:
    out = _run("femCapacity.capacityCurve", root)
    assert out["problems"] == []
    assert [r["dispMm"] for r in _rows(out)] == [0, 10, 20, 30, 40]
    assert [r["baseShearKn"] for r in _rows(out)] == [0, 100, 200, 250, 260]
    assert _rows(out)[2]["mark"] == "first yield"
    assert _rows(out)[3]["mark"] == "target reached"
    assert out["summary"]["case"] == "PX: Pushover X"
    assert out["summary"]["targetDispMm"] == 25


def test_the_shear_at_the_target_is_read_from_the_curve(root: str) -> None:
    out = _run("femPushoverTarget.targetPlot", root)
    assert out["summary"]["targetDispMm"] == 25
    assert out["summary"]["baseShearAtTargetKn"] == 225  # halfway between 200 and 250


def test_overstrength_uses_the_static_earthquake_of_the_model(root: str) -> None:
    for name, key in (
        ("femCapacity.overstrengthRatio", "overstrengthRatio"),
        ("femNonlinear.overstrengthFactor", "overstrength"),
        ("femPushoverMechanism.safetyMargin", "safetyMargin"),
    ):
        assert _run(name, root)["summary"][key] == pytest.approx(260 / 50)
    given = _run("femCapacity.overstrengthRatio", root, designBaseShearKn=130.0)
    assert given["summary"]["overstrengthRatio"] == 2


def test_ductility_and_roof_drift(root: str) -> None:
    row = _rows(_run("femCapacity.ductilityRatio", root))[0]
    assert (row["demandMu"], row["ductilityMu"]) == (1.25, 2)
    drift = _rows(_run("femNonlinear.driftCapacity", root, targetDriftRatio=0.01))[0]
    assert drift["heightM"] == 6
    assert drift["achievedDrift"] == pytest.approx(100 * 40 / 6000, abs=1e-4)
    assert drift["ok"] is False


def test_the_work_follows_each_floor(root: str) -> None:
    # A quarter of the load is at the first floor, which moves 0.4 of the roof: the shear works
    # through 0.25 x 0.4 + 0.75 = 0.85 of the roof displacement. Area under the curve: 6.8 kJ.
    out = _run("femPushoverMechanism.workDiagram", root)
    assert out["summary"]["totalWorkKj"] == pytest.approx(0.85 * 6.8)
    balance = _run("femPushoverMechanism.energyBalance", root)["summary"]
    elastic = 0.5 * 260 * (260 / 100 * 0.85 * 10) / 1e3
    assert balance["plasticEnergyKj"] == pytest.approx(0.85 * 6.8 - elastic, abs=1e-3)


# ───────────────────────────── storeys and hinges ─────────────────────────────


def test_storey_drifts_at_the_target_step(root: str) -> None:
    out = _run("femPushoverTarget.storyDrift", root)
    # Step 3: the first floor at 12 mm, the roof at 30 mm.
    assert [(r["storey"], r["driftPct"]) for r in _rows(out)] == [("L1", 0.4), ("Roof", 0.6)]
    assert out["summary"]["worstStorey"] == "Roof"
    assert "step 3, the target displacement" in out["summary"]["at"]
    flagged = _run("femPushoverPerformance.flagExceedance", root, driftThreshold=0.005)
    assert [r["storey"] for r in _rows(flagged)] == ["Roof"]
    assert _rows(_run("femPushoverPerformance.flagExceedance", root)) == []


def test_hinges_form_where_the_bars_yield(root: str) -> None:
    out = _run("femPushoverMechanism.hingeOrder", root)
    assert [r["hinge"] for r in _rows(out)] == ["C1 i"]
    row = _rows(out)[0]
    assert (row["step"], row["dispMm"], row["shearKn"]) == (2, 15, 150)
    reserve = _run("femPushoverMechanism.redundancyFactor", root)["summary"]
    assert reserve["redundancy"] == pytest.approx(260 / 150, abs=1e-4)
    assert _run("femPushoverMechanism.weakLink", root)["summary"]["weakestMember"] == "C1"
    counts = _rows(_run("femCapacity.plasticHingeCount", root))[0]
    assert (counts["count"], counts["yielded"]) == (4, 1)


def test_a_storey_mechanism_needs_both_ends_of_its_columns(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run("femCapacity.storeyMechanism", root)["summary"]["storeyMechanism"] == "none"
    base = HINGES[0]
    monkeypatch.setattr(
        hinges, "history", lambda h, r: _history(base if h.member == "C1" else h, r)
    )
    assert _run("femCapacity.storeyMechanism", root)["summary"]["storeyMechanism"] == "L1"
    kind = _run("femPushoverMechanism.mechanismType", root)["summary"]["mechanism"]
    assert "soft storey" in kind and "L1" in kind


def test_member_windows_take_a_member(root: str) -> None:
    every = _run("femHinges.hingeStates", root)
    assert [(r["member"], r["state"]) for r in _rows(every)] == [
        ("C1", "yielded"),
        ("C2", "elastic"),
    ]
    row = _rows(every)[0]
    assert (row["demand"], row["limit"], row["unit"], row["ratio"]) == (8, 40, "‰", 0.2)
    one = _run("femHinges.hingeStates", root, memberId="c2")
    assert [r["member"] for r in _rows(one)] == ["C2"]
    assert "Q7" in _run("femHinges.hingeStates", root, memberId="Q7")["problems"][0]
    tracked = _run("femPushoverMechanism.trackHinges", root)
    assert tracked["summary"]["member"] == "C1"
    assert [r["strainPermil"] for r in _rows(tracked)[:5]] == [0, 1, 3, 8, 50]
    assert _rows(tracked)[4]["rotationMrad"] == 4


def test_a_member_over_its_limit_fails(root: str) -> None:
    assert _run("femPushoverPerformance.checkMembers", root)["summary"]["passes"] is True
    last = _run("femHinges.hingeStates", root, step=4)
    assert last["summary"]["failed"] == 1
    assert _rows(last)[0]["state"] == "over the limit"
    near = _run("femPushoverPerformance.exceedanceFilter", root, minRatio=0.1)
    assert [r["member"] for r in _rows(near)] == ["C1"]
    assert _rows(_run("femPushoverPerformance.exceedanceFilter", root)) == []


def test_the_audit_names_the_members_without_a_hinge(root: str) -> None:
    out = _run("femHinges.hingeAudit", root)
    assert [r["member"] for r in _rows(out, 1)] == ["X9"]
    assert [r["name"] for r in _rows(_run("femHinges.autoHinge", root))] == [h.id for h in HINGES]


# ───────────────────────────── what cannot be judged ─────────────────────────────


@pytest.mark.parametrize(
    ("feature", "key"),
    [
        ("femPushoverPerformance.checkMembers", "passes"),
        ("femPushoverPerformance.complianceSummary", "compliant"),
        ("femPushoverTarget.hingeStatus", "passes"),
        ("femHinges.hingeRatio", "passes"),
        ("femCapacity.collapseCheck", "passes"),
    ],
)
def test_a_push_that_ends_before_its_target_is_not_judged_ok(
    root: str, state: dict[str, Any], monkeypatch: pytest.MonkeyPatch, feature: str, key: str
) -> None:
    small = lambda *_: [_row("C1", 0.008), _row("C2", 0.0006)]
    monkeypatch.setitem(acceptance.METHODS, "fibreStrain", small)
    assert _run(feature, root)["summary"][key] is True
    state["target"] |= {"target": 0.06, "targetStep": None, "reached": False, "notes": ["Short."]}
    out = _run(feature, root)
    assert out["summary"][key] is None
    assert "PX: Short." in out["problems"]


def test_the_level_of_a_short_push_is_not_the_level_achieved(
    root: str, state: dict[str, Any]
) -> None:
    values = {"case": "PX", "ioDrift": 0.002, "lsDrift": 0.006, "cpDrift": 0.02}
    out = _run("femCapacity.performanceLevel", root, **values)  # 30 mm of 6 m: 0.5 %
    assert "(LS)" in out["summary"]["achievedLevel"]
    assert [r["ok"] for r in _rows(out)] == [False, True, True]
    state["target"] |= {"target": 0.06, "targetStep": None, "reached": False}
    out = _run("femCapacity.performanceLevel", root, **values)  # 40 mm of 6 m: 0.67 %
    assert out["summary"]["achievedLevel"] is None
    assert "(CP)" in out["summary"]["levelAtLastStep"]
    assert [r["ok"] for r in _rows(out)] == [False, False, None]


def test_a_failed_member_fails_even_before_the_target(root: str, state: dict[str, Any]) -> None:
    state["target"] |= {"target": 0.06, "targetStep": None, "reached": False}
    out = _run("femPushoverPerformance.checkMembers", root)  # at the last step, 50 per mille
    assert out["summary"]["passes"] is False


def test_no_target_is_said_and_not_replaced(root: str, state: dict[str, Any]) -> None:
    state["target"] = {"available": False, "reason": "no site"}
    out = _run("femCapacity.performancePoint", root)
    assert out["tables"] == [] and "no site" in out["problems"][0]
    assert (
        _run("femPushoverTarget.targetPlot", root, targetDispMm=20.0)["summary"][
            "baseShearAtTargetKn"
        ]
        == 200
    )


def test_refusals_say_what_to_do(root: str, state: dict[str, Any], tmp_path: Path) -> None:
    assert "PZ" in _run("femCapacity.capacityCurve", root, case="PZ")["problems"][0]
    assert "steps 0 to 4" in _run("femCapacity.hingeSchedule", root, step=9)["problems"][0]
    state["stale"] = True
    assert "Run it again" in _run("femCapacity.capacityCurve", root)["problems"][0]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "Project Settings" in _run("femCapacity.capacityCurve", str(empty))["problems"][0]


# ───────────────────────────── files, patterns, settings ─────────────────────────────


def test_the_reports_hold_the_numbers(root: str) -> None:
    for name in (
        "femCapacity.pushoverReport",
        "femPushoverPerformance.performanceReport",
        "femPushoverTarget.pushoverSummary",
        "femNonlinear.nonlinearReport",
    ):
        out = _run(name, root)
        text = Path(out["summary"]["reportPath"]).read_text(encoding="utf-8")
        assert "PX" in text and "260.0" in text, name
    hinge = _run("femHinges.hingeReport", root)["summary"]["reportPath"]
    assert "| C1 i | RC column | 15 |" in Path(hinge).read_text(encoding="utf-8")
    drawn = _run("femCapacity.capacityPlot", root)["summary"]["svgPath"]
    assert ET.parse(drawn).getroot().tag.endswith("svg")


def test_the_log_tells_the_steps_asked_and_done(root: str) -> None:
    row = _rows(_run("femNonlinear.convergenceLog", root))[0]
    assert (row["completedSteps"], row["requestedSteps"], row["earlyStop"]) == (4, 5, True)
    assert "step 4 of 5" in row["warning"]
    plan = _rows(_run("femNonlinear.restartPoint", root, saveIntervalSteps=2))[0]
    assert (plan["steps"], plan["checkpoints"]) == (5, 3)


def test_the_pattern_windows_read_the_pattern_of_the_model(root: str) -> None:
    out = _run("femPushoverPattern.exportVector", root)
    assert [(r["level"], r["forceKn"], r["share"]) for r in _rows(out)] == [
        ("L1", 1, 0.25),
        ("Roof", 3, 0.75),
    ]
    first = _run("femPushoverPattern.firstModePattern", root, baseShearKn=400.0)
    assert [r["forceKn"] for r in _rows(first)] == [100, 300]
    assert _rows(first)[0]["phi1"] == pytest.approx(1 / 3, abs=1e-4)
    node = _run("femPushoverPattern.monitorNode", root)
    assert node["summary"]["controlNode"] == "3"
    assert _rows(node)[0]["controls"] == "PX"


def test_the_effective_mass_is_the_first_increments(root: str) -> None:
    # Equal masses moving 0.4 and 1: (1.4)^2 / (2 x 1.16) of the weight, C0 = 1.4 / 1.16.
    out = _run("femPushoverTarget.effectiveMass", root)
    assert _rows(out)[0]["modalShare"] == pytest.approx(1.96 / 2.32, abs=1e-4)
    spectrum = _run("femPushoverPerformance.capacitySpectrum", root)["summary"]
    assert spectrum["participation"] == pytest.approx(1.4 / 1.16, abs=1e-4)


def test_the_pushover_case_can_be_put_in_the_settings(tmp_path: Path) -> None:
    out = features.run(
        "femNonlinear.pushoverCase",
        str(tmp_path),
        {"direction": "Y+", "targetDriftRatio": 0.03, "steps": 60},
    )
    step = out["apply"]["steps"][0]
    assert step["action"] == "settings.analysis"
    assert step["params"]["set"]["pushover"] == {"directions": ["Y"], "targetDrift": 3, "steps": 60}
    back = features.run("femNonlinear.pushoverCase", str(tmp_path), {"direction": "X-"})
    assert "apply" not in back


def test_columns_and_rows_of_the_cracking_law_agree() -> None:
    out = features.run("femNonlinear.concreteCracking", None, {"fcMpa": 36.0})
    columns = {c["key"] for c in out["tables"][0]["columns"]}
    assert columns == set(_rows(out)[0])
    assert _rows(out)[0]["softeningEtsMpa"] == pytest.approx(2820)


def test_curves_entered_by_hand_need_no_project() -> None:
    disp, shear, run = fem_capacity.curve_input(
        features.FeatureContext(None), {"curvePairs": "0,0; 20,400"}
    )
    assert run is None and list(disp) == [0, 20] and list(shear) == [0, 400]


# ───────────────────────────── found in the review ─────────────────────────────


def _model_with_masses(root: str, name: str, masses: dict[int, float]) -> None:
    model = json.loads(json.dumps(MODEL))
    for node in model["nodes"]:
        node["mass"][:2] = [masses[node["id"]]] * 2
    (Path(root) / "08 FEM" / name).write_text(json.dumps(model), encoding="utf-8")


def test_compute_target_gives_the_method_the_mode_shape(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Methods with an equivalent system of one degree of freedom need m* = sum(m phi). Without
    # the shape they fall back to W / C0, and the window's target is not the engine's.
    given: dict[str, Any] = {}

    def method(*_: Any, **values: Any) -> dict[str, Any]:
        given.update(values)
        return {"target": 0.02, "Te": 0.5, "Vy": 1e5}

    monkeypatch.setitem(pushover_target.METHODS, "coefficient", method)
    assert _run("femPushoverTarget.computeTarget", root)["summary"]["targetDispMm"] == 20
    assert given["first"]["shape"] == pytest.approx([0.4, 1.0])
    assert sum(given["first"]["weights"]) == pytest.approx(2e4 * 9.80665)


def test_settings_that_cannot_be_read_are_not_replaced_by_the_defaults(root: str) -> None:
    folder = Path(root) / "02 Project Settings"
    folder.mkdir()
    (folder / "project-settings.json").write_text('{"site": {"location": 7}}', encoding="utf-8")
    for name in (
        "femPushoverTarget.computeTarget",
        "femHinges.hingeStates",
        "femCapacity.demandSpectrum",
    ):
        out = _run(name, root)
        assert out["tables"] == [] and "settings cannot be read" in out["problems"][0], name
    assert _rows(_run("femCapacity.capacityCurve", root))[-1]["baseShearKn"] == 260


@pytest.mark.parametrize(("second", "expected"), [(True, True), (None, None), (False, False)])
def test_the_other_hazard_levels_count_too(
    root: str, state: dict[str, Any], second: bool | None, expected: bool | None
) -> None:
    levels = [{"id": "H1", "label": "First"}, {"id": "H2", "label": "Second"}]
    state["target"]["hazards"] = levels
    state["hazards"] = [
        {**levels[0], "failed": 0, "ok": True},
        {**levels[1], "failed": {True: 0, False: 3, None: None}[second], "ok": second},
    ]
    for name in ("femPushoverPerformance.checkMembers", "femPushoverTarget.hingeStatus"):
        out = _run(name, root)
        assert out["summary"]["passes"] is expected, name
        assert any("3 hinges" in p and "Second" in p for p in out["problems"]) is (second is False)


def test_the_place_of_a_strain_is_a_place_in_the_member(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # B1 is meshed into elements 11, 12 and 13; the wall W1 has the segments W1 and W1#2.
    names = {11: "B1", 12: "B1#2", 13: "B1#3", 21: "W1", 22: "W1#2"}
    model = json.loads(json.dumps(MODEL))
    model["elements"] += [
        {"id": i, "name": n, "type": "ForceBeamColumn", "nodes": [2, 3], "section_id": 1}
        for i, n in names.items()
    ]
    (Path(root) / "08 FEM" / "pushover.osmodel").write_text(json.dumps(model), encoding="utf-8")
    parts = {
        "component": "rcBeam",
        "elements": [11, 12, 13],
        "length": 3.0,
        "section": HINGES[0].section,
    }
    ends = [
        SimpleNamespace(id="B1 i", member="B1", end="i", element=11, store="start", **parts),
        SimpleNamespace(id="B1 j", member="B1", end="j", element=13, store="end", **parts),
    ]
    for number, name in ((21, "W1"), (22, "W1#2")):
        wall = {**parts, "component": "rcWall", "elements": [number]}
        ends.append(
            SimpleNamespace(
                id=f"{name} base", member=name, end="base", element=number, store="start", **wall
            )
        )
    for hinge in ends:
        hinge.near, hinge.far = 2, 3
    monkeypatch.setattr(hinges, "assign", lambda *_: ends)
    monkeypatch.setattr(
        hinges, "history", lambda h, r: _history(HINGES[0] if h.member == "W1#2" else h, r)
    )

    def place(member: str, element: int, end: str) -> dict[str, Any]:
        row = {**_row(member, 0.01), "element": element, "end": end}
        monkeypatch.setitem(acceptance.METHODS, "fibreStrain", lambda *_: [row])
        return _rows(_run("femHinges.hingeStates", root))[0]

    assert place("B1", 11, "i")["end"] == "i"
    assert place("B1", 13, "j")["end"] == "j"
    assert place("B1", 11, "j")["end"] == "inside, B1 j"
    assert place("B1", 12, "i")["end"] == "inside, B1#2 i"
    wall = place("W1", 22, "i")
    assert (wall["end"], wall["component"], wall["state"]) == ("base of W1#2", "RC wall", "yielded")


def test_the_mass_at_the_base_belongs_to_no_floor(root: str) -> None:
    _model_with_masses(root, "pushover.osmodel", {1: 5e3, 2: 1e4, 3: 1e4})
    first = _run("femPushoverPattern.firstModePattern", root)
    assert _rows(first)[0]["phi1"] == pytest.approx(1 / 3, abs=1e-4)
    _model_with_masses(root, "model.osmodel", {1: 5e3, 2: 1e4, 3: 3e4})
    out = _run("femPushoverPattern.uniformPattern", root, baseShearKn=400.0)
    assert [r["forceKn"] for r in _rows(out)] == [100, 300]
    # No floor takes the mean of 200 kN, so the summary does not show it.
    assert (out["summary"]["largestForceKn"], out["summary"]["at"]) == (300, "Roof")


def test_every_pushover_window_takes_the_same_case_names(root: str) -> None:
    for case in ("PX", "x", "PX: Pushover X"):
        for name in ("femPushoverPattern.exportVector", "femCapacity.capacityCurve"):
            assert _run(name, root, case=case)["problems"] == [], (name, case)
    assert "PX" in _run("femPushoverPattern.exportVector", root, case="PZ")["problems"][0]


def test_the_ductility_of_a_short_push_is_said_to_be_short(
    root: str, state: dict[str, Any]
) -> None:
    state["target"] |= {"target": 0.06, "targetStep": None, "reached": False, "notes": ["Short."]}
    out = _run("femCapacity.effectiveDamping", root)
    assert out["summary"]["ductility"] == 2  # 40 mm reached over 20 mm
    assert any("3.00" in note for note in out["notes"])  # 60 mm needed over 20 mm
    assert out["problems"] == ["PX: Short."]
