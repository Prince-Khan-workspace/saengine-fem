"""Pushover - Capacity Curve tab: pushover V-Δ curve, demand spectrum, performance point, bilinear fit, and reports.

Also the only place where the pushover windows read a pushover run (:func:`pushover_runs`): the
fibre model ``08 FEM/pushover.osmodel`` and its own results, not those of the linear model."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from saengine.codes.report_clauses import in_force
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    feature,
    number,
    result,
    table,
    text,
)
from saengine.features.fem_common import export_fem_file, load_manifest, parse_pairs
from saengine.fem import acceptance, display, hinges, pushover_target, story_response
from saengine.structural import second_order

G = pushover_target.G
CASE = text("case", "Pushover case", "", help="PX or PY. Empty: the first pushover of the run.")
CASES = text("case", "Pushover case", "", help="PX or PY. Empty: every pushover of the run.")
STEP = number(
    "step",
    "Step (-1 = at the target displacement)",
    -1,
    min=-1,
    help="-1: the step that reaches the target displacement, else the last step of the run.",
)


# ───────────────────────────── the pushover run ─────────────────────────────


@dataclass(frozen=True)
class PushoverRun:
    """One pushover: its capacity curve in mm and kN from the state under gravity (step 0),
    the engine's target displacement and member acceptance, and the model it was run on."""

    label: str
    analysis: dict[str, Any]
    model: dict[str, Any]
    path: Path
    results: Any
    disp: np.ndarray
    shear: np.ndarray
    target: dict[str, Any]
    acceptance: dict[str, Any]

    @property
    def code(self) -> str:
        return self.label.split(":")[0].strip()

    @property
    def axis(self) -> int:
        return int(self.analysis["control_dof"]) - 1

    @property
    def direction(self) -> str:
        return "XYZ"[self.axis]

    @property
    def sign(self) -> float:
        return 1.0 if float(self.analysis.get("target_disp", 1.0)) >= 0 else -1.0

    @property
    def last(self) -> int:
        return len(self.disp) - 1

    @property
    def peak(self) -> int:
        return int(np.argmax(self.shear))

    @property
    def target_mm(self) -> float | None:
        """The target displacement; None when the engine gives none."""
        return 1e3 * self.target["target"] if self.target.get("available") else None

    @property
    def judged(self) -> int:
        """The step the members are judged at: the target displacement's, else the last."""
        step = self.target.get("targetStep") if self.target.get("available") else None
        return self.last if step is None else int(step)

    @property
    def reached(self) -> bool:
        return self.target_mm is not None and self.target.get("targetStep") is not None

    @cached_property
    def height(self) -> float:
        """The control point above the lowest support [m]."""
        nodes = self.model["nodes"]
        base = min(float(n["coords"][2]) for n in nodes if any(n.get("restraint") or []))
        control = int(self.analysis["control_node"])
        return next(float(n["coords"][2]) for n in nodes if int(n["id"]) == control) - base

    @cached_property
    def design_shear(self) -> float:
        """The static earthquake's base shear in the direction of the push [kN]; 0 without."""
        name = f"E{self.direction}"
        found = next((p for p in self.model["load_patterns"] if p.get("name") == name), None)
        loads = found["nodal_loads"] if found else []
        return abs(sum(float(load["forces"][self.axis]) for load in loads)) / 1e3

    @cached_property
    def first(self) -> dict[str, Any]:
        """The weights, shape and period of the first increment; refused when it has none."""
        try:
            return pushover_target.first_increment(self.model, self.analysis, self.results)
        except (ValueError, KeyError, IndexError, ZeroDivisionError) as error:
            raise FeatureInputError(f"{self.label}: {error}.") from error

    @cached_property
    def ends(self) -> list[MemberEnd]:
        """Every member end with a fibre section, its rotation and first yield in the run."""
        found = []
        for hinge in hinges.assign(self.model):
            history = hinges.history(hinge, self.results)
            if history is not None:
                found.append(_member_end(self, hinge, history))
        return found

    def yielded(self, step: int) -> list[MemberEnd]:
        return [e for e in self.ends if 0 <= e.step <= step]

    @cached_property
    def work(self) -> tuple[np.ndarray, np.ndarray]:
        """(the displacement the base shear works through [mm], its work so far [kJ]) per step:
        each floor's force through its own movement, not all of it through the roof's."""
        patterns = {p["id"]: p for p in self.model["load_patterns"]}
        forces: dict[int, float] = {}
        for pid in self.analysis.get("pattern_ids", []):
            for load in patterns[pid]["nodal_loads"]:
                node = int(load["node_id"])
                forces[node] = forces.get(node, 0.0) + float(load["forces"][self.axis])
        total = sum(forces.values())
        if not total:
            raise FeatureInputError(f"{self.label}: the lateral load pattern has no forces.")
        moved = np.zeros(len(self.disp))
        for node, force in forces.items():
            u = np.asarray(self.results.node_disp[node], dtype=float)[:, self.axis]
            moved += force / total * self.sign * (u - u[0]) * 1e3
        steps = 0.5 * (self.shear[1:] + self.shear[:-1]) * np.diff(moved) / 1e3
        return moved, np.concatenate([[0.0], np.cumsum(steps)])

    def drift(self, step: int) -> float:
        """Roof displacement over the height [%]."""
        return float(self.disp[step]) / (10 * self.height)

    def where(self, step: int) -> str:
        if self.reached and step == self.judged:
            return f"step {step}, the target displacement"
        return f"step {step}" + (", the last of the run" if step == self.last else "")

    def step_of(self, wanted: float) -> int:
        """The step asked for; -1 the judged one. A step the run does not have is refused."""
        step = int(wanted)
        if step < 0:
            return self.judged
        if step > self.last:
            raise FeatureInputError(f"{self.label} has steps 0 to {self.last}, not {step}.")
        return step

    @property
    def warnings(self) -> list[str]:
        """What limits the results, for the window's problems."""
        if not self.target.get("available"):
            return [f"{self.code}: no target displacement: {self.target.get('reason', '')}."]
        found = [f"{self.code}: {note}" for note in self.target.get("notes") or []]
        return found + [
            f"{self.code}: {h['failed']} hinges are over the limits of {h['label'] or h['id']}."
            for h in self.other_hazards
            if h.get("ok") is False
        ]

    @property
    def other_hazards(self) -> list[dict[str, Any]]:
        """The engine's checks at the hazard levels after the first, each at its own target."""
        checked = {h["id"]: h for h in self.acceptance.get("hazards") or []}
        return [checked.get(h["id"], h) for h in (self.target.get("hazards") or [])[1:]]


@dataclass(frozen=True)
class MemberEnd:
    """A member end of the pushover: ``step`` of its first yield (-1: none), interpolated in
    ``disp`` [mm], and its chord rotation [mrad] and tensile strain of the steel [‰] per step."""

    hinge: Any
    step: int
    disp: float
    rotation: np.ndarray
    strain: np.ndarray

    @property
    def label(self) -> str:
        return self.hinge.id

    @property
    def vertical(self) -> bool:
        return self.hinge.component in ("rcColumn", "steelColumn", "rcWall", "rcWallShear")


COMPONENT = {
    "rcBeam": "RC beam",
    "rcColumn": "RC column",
    "rcWall": "RC wall",
    "rcWallShear": "RC wall (shear)",
    "rcCouplingBeam": "RC coupling beam",
    "steelBeam": "Steel beam",
    "steelColumn": "Steel column",
    "steelBrace": "Steel brace",
}


def _member_end(run: PushoverRun, hinge: Any, history: Any) -> MemberEnd:
    strain = history.bar_strain
    if not hinge.section.concrete:  # the steel shape itself yields, on either side
        store = (
            run.results.element_start_fibers
            if hinge.store == "start"
            else run.results.element_end_fibers
        )
        fibres = store.get(hinge.element)
        if fibres is not None:
            strain = np.abs(np.asarray(fibres, dtype=float)[:, :, 4]).max(axis=1)
    count = min(len(strain), len(run.disp))
    strain = np.asarray(strain, dtype=float)[:count]
    section = hinge.section
    step, disp = hinges.yield_point(run.disp[:count], strain, section.fy / section.es)
    theta = np.abs(np.asarray(history.theta, dtype=float))[:count]
    about = int(np.argmax(theta[-1]))
    return MemberEnd(hinge, step, disp, 1e3 * theta[:, about], 1e3 * strain)


def pushover_model(ctx: FeatureContext) -> tuple[Path, dict[str, Any]]:
    """The fibre model of the pushover, whether it has been run or not."""
    for folder in ("08 FEM", "08 Analysis"):
        path = ctx.path(f"{folder}/pushover.osmodel")
        if path is not None and path.is_file():
            try:
                return path, display._load(path)
            except (OSError, ValueError) as error:
                raise FeatureInputError(f"The pushover model cannot be read: {error}") from error
    raise FeatureInputError(
        "The project has no pushover model. Switch the pushover on in Project Settings "
        "(Analysis model, Pushover), then derive the model again; its members need bars."
    )


def pushover_runs(ctx: FeatureContext, wanted: str = "") -> list[PushoverRun]:
    """The pushovers of the last run (only the one called ``wanted``, when given)."""
    path, model = pushover_model(ctx)
    out = path.with_name("pushover.results")
    if not (out / "manifest.json").is_file():
        raise FeatureInputError(
            "The pushover has not been run. Use Run All, or open 08 FEM/pushover.osmodel and "
            "run its analysis."
        )
    if display.results_stale(out, path):
        raise FeatureInputError("The pushover model changed after it was run. Run it again.")
    analyses = {int(a["id"]): a for a in model.get("analyses", [])}
    evaluated = {r["key"]: r for r in acceptance.pushover_results(out, path)}
    runs = []
    for entry in load_manifest(out)["cases"]:
        found = evaluated.get(f"case:{entry['case_id']}")
        if found is None:
            continue
        analysis = analyses[int(entry["case_id"])]
        results = story_response.load_cached(entry, out)
        d, v = pushover_target.capacity_curve(analysis, results)
        if len(d) < 2:
            continue
        runs.append(
            PushoverRun(
                label=str(found["label"]),
                analysis=analysis,
                model=model,
                path=path,
                results=results,
                disp=1e3 * d,
                shear=1e-3 * v,
                target=found["target"],
                acceptance=found["acceptance"],
            )
        )
    if not runs:
        raise FeatureInputError("The last pushover gave no curve: it stopped at its first step.")
    name = wanted.strip().lower()
    if not name:
        return runs
    kept = [r for r in runs if name in (r.code.lower(), r.label.lower(), r.direction.lower())]
    if not kept:
        names = ", ".join(r.code for r in runs)
        raise FeatureInputError(f"No pushover is called '{wanted.strip()}'. There are: {names}.")
    return kept


def pushover_run(ctx: FeatureContext, values: dict[str, Any]) -> PushoverRun:
    """The pushover of the window's case field; without one the first."""
    return pushover_runs(ctx, str(values.get("case") or ""))[0]


def need_target(run: PushoverRun) -> float:
    """The target displacement [mm], refused when the engine gives none."""
    if run.target_mm is None:
        raise FeatureInputError(
            f"{run.label}: no target displacement: {run.target.get('reason', '')}."
        )
    return run.target_mm


def warnings(runs: list[PushoverRun]) -> list[str]:
    return [w for run in runs for w in run.warnings]


# ───────────────────────────── members, storeys, limits ─────────────────────────────


def site_settings(ctx: FeatureContext) -> Any:
    """The project settings the analysis uses, with the site class of the soil report. Settings
    that cannot be read are refused: the defaults are another site and another code pack."""
    if ctx.root is None:
        return ctx.settings()
    found = acceptance.analysis_settings(ctx.root / "08 FEM" / "pushover.osmodel")
    if found is None and ctx.raw("settings") is not None:
        raise FeatureInputError(
            "The project settings cannot be read, so the site and the code pack are not known. "
            "Open Project Settings and correct them."
        )
    return found or ctx.settings()


CHECK_COLUMNS = [
    ("case", "Case"),
    ("member", "Member"),
    ("end", "End"),
    ("component", "Component"),
    ("measure", "Checked"),
    ("demand", "Demand"),
    ("limit", "Limit"),
    ("unit", "Unit"),
    ("ratio", "Demand/limit"),
    ("state", "State"),
    ("ok", "OK"),
]
_MEASURES = {
    "plasticRotation": ("Plastic rotation", "mrad", 1e3),
    "chordRotation": ("Chord rotation", "mrad", 1e3),
    "drift": ("Storey drift", "‰", 1e3),
    "yieldMultiple": ("Plastic rotation", "× yield", 1.0),
    "axialMultiple": ("Plastic axial deformation", "× yield", 1.0),
}


def performance_levels(ctx: FeatureContext) -> list[tuple[str, str]]:
    """(id, name) of the performance levels of the code pack; none when it has one limit only."""
    with in_force(ctx.root):
        rule, tables = acceptance.table(), hinges.table()
    if rule is None or tables is None or rule.method != "hingeRotation":
        return []
    return [(lv.id, lv.label or lv.id) for lv in tables.levels]


def member_checks(
    ctx: FeatureContext, run: PushoverRun, step: int, level: str = ""
) -> list[dict[str, Any]]:
    """Every member of ``run`` at ``step`` against the code pack's limits, the worst first: its
    hinges against ``level`` (default: the level the pack checks), or the governing fibre of its
    end sections where the pack limits the strains. ``ok`` is None where the pack has no limit."""
    site_settings(ctx)
    with in_force(ctx.root):
        rule = acceptance.table()
        if rule is None:
            raise FeatureInputError("The code pack in force has no limits for a pushover.")
        if rule.method != "hingeRotation":
            method = acceptance.METHODS.get(rule.method)
            if method is None:
                raise FeatureInputError(f"The acceptance method '{rule.method}' is not known.")
            raw = method(run.model, run.results, step, rule)
            return _strain_rows(run, step, raw)
        reference = {**run.target, "available": True, "targetStep": run.judged}
        raw = hinges.evaluate_rows_at(run.model, run.results, reference, step, run.path)
        tables = hinges.table()
        hazards = run.target.get("hazards") or []
        main = (
            hazards[0]["level"]
            if hazards
            else hinges.checked_level([lv.id for lv in tables.levels], rule)
        )
        return _hinge_rows(run, raw, tables.components, level or main)


def _places(run: PushoverRun) -> dict[tuple[int, str], str]:
    """Where an end (i or j) of every analysis element of the hinged members is: an end of the
    member for its first and last element only, else inside it; a wall by its storey segment."""
    names = {int(e["id"]): str(e.get("name") or e["id"]) for e in run.model["elements"]}
    hinged = [e.hinge for e in run.ends]
    found = {}
    for hinge in hinged:
        wall = hinge.component in ("rcWall", "rcWallShear")
        for element in hinge.elements:
            for end, side in (("i", "base"), ("j", "top")):
                found[element, end] = (
                    f"{side} of {names[element]}" if wall else f"inside, {names[element]} {end}"
                )
    for hinge in hinged:
        if hinge.end in ("i", "j"):
            found[hinge.element, "i" if hinge.store == "start" else "j"] = hinge.end
    return found


def _strain_rows(run: PushoverRun, step: int, raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A wall has a hinge per storey segment (W1, W1#2); its row is of the whole wall.
    yielded = {e.hinge.member.split("#")[0] for e in run.yielded(step)}
    component = {e.hinge.member.split("#")[0]: e.hinge.component for e in run.ends}
    places = _places(run)
    rows = []
    for r in raw:
        kind = component.get(r["member"], "")
        rows.append(
            {
                "case": run.code,
                "member": r["member"],
                "end": places.get((r["element"], r["end"]), r["end"]),
                "component": COMPONENT.get(kind, kind),
                "measure": f"Strain, {acceptance.FIBRE_LABELS.get(r['fibre'], r['fibre'])}",
                "demand": 1e3 * r["strain"],
                "limit": 1e3 * r["limit"],
                "unit": "‰",
                "ratio": r["ratio"],
                "state": "over the limit"
                if not r["ok"]
                else ("yielded" if r["member"] in yielded else "elastic"),
                "ok": r["ok"],
            }
        )
    return rows


def _hinge_rows(
    run: PushoverRun, raw: list[dict[str, Any]], components: dict[str, Any], level: str
) -> list[dict[str, Any]]:
    rows = []
    for r in raw:
        rule = components.get(r["component"])
        name, unit, factor = _MEASURES[rule.deformation] if rule else ("", "", 1.0)
        limit = ratio = ok = None
        if r["covered"]:
            limit = r["limits"].get(level)
            if limit:
                ratio, ok = r["demand"] / limit, r["demand"] <= limit * (1 + 1e-9)
            else:  # the level accepts no deformation
                ratio, ok = (0.0, True) if r["demand"] <= 0 else (None, False)
        rows.append(
            {
                "case": run.code,
                "member": r["member"],
                "end": r["end"],
                "component": COMPONENT.get(r["component"], r["component"]),
                "measure": name,
                "demand": factor * r["demand"],
                "limit": None if limit is None else factor * limit,
                "unit": unit,
                "ratio": ratio,
                "state": r.get("state") or "not covered",
                "ok": ok,
            }
        )
    order = {False: 0, True: 1, None: 2}
    return sorted(rows, key=lambda r: (order[r["ok"]], -(r["ratio"] or 0.0)))


def check_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and the governing member of :func:`member_checks` rows."""
    checked = [r for r in rows if r["ok"] is not None]
    worst = max(checked, key=lambda r: (r["ratio"] is None, r["ratio"] or 0.0), default=None)
    return {
        "checked": len(checked),
        "failed": sum(1 for r in checked if not r["ok"]),
        "notCovered": len(rows) - len(checked),
        "worstRatio": worst["ratio"] if worst else None,
        "worstMember": f"{worst['member']} {worst['end']} ({worst['case']})"
        if worst and worst["ratio"] != 0
        else None,
    }


def passes(
    runs: list[PushoverRun], rows: list[dict[str, Any]], every_hazard: bool = True
) -> bool | None:
    """Whether the checked members hold; None (not False) when nothing can say so: a push that
    ended before its target displacement, or no member with a limit. ``every_hazard``: also at
    the other hazard levels of the code pack; False for rows of one member or one level only."""
    others = [h.get("ok") for run in runs for h in run.other_hazards] if every_hazard else []
    if any(r["ok"] is False for r in rows) or False in others:
        return False
    if not all(run.reached for run in runs) or all(r["ok"] is None for r in rows):
        return None
    return None if None in others else True


def storey_drifts(run: PushoverRun, step: int) -> list[dict[str, Any]]:
    """The largest drift of every storey along the push at ``step``, bottom up, from the state
    under gravity."""
    levels = story_response.storey_levels(run.model, run.path)
    names = {round(lv["z"], 3): lv["name"] for lv in levels}
    moved = {
        n: np.asarray(u, dtype=float)[step] - np.asarray(u, dtype=float)[0]
        for n, u in run.results.node_disp.items()
    }
    return [
        {
            "case": run.code,
            "storey": names.get(round(r["to"], 3), f"{r['to']:g} m"),
            "fromM": r["from"],
            "toM": r["to"],
            "driftPct": 100 * r["drift"],
        }
        for r in second_order.storey_drifts(run.model, moved, run.axis, [lv["z"] for lv in levels])
    ]


DRIFT_COLUMNS = [
    ("case", "Case"),
    ("storey", "Storey"),
    ("fromM", "From", "m"),
    ("toM", "To", "m"),
    ("driftPct", "Drift", "%"),
]


def worst_storey(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise FeatureInputError("The pushover model has no storeys to work out a drift from.")
    return max(rows, key=lambda r: r["driftPct"])


def storey_mechanism_rows(run: PushoverRun, step: int) -> list[dict[str, Any]]:
    """Per storey its drift and the yielded ends of its columns and walls and of the beams of
    its upper floor. ``mechanism``: every column and wall has yielded at each of its ends."""
    coords = {int(n["id"]): float(n["coords"][2]) for n in run.model["nodes"]}
    rows = storey_drifts(run, step)
    for row in rows:
        columns, beams = [], []
        for e in run.ends:
            near, far = coords[e.hinge.near], coords[e.hinge.far]
            if e.vertical:
                # A wall split over its height counts with the segment that stands on the floor.
                if min(near, far) < row["fromM"] + 0.05 < max(near, far):
                    columns.append(e)
            elif abs(max(near, far) - row["toM"]) < 0.05:
                beams.append(e)
        row["columnEnds"], row["beamEnds"] = len(columns), len(beams)
        row["columnYielded"] = sum(1 for e in columns if 0 <= e.step <= step)
        row["beamYielded"] = sum(1 for e in beams if 0 <= e.step <= step)
        row["mechanism"] = bool(columns) and row["columnYielded"] == len(columns)
    return rows


MECHANISM_COLUMNS = [
    *DRIFT_COLUMNS,
    ("columnYielded", "Column and wall ends yielded"),
    ("columnEnds", "of"),
    ("beamYielded", "Beam ends yielded"),
    ("beamEnds", "of"),
    ("mechanism", "Storey mechanism"),
]


MEMBER = text("memberId", "Member", "", help="Empty: every member.")


def of_member(rows: list[Any], wanted: str, name: Any = lambda row: row["member"]) -> list[Any]:
    """The rows of the member asked for; every row without one. An unknown member is refused."""
    member = wanted.strip().lower()
    if not member:
        return rows
    # A wall has one hinge per storey segment, named after the wall and the segment.
    kept = [r for r in rows if member in (name(r).lower(), name(r).lower().split("#")[0])]
    if not kept:
        raise FeatureInputError(
            f"The pushover has no hinge on a member called '{wanted.strip()}'. Use a beam, column, "
            "brace or wall of the model."
        )
    return kept


def drift_levels(values: dict[str, Any]) -> dict[str, float]:
    """The IO, LS and CP drift limits of :data:`DRIFT_FIELDS`, in rising order."""
    limits = {"IO": values["ioDrift"], "LS": values["lsDrift"], "CP": values["cpDrift"]}
    if list(limits.values()) != sorted(limits.values()):
        raise FeatureInputError("The drift limits must rise from IO to LS to CP.")
    return limits


def drift_level(drift: float, limits: dict[str, float]) -> str:
    return next((k for k, v in limits.items() if drift <= v), "over CP")


DRIFT_FIELDS = [
    number("ioDrift", "IO drift limit", 0.01, min=0.001, max=0.2),
    number("lsDrift", "LS drift limit", 0.02, min=0.001, max=0.2),
    number("cpDrift", "CP drift limit", 0.04, min=0.001, max=0.2),
]
DRIFT_NOTE = "The drift limits are entered here; they are not values of the code pack."
LEVEL_NAMES = {"IO": "Immediate Occupancy", "LS": "Life Safety", "CP": "Collapse Prevention"}


def site_spectrum(
    ctx: FeatureContext, damping: float | None = None
) -> tuple[Any, dict[str, float], Any]:
    """(Sa(T) [g], the corner periods, the pack's pushover table) of the site, unreduced, as the
    target displacement reads it. Call the spectrum with the pack in force."""
    rule = pushover_target.table()
    if rule is None:
        raise FeatureInputError("The code pack in force does not cover pushover analysis.")
    settings = site_settings(ctx)
    if damping is not None:
        settings = settings.model_copy(deep=True)
        settings.seismic.damping = damping
    try:
        sa, corners = pushover_target.spectrum_of(settings, rule.targetDisplacement)
    except (ValueError, KeyError) as error:
        raise FeatureInputError(f"No spectrum for the site: {error}.") from error
    return sa, corners, rule


def damping_factor(ctx: FeatureContext, beta: float) -> tuple[float, str]:
    """The reduction B of the spectrum at the damping ratio ``beta`` and where it is from."""
    with in_force(ctx.root):
        rule = pushover_target.table()
    linear = getattr(getattr(rule, "targetDisplacement", None), "linearization", None)
    if linear is not None:
        return pushover_target.damping_reduction(100 * beta, linear), "From the code pack in force."
    return 4.0 / (5.6 - math.log(100 * beta)), (
        "The code pack in force gives no reduction for damping: the general formula "
        "B = 4 / (5.6 - ln β[%]) is used."
    )


def curve_input(
    ctx: FeatureContext, values: dict[str, Any], key: str = "curvePairs"
) -> tuple[np.ndarray, np.ndarray, PushoverRun | None]:
    """(displacement [mm], shear [kN], the run) of a curve field: the points entered, else the
    curve of the last pushover."""
    if str(values[key]).strip():
        points = parse_pairs(values[key], "Capacity curve")
        return np.array([p[0] for p in points]), np.array([p[1] for p in points]), None
    run = pushover_run(ctx, values)
    return run.disp, run.shear, run


CURVE = text(
    "curvePairs",
    "Capacity curve (disp_mm, shear_kN pairs)",
    "",
    help="Such as 0,0; 10,250; 25,480. Empty: the curve of the last pushover.",
)


def bilinear_window(
    ctx: FeatureContext, values: dict[str, Any]
) -> tuple[dict[str, float], list[str]]:
    """The equal-energy bilinear curve (kN, mm, kN/m) of the curve and target of the fields,
    with its notes; a target of 0 is the target displacement of the run."""
    d, v, run = curve_input(ctx, values)
    target = float(values["targetDispMm"])
    notes = []
    if target <= 0:
        if run is None:
            raise FeatureInputError("Enter the target displacement of the curve entered.")
        target = need_target(run)
    if target > d[-1] * (1 + 1e-9):
        notes.append(
            f"The curve ends at {d[-1]:.1f} mm, before the target of {target:.1f} mm: the fit "
            "goes to its end."
        )
        target = float(d[-1])
    with in_force(ctx.root):
        rule = pushover_target.table()
    share = getattr(getattr(rule, "targetDisplacement", None), "bilinearFitShare", None) or 0.6
    fit = pushover_target.bilinear_fit(d, v, target, share)
    notes.insert(0, f"{run.label}." if run else "The curve entered.")
    notes.append(f"Equal areas; the first line meets the curve at {share:g} Vy.")
    if fit["elastic"]:
        notes.append("The curve is straight up to this displacement: nothing has yielded.")
    return {
        "vyKn": fit["Vy"],
        "dyMm": fit["dy"],
        "keKnPerM": 1e3 * fit["Ke"],
        "vtKn": fit["Vt"],
        "targetDispMm": target,
    }, notes


def overstrength_rows(ctx: FeatureContext, values: dict[str, Any], key: str) -> list[dict]:
    """Peak shear over the design base shear per pushover: the shear entered in ``key``, else the
    model's static earthquake in the direction of the push."""
    rows = []
    for run in pushover_runs(ctx, str(values.get("case") or "")):
        design = float(values[key]) or run.design_shear
        if design <= 0:
            raise FeatureInputError(
                f"The model has no static earthquake in {run.direction}: enter the design shear."
            )
        rows.append(
            {
                "case": run.code,
                "designShearKn": design,
                "peakPushoverKn": float(run.shear[run.peak]),
                "dispAtPeakMm": float(run.disp[run.peak]),
                "overstrengthOmega": float(run.shear[run.peak]) / design,
            }
        )
    return rows


OVERSTRENGTH_COLUMNS = [
    ("case", "Case"),
    ("designShearKn", "V design", "kN"),
    ("peakPushoverKn", "V max", "kN"),
    ("dispAtPeakMm", "Δ at V max", "mm"),
    ("overstrengthOmega", "V max / V design"),
]
DESIGN_SHEAR_HELP = "0: the base shear of the static earthquake of the model."


def target_rows(runs: list[PushoverRun]) -> list[dict[str, Any]]:
    """Per pushover its curve, target displacement and whether the push went far enough."""
    rows = []
    for run in runs:
        t = run.target if run.target_mm is not None else {}
        rows.append(
            {
                "case": run.code,
                "steps": run.last,
                "maxShearKn": float(run.shear[run.peak]),
                "dispAtPeakMm": float(run.disp[run.peak]),
                "maxDispMm": float(run.disp[-1]),
                "roofDriftPct": run.drift(run.last),
                "vyKn": t["Vy"] / 1e3 if t else None,
                "dyMm": t["dy"] * 1e3 if t else None,
                "teS": t["Te"] if t else None,
                "targetMm": run.target_mm,
                "shearAtTargetKn": float(np.interp(run.target_mm, run.disp, run.shear))
                if run.reached
                else None,
                "reached": run.reached,
                "failed": run.acceptance.get("failed"),
                "membersOk": run.acceptance.get("ok"),
            }
        )
    return rows


TARGET_COLUMNS = [
    ("case", "Case"),
    ("steps", "Steps"),
    ("maxShearKn", "V max", "kN"),
    ("dispAtPeakMm", "Δ at V max", "mm"),
    ("maxDispMm", "Δ last", "mm"),
    ("roofDriftPct", "Roof drift", "%"),
    ("vyKn", "Vy", "kN"),
    ("dyMm", "Δy", "mm"),
    ("teS", "Te", "s"),
    ("targetMm", "Target δt", "mm"),
    ("shearAtTargetKn", "V at δt", "kN"),
    ("reached", "δt reached"),
    ("failed", "Members failed"),
    ("membersOk", "Members OK"),
]


# ───────────────────────────── drawings and texts ─────────────────────────────


def markdown(columns: list[tuple], rows: list[dict[str, Any]]) -> list[str]:
    """A Markdown table of a window's columns and rows."""

    def cell(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, bool | np.bool_):
            return "yes" if value else "no"
        return (
            f"{value:.4g}"
            if isinstance(value, float) and abs(value) < 100
            else (f"{value:.1f}" if isinstance(value, float) else str(value))
        )

    heads = [f"{c[1]} [{c[2]}]" if len(c) > 2 else c[1] for c in columns]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r.get(c[0])) for c in columns) + " |" for r in rows]
    return lines


def curve_svg(run: PushoverRun) -> str:
    """The capacity curve with its axes, bilinear fit, first yield, peak and target."""
    bilinear = [(1e3 * d, v / 1e3) for d, v in run.target.get("bilinear") or []]
    target = run.target_mm
    dmax = 1.08 * max(float(run.disp.max()), target or 0.0)
    vmax = 1.12 * max(float(run.shear.max()), *(v for _, v in bilinear), 1e-9)

    def x(d: float) -> float:
        return 70 + d / dmax * 500

    def y(v: float) -> float:
        return 330 - v / vmax * 290

    def line(points: list[tuple[float, float]], style: str) -> str:
        joined = " ".join(f"{x(d):.1f},{y(v):.1f}" for d, v in points)
        return f'<polyline fill="none" {style} points="{joined}"/>'

    def label(px: float, py: float, words: str, anchor: str = "start") -> str:
        return f'<text x="{px:.1f}" y="{py:.1f}" text-anchor="{anchor}">{words}</text>'

    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 380" width="600" height="380" '
            'font-family="sans-serif" font-size="11" fill="#1f2937">'
        ),
        '<rect width="600" height="380" fill="#ffffff"/>',
        label(70, 22, f"{run.label}: base shear against roof displacement"),
    ]
    for k in range(6):
        d, v = dmax * k / 5, vmax * k / 5
        parts += [
            f'<line x1="70" x2="570" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/>',
            label(64, y(v) + 4, f"{v:.0f}", "end"),
            label(x(d), 346, f"{d:.0f}", "middle"),
        ]
    parts += [
        '<path d="M70 40V330H570" fill="none" stroke="#1f2937"/>',
        label(320, 366, "Roof displacement [mm]", "middle"),
        (
            '<text transform="translate(18 185) rotate(-90)" text-anchor="middle">Base shear [kN]'
            "</text>"
        ),
    ]
    if bilinear:
        parts.append(line(bilinear, 'stroke="#6b7280" stroke-dasharray="5 4"'))
    parts.append(
        line(list(zip(run.disp, run.shear, strict=True)), 'stroke="#1d4ed8" stroke-width="2"')
    )
    if target is not None:
        parts += [
            (
                f'<line x1="{x(target):.1f}" x2="{x(target):.1f}" y1="40" y2="330" stroke="#b45309" '
                'stroke-dasharray="2 3"/>'
            ),
            label(x(target) - 4, 50, f"target {target:.1f} mm", "end"),
        ]
    marks = [(float(run.disp[run.peak]), float(run.shear[run.peak]), "peak")]
    first = min((e.disp for e in run.ends if e.step >= 0), default=None)
    if first is not None:
        marks.append((first, float(np.interp(first, run.disp, run.shear)), "first yield"))
    for d, v, words in marks:
        parts += [
            f'<circle cx="{x(d):.1f}" cy="{y(v):.1f}" r="3.5" fill="#b91c1c"/>',
            label(x(d) - 6, y(v) - 7, f"{words}: {v:.0f} kN", "end" if x(d) > 200 else "start"),
        ]
    return "\n".join([*parts, "</svg>"]) + "\n"


def curve_rows(run: PushoverRun) -> list[dict[str, Any]]:
    """Every step of the curve; the shear at the target is told by the ``mark``."""
    marks: dict[int, list[str]] = {0: ["gravity"], run.peak: ["peak"]}
    yields = [e.step for e in run.ends if e.step >= 0]
    if yields:
        marks.setdefault(min(yields), []).append("first yield")
    if run.reached:
        marks.setdefault(run.judged, []).append("target reached")
    return [
        {
            "case": run.code,
            "step": i,
            "dispMm": float(d),
            "roofDriftPct": run.drift(i),
            "baseShearKn": float(v),
            "mark": ", ".join(marks.get(i, [])),
        }
        for i, (d, v) in enumerate(zip(run.disp, run.shear, strict=True))
    ]


CURVE_COLUMNS = [
    ("case", "Case"),
    ("step", "Step"),
    ("dispMm", "Roof Δ", "mm"),
    ("roofDriftPct", "Roof drift", "%"),
    ("baseShearKn", "Base shear V", "kN"),
    ("mark", "Mark"),
]


@feature(
    "femCapacity.capacityCurve",
    "Capacity Curve",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def capacity_curve(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Base shear against roof displacement of a pushover, every step, with its target."""
    runs = pushover_runs(ctx)
    run = pushover_run(ctx, values)
    return result(
        summary={
            "case": run.label,
            "pushoverCases": len(runs),
            "steps": run.last,
            "maxBaseShearKn": float(run.shear[run.peak]),
            "dispAtPeakMm": float(run.disp[run.peak]),
            "maxDispMm": float(run.disp[-1]),
            "targetDispMm": run.target_mm,
        },
        tables=[table(f"Capacity curve, {run.label}", CURVE_COLUMNS, curve_rows(run))],
        notes=["Displacements are measured from the state under gravity (step 0)."],
        problems=run.warnings,
    )


@feature(
    "femCapacity.demandSpectrum",
    "Demand Spectrum",
    part="fem",
    fields=[number("damping", "Effective viscous damping", 0.05, min=0.02, max=0.40)],
    requires_project=True,
)
def demand_spectrum(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The site's unreduced spectrum as acceleration against displacement (Sa, Sd)."""
    with in_force(ctx.root):
        sa, corners, _ = site_spectrum(ctx, values["damping"])
        periods = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0}
        periods |= {round(t, 4) for t in corners.values() if t and 0 < t <= 6}
        rows = [
            {"periodS": t, "saG": sa(t), "sdMm": 1e3 * sa(t) * G * (t / (2 * math.pi)) ** 2}
            for t in sorted(periods)
        ]
    return result(
        summary={
            "damping": values["damping"],
            "peakSaG": max(r["saG"] for r in rows),
            **{f"{k.lower()}S": v for k, v in corners.items() if v},
        },
        tables=[
            table(
                "Demand spectrum (Sa against Sd)",
                [("periodS", "T", "s"), ("sdMm", "Sd", "mm"), ("saG", "Sa", "g")],
                rows,
            )
        ],
        notes=[
            (
                "The spectrum the target displacement is read from: of the site, not divided by a "
                "response factor. Sd = Sa·g·(T/2π)²."
            )
        ],
    )


@feature(
    "femCapacity.performancePoint",
    "Performance Point",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def performance_point(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The target displacement of a pushover by the method of the code pack, with its factors."""
    run = pushover_run(ctx, values)
    target = need_target(run)
    t = run.target
    shown = [
        ("Target displacement δt", target, "mm"),
        ("Effective yield shear Vy", t["Vy"] / 1e3, "kN"),
        ("Yield displacement Δy", t["dy"] * 1e3, "mm"),
        ("Effective stiffness Ke", t["Ke"] / 1e3, "kN/m"),
        ("Period of the first increment T1", t["T1"], "s"),
        ("Effective period Te", t["Te"], "s"),
        ("Spectral acceleration Sa(Te)", t["Sa"], "g"),
        ("Seismic weight W", t["W"] / 1e3, "kN"),
    ]
    factors = ("C0", "C1", "C2", "Rd", "mu", "beta", "B", "M", "qu")
    names = {"mu": "Ductility or strength ratio μ", "beta": "Effective damping", "qu": "qu"}
    units = {"beta": "%"}
    shown += [(names.get(k, k), t[k], units.get(k, "-")) for k in factors if t.get(k) is not None]
    tables = [
        table(
            f"Performance point, {run.label}",
            [("metric", "Quantity"), ("value", "Value"), ("unit", "Unit")],
            [{"metric": a, "value": b, "unit": c} for a, b, c in shown],
        )
    ]
    if t.get("hazards"):
        checks = {h["id"]: h for h in run.acceptance.get("hazards") or []}
        tables.append(
            table(
                "Hazard levels",
                [
                    ("hazard", "Hazard"),
                    ("level", "Performance level"),
                    ("targetMm", "δt", "mm"),
                    ("reached", "Reached"),
                    ("failed", "Hinges failed"),
                    ("ok", "OK"),
                ],
                [
                    {
                        "hazard": h["label"] or h["id"],
                        "level": h["level"],
                        "targetMm": 1e3 * h["target"],
                        "reached": h["targetStep"] is not None,
                        "failed": checks.get(h["id"], {}).get("failed"),
                        "ok": checks.get(h["id"], {}).get("ok"),
                    }
                    for h in t["hazards"]
                ],
            )
        )
    return result(
        summary={
            "case": run.label,
            "targetDispMm": target,
            "targetReached": run.reached,
            "baseShearAtTargetKn": float(np.interp(target, run.disp, run.shear))
            if run.reached
            else None,
            "effectiveYieldKn": t["Vy"] / 1e3,
            "yieldDispMm": t["dy"] * 1e3,
        },
        tables=tables,
        notes=[str(c) for c in dict.fromkeys(t["clauses"].values()) if c],
        problems=run.warnings,
    )


@feature(
    "femCapacity.storeyMechanism",
    "Storey Mechanism",
    part="fem",
    fields=[CASE, STEP],
    requires_project=True,
)
def storey_mechanism(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Drift and yielded member ends of every storey, and the storeys whose columns all yielded."""
    run = pushover_run(ctx, values)
    step = run.step_of(values["step"])
    rows = storey_mechanism_rows(run, step)
    worst = worst_storey(rows)
    formed = [r["storey"] for r in rows if r["mechanism"]]
    return result(
        summary={
            "case": run.label,
            "at": run.where(step),
            "roofDispMm": float(run.disp[step]),
            "storeys": len(rows),
            "maxDriftPct": worst["driftPct"],
            "worstStorey": worst["storey"],
            "storeyMechanism": ", ".join(formed) or "none",
        },
        tables=[table(f"Storeys at {run.where(step)}, {run.label}", MECHANISM_COLUMNS, rows)],
        notes=[
            (
                "A storey mechanism needs every column and wall of the storey yielded at each of its "
                "ends. Drifts are measured from the state under gravity."
            )
        ],
        problems=run.warnings,
    )


@feature(
    "femCapacity.collapseCheck",
    "Collapse Check",
    part="fem",
    fields=[
        number(
            "dropLimitPct",
            "Max allowable post-peak strength drop",
            20.0,
            unit="%",
            min=1.0,
            max=50.0,
        ),
        CASES,
    ],
    requires_project=True,
)
def collapse_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The loss of base shear after the peak, and whether the push went as far as it must."""
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        t = run.target if run.target_mm is not None else {}
        after = run.shear[run.peak :]
        peak = float(run.shear[run.peak])
        drop = 100 * (peak - float(after.min())) / peak if peak > 0 else 0.0
        far = bool(t.get("reached")) and run.reached
        no_drop = t.get("noDrop")
        failed = drop > values["dropLimitPct"] or no_drop is False
        rows.append(
            {
                "case": run.code,
                "peakShearKn": peak,
                "finalShearKn": float(run.shear[-1]),
                "dropPct": drop,
                "limitPct": values["dropLimitPct"],
                "pushedMm": float(run.disp[-1]),
                "requiredMm": 1e3 * t["required"] if t else None,
                "noDrop": no_drop,
                "ok": False if failed else (True if far else None),
            }
        )
    worst = max(rows, key=lambda r: r["dropPct"])
    states = [r["ok"] for r in rows]
    return result(
        summary={
            "case": worst["case"],
            "peakShearKn": worst["peakShearKn"],
            "strengthDropPct": worst["dropPct"],
            "passes": False if False in states else (None if None in states else True),
        },
        tables=[
            table(
                "Strength after the peak",
                [
                    ("case", "Case"),
                    ("peakShearKn", "V peak", "kN"),
                    ("finalShearKn", "V last", "kN"),
                    ("dropPct", "Drop", "%"),
                    ("limitPct", "Limit", "%"),
                    ("pushedMm", "Pushed to", "mm"),
                    ("requiredMm", "Must reach", "mm"),
                    ("noDrop", "No drop to the target"),
                    ("ok", "OK"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "The drop limit is entered here. How far to push and the rule against a drop before "
                "the target come from the code pack. A push that ended early is not judged OK."
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.pushoverReport",
    "Pushover Report",
    part="fem",
    fields=[],
    requires_project=True,
)
def pushover_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write the curves, target displacements, storey drifts and member checks to Markdown."""
    runs = pushover_runs(ctx)
    rows = target_rows(runs)
    lines = ["# Pushover assessment", "", *markdown(TARGET_COLUMNS, rows)]
    for run in runs:
        checks = member_checks(ctx, run, run.judged)
        found = check_summary(checks)
        lines += [
            "",
            f"## {run.label}",
            "",
            (
                f"Members and storeys at {run.where(run.judged)} "
                f"(roof {run.disp[run.judged]:.1f} mm, base shear {run.shear[run.judged]:.0f} kN)."
            ),
            "",
            *markdown(MECHANISM_COLUMNS, storey_mechanism_rows(run, run.judged)),
            "",
            f"{found['failed']} of {found['checked']} checks are over their limits.",
            "",
            *markdown(CHECK_COLUMNS, checks),
        ]
        lines += ["", *(f"- {w}" for w in run.warnings)] if run.warnings else []
    path = export_fem_file(ctx, "pushover-report.md", "\n".join(lines) + "\n")
    return result(
        summary={"casesReported": len(rows), "reportPath": str(path)},
        tables=[table("Pushover report", TARGET_COLUMNS, rows)],
        notes=[f"Report written to {path}"],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.exportCurves",
    "Export Curves",
    part="fem",
    fields=[text("filename", "CSV filename", "pushover-capacity-curves.csv")],
    requires_project=True,
)
def export_curves(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export every step of every capacity curve to CSV."""
    runs = pushover_runs(ctx)
    rows = [row for run in runs for row in curve_rows(run)]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["case", "step", "disp_mm", "shear_kN"])
    w.writerows([r["case"], r["step"], r["dispMm"], r["baseShearKn"]] for r in rows)
    name = values["filename"].strip() or "pushover-capacity-curves.csv"
    path = export_fem_file(ctx, name, buf.getvalue())
    return result(
        summary={"casesExported": len(runs), "points": len(rows), "exportPath": str(path)},
        tables=[table("Exported capacity curves", CURVE_COLUMNS, rows)],
        notes=[f"Capacity curves exported to {path}"],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.hingeSchedule",
    "Hinge Schedule",
    part="fem",
    fields=[CASE, STEP],
    requires_project=True,
)
def hinge_schedule(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Every member end of the pushover with its first yield and its rotation at a step."""
    run = pushover_run(ctx, values)
    step = run.step_of(values["step"])
    rows = [
        {
            "hinge": e.label,
            "member": e.hinge.member,
            "end": e.hinge.end,
            "component": COMPONENT.get(e.hinge.component, e.hinge.component),
            "yieldStep": e.step if e.step >= 0 else None,
            "yieldDispMm": e.disp if e.step >= 0 else None,
            "rotationMrad": float(e.rotation[min(step, len(e.rotation) - 1)]),
            "strainPermil": float(e.strain[min(step, len(e.strain) - 1)]),
            "yielded": 0 <= e.step <= step,
        }
        for e in run.ends
    ]
    rows.sort(key=lambda r: (not r["yielded"], -r["rotationMrad"]))
    return result(
        summary={
            "case": run.label,
            "at": run.where(step),
            "assignedHinges": len(rows),
            "yielded": sum(1 for r in rows if r["yielded"]),
        },
        tables=[
            table(
                f"Hinges at {run.where(step)}, {run.label}",
                [
                    ("hinge", "Hinge"),
                    ("member", "Member"),
                    ("end", "End"),
                    ("component", "Component"),
                    ("yielded", "Yielded"),
                    ("yieldStep", "First yield at step"),
                    ("yieldDispMm", "Roof Δ at yield", "mm"),
                    ("rotationMrad", "Chord rotation", "mrad"),
                    ("strainPermil", "Steel strain", "‰"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Yield: the first bar of the end section reaches its yield strain in tension (steel "
                "shapes: any fibre). Hinge States checks the limits."
            )
        ],
        problems=run.warnings,
    )


@feature(
    "femCapacity.demandCurve",
    "Demand Curve",
    part="fem",
    fields=[
        number(
            "effectiveMassKg",
            "Effective first-mode mass M* (0 = of the run)",
            0.0,
            unit="kg",
            min=0.0,
        ),
        CASE,
    ],
    requires_project=True,
)
def demand_curve(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The capacity curve as a capacity spectrum beside the site's demand at the same period."""
    run = pushover_run(ctx, values)
    w, phi = np.asarray(run.first["weights"]), np.asarray(run.first["shape"])
    c0 = run.first["C0"]
    effective = float(np.sum(w * phi) ** 2 / np.sum(w * phi**2)) / 1e3  # kN
    if values["effectiveMassKg"] > 0:
        effective = values["effectiveMassKg"] * G / 1e3
    rows = []
    with in_force(ctx.root):
        sa, _, _ = site_spectrum(ctx)
        for i in range(1, run.last + 1):
            sd, cap = float(run.disp[i]) / c0, float(run.shear[i]) / effective
            period = 2 * math.pi * math.sqrt(sd / 1e3 / (cap * G)) if cap > 0 and sd > 0 else None
            demand = sa(period) if period else None
            rows.append(
                {
                    "step": i,
                    "sdMm": sd,
                    "saG": cap,
                    "periodS": period,
                    "demandG": demand,
                    "ratio": cap / demand if demand else None,
                }
            )
    crossing = next((r for r in rows if r["ratio"] and r["ratio"] >= 1), None)
    return result(
        summary={
            "case": run.label,
            "points": len(rows),
            "peakSaG": max(r["saG"] for r in rows),
            "effectiveMassKg": effective * 1e3 / G,
            "participationC0": c0,
            "meetsElasticDemandAtStep": crossing["step"] if crossing else None,
        },
        tables=[
            table(
                f"Capacity spectrum and elastic demand, {run.label}",
                [
                    ("step", "Step"),
                    ("sdMm", "Sd", "mm"),
                    ("saG", "Sa capacity", "g"),
                    ("periodS", "Secant period", "s"),
                    ("demandG", "Sa demand", "g"),
                    ("ratio", "Capacity/demand"),
                ],
                rows,
            )
        ],
        notes=[
            (
                "Sd = Δ/C0 and Sa = V/(M*·g), with C0 and M* of the shape of the first increment. "
                "The demand is the site's elastic spectrum, not reduced for damping; Performance "
                "Point gives the target by the method of the code pack."
            )
        ],
        problems=run.warnings,
    )


@feature(
    "femCapacity.effectiveDamping",
    "Effective Damping",
    part="fem",
    fields=[
        number(
            "ductilityMu",
            "Displacement ductility μ = Δt/Δy (0 = of the run)",
            0.0,
            min=0.0,
            max=12.0,
        ),
        number("postYieldRatioAlpha", "Post-yield stiffness ratio α", 0.05, min=0.0, max=0.5),
        CASE,
    ],
    requires_project=False,
)
def effective_damping(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Equivalent viscous damping of a ductility μ, from the area of its hysteresis loop."""
    mu, alpha = values["ductilityMu"], values["postYieldRatioAlpha"]
    notes = ["5 % inherent damping and 0.65 of the damping of a full bilinear loop."]
    problems: list[str] = []
    if mu <= 0:
        run = pushover_run(ctx, values)
        target = need_target(run)
        dy, vy, ke = (run.target[k] for k in ("dy", "Vy", "Ke"))
        problems = run.warnings
        reach = min(target, float(run.disp[-1])) / 1e3
        mu = max(1.0, reach / dy)
        end = run.target["bilinear"][-1]
        alpha = max(0.0, (end[1] - vy) / (end[0] - dy) / ke) if end[0] > dy else 0.0
        notes.append(f"μ = {mu:.2f} and α = {alpha:.3f} of the bilinear curve of {run.label}.")
        if not run.reached:
            notes.append(
                f"μ is that of the last step ({run.disp[-1]:.1f} mm): the push ended before the "
                f"target of {target:.1f} mm, which would need μ = {target / 1e3 / dy:.2f}."
            )
    mu = max(mu, 1.0)
    beta_hyst = (
        (2.0 / math.pi) * ((mu - 1.0) * (1.0 - alpha)) / (mu * (1.0 + alpha * (mu - 1.0))) * 0.65
    )
    beta_eff = 0.05 + beta_hyst
    rows = [
        {
            "ductility": mu,
            "alpha": alpha,
            "inherentPct": 5.0,
            "hystereticPct": beta_hyst * 100.0,
            "effectivePct": beta_eff * 100.0,
        }
    ]
    return result(
        summary={"ductility": mu, "hystereticDamping": beta_hyst, "effectiveDamping": beta_eff},
        tables=[
            table(
                "Equivalent viscous damping",
                [
                    ("ductility", "μ"),
                    ("alpha", "α"),
                    ("inherentPct", "Inherent", "%"),
                    ("hystereticPct", "Hysteretic", "%"),
                    ("effectivePct", "β_eff", "%"),
                ],
                rows,
            )
        ],
        notes=notes,
        problems=problems,
    )


@feature(
    "femCapacity.spectralReduction",
    "Spectral Reduction",
    part="fem",
    fields=[number("effectiveDamping", "Effective damping ratio β_eff", 0.14, min=0.02, max=0.50)],
    requires_project=False,
)
def spectral_reduction(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The factor B(β_eff) that divides the spectrum for damping above the inherent damping."""
    beta = values["effectiveDamping"]
    b_factor, note = damping_factor(ctx, beta)
    rows = []
    for d in sorted({0.05, 0.10, beta, 0.20, 0.30}):
        b_val, _ = damping_factor(ctx, d)
        rows.append({"dampingPct": d * 100.0, "reductionB": b_val, "spectralMultiplier": 1 / b_val})
    return result(
        summary={
            "effectiveDamping": beta,
            "reductionFactorB": b_factor,
            "spectralMultiplier": 1.0 / b_factor,
        },
        tables=[
            table(
                "Spectral damping reduction factors",
                [("dampingPct", "β_eff", "%"), ("reductionB", "B"), ("spectralMultiplier", "1/B")],
                rows,
            )
        ],
        notes=[note],
    )


@feature(
    "femCapacity.bilinearIdealisation",
    "Bilinear Idealisation",
    part="fem",
    fields=[
        CURVE,
        number("targetDispMm", "Target displacement (0 = of the run)", 0.0, unit="mm", min=0.0),
        CASE,
    ],
    requires_project=False,
)
def bilinear_idealisation(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Fit an equal-energy bilinear curve to the capacity curve of a pushover, or one entered."""
    fit, notes = bilinear_window(ctx, values)
    rows = [
        {"param": "Effective yield shear Vy", "value": fit["vyKn"], "unit": "kN"},
        {"param": "Effective yield displacement dy", "value": fit["dyMm"], "unit": "mm"},
        {"param": "Effective stiffness Ke", "value": fit["keKnPerM"], "unit": "kN/m"},
        {"param": "Target displacement", "value": fit["targetDispMm"], "unit": "mm"},
        {"param": "Shear at the target Vt", "value": fit["vtKn"], "unit": "kN"},
    ]
    return result(
        summary={k: fit[k] for k in ("vyKn", "dyMm", "keKnPerM")},
        tables=[
            table(
                "Equal-area bilinear idealisation",
                [("param", "Parameter"), ("value", "Value"), ("unit", "Unit")],
                rows,
            )
        ],
        notes=notes,
    )


@feature(
    "femCapacity.performanceLevel",
    "Performance Level",
    part="fem",
    fields=[
        number("roofDriftRatio", "Achieved roof drift Δ/H (0 = of the run)", 0.0, min=0.0),
        *DRIFT_FIELDS,
        CASE,
    ],
    requires_project=True,
)
def performance_level(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The performance level of the roof drift at the target displacement."""
    notes = [DRIFT_NOTE]
    problems: list[str] = []
    dr = values["roofDriftRatio"]
    where, complete = "the drift entered", True
    if dr <= 0:
        run = pushover_run(ctx, values)
        step = run.judged
        where = f"{run.label}, {run.where(step)}"
        dr = run.drift(step) / 100
        problems = run.warnings
        complete = run.reached
        if not complete:
            notes.append(
                "The level is that of the last step: the push has not reached a target "
                "displacement, so a level is met only where the target is known and reached."
            )
    limits = drift_levels(values)
    found = drift_level(dr, limits)
    level = f"{LEVEL_NAMES[found]} ({found})" if found in limits else "Exceeds CP"
    rows = [
        {
            "level": f"{LEVEL_NAMES[k]} ({k})",
            "driftPct": 100 * dr,
            "limitPct": 100 * v,
            "ratio": dr / v,
            "ok": False if dr > v else (True if complete else None),
        }
        for k, v in limits.items()
    ]
    return result(
        summary={
            "at": where,
            "roofDriftPct": 100 * dr,
            "achievedLevel": level if complete or dr > max(limits.values()) else None,
            "levelAtLastStep": None if complete else level,
        },
        tables=[
            table(
                "Roof drift against the performance levels",
                [
                    ("level", "Level"),
                    ("driftPct", "Roof drift", "%"),
                    ("limitPct", "Limit", "%"),
                    ("ratio", "Demand/limit"),
                    ("ok", "Met"),
                ],
                rows,
            )
        ],
        notes=notes,
        problems=problems,
    )


@feature(
    "femCapacity.plasticHingeCount",
    "Plastic Hinge Count",
    part="fem",
    fields=[CASES, STEP],
    requires_project=True,
)
def plastic_hinge_count(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Count the member ends of each component and how many have yielded."""
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        step = run.step_of(values["step"])
        counts: dict[str, list[int]] = {}
        for e in run.ends:
            each = counts.setdefault(COMPONENT.get(e.hinge.component, e.hinge.component), [0, 0])
            each[0] += 1
            each[1] += 0 <= e.step <= step
        rows += [
            {
                "case": run.code,
                "step": step,
                "component": name,
                "count": total,
                "yielded": done,
                "sharePct": 100 * done / total,
            }
            for name, (total, done) in sorted(counts.items())
        ]
    return result(
        summary={
            "totalHinges": len(runs[0].ends),
            **{f"yielded{r.code}": len(r.yielded(r.step_of(values["step"]))) for r in runs},
        },
        tables=[
            table(
                "Plastic hinges by component",
                [
                    ("case", "Case"),
                    ("step", "Step"),
                    ("component", "Component"),
                    ("count", "Member ends"),
                    ("yielded", "Yielded"),
                    ("sharePct", "Share", "%"),
                ],
                rows,
            )
        ],
        notes=["Counted where the bars (or the steel shape) of an end section reach yield."],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.softStoreyCheck",
    "Soft Storey Check",
    part="fem",
    fields=[
        number("softRatioLimit", "Most storey drift over the mean of all storeys", 1.4, min=1.0),
        CASES,
        STEP,
    ],
    requires_project=True,
)
def soft_storey_check(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Find the storeys that take much more of the drift than the others."""
    limit = values["softRatioLimit"]
    runs = pushover_runs(ctx, values["case"])
    rows = []
    for run in runs:
        found = storey_mechanism_rows(run, run.step_of(values["step"]))
        if len(found) < 2:
            raise FeatureInputError("A soft storey needs at least two storeys to compare.")
        mean = sum(r["driftPct"] for r in found) / len(found)
        for r in found:
            ratio = r["driftPct"] / mean if mean > 0 else 0.0
            rows.append({**r, "concentrationRatio": ratio, "softStoreyFlag": ratio > limit})
    worst = max(rows, key=lambda r: r["concentrationRatio"])
    return result(
        summary={
            "case": worst["case"],
            "worstStorey": worst["storey"],
            "maxDriftPct": worst["driftPct"],
            "concentrationRatio": worst["concentrationRatio"],
            "softStoreyDetected": worst["softStoreyFlag"],
        },
        tables=[
            table(
                "Storey drift concentration",
                [
                    *DRIFT_COLUMNS,
                    ("concentrationRatio", "Drift/mean"),
                    ("columnYielded", "Column and wall ends yielded"),
                    ("columnEnds", "of"),
                    ("softStoreyFlag", "Flagged"),
                ],
                rows,
            )
        ],
        notes=[
            (
                f"Flagged above {limit:g}, entered here. A flagged storey whose columns stay elastic "
                "is only more flexible; Storey Mechanism tells the two apart."
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.baseShearCapacity",
    "Base Shear Capacity",
    part="fem",
    fields=[],
    requires_project=True,
)
def base_shear_capacity(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The peak base shear of every pushover, where it is reached, and its share of the weight."""
    runs = pushover_runs(ctx)
    rows = [
        {
            "case": run.code,
            "peakShearKn": float(run.shear[run.peak]),
            "dispAtPeakMm": float(run.disp[run.peak]),
            "step": run.peak,
            "weightKn": run.first["W"] / 1e3,
            "sharePct": 1e5 * float(run.shear[run.peak]) / run.first["W"],
            "still": run.peak == run.last,
        }
        for run in runs
    ]
    least = min(rows, key=lambda r: r["peakShearKn"])
    return result(
        summary={
            "maxBaseShearKn": max(r["peakShearKn"] for r in rows),
            "weakestCase": least["case"],
            "weakestBaseShearKn": least["peakShearKn"],
        },
        tables=[
            table(
                "Peak base shear",
                [
                    ("case", "Case"),
                    ("peakShearKn", "V max", "kN"),
                    ("dispAtPeakMm", "Δ at V max", "mm"),
                    ("step", "Step"),
                    ("weightKn", "Seismic weight W", "kN"),
                    ("sharePct", "V max / W", "%"),
                    ("still", "Still rising at the end"),
                ],
                rows,
            )
        ],
        notes=["Still rising at the end: the push did not find the strength, only a lower bound."],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.ductilityRatio",
    "Ductility Ratio",
    part="fem",
    fields=[],
    requires_project=True,
)
def ductility_ratio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The displacement ductility the target asks for and the one the push reached."""
    runs = pushover_runs(ctx)
    rows = []
    for run in runs:
        need_target(run)
        dy = 1e3 * run.target["dy"]
        rows.append(
            {
                "case": run.code,
                "yieldDispMm": dy,
                "targetMm": run.target_mm,
                "demandMu": run.target_mm / dy,
                "ultimateDispMm": float(run.disp[-1]),
                "ductilityMu": float(run.disp[-1]) / dy,
                "ok": float(run.disp[-1]) >= run.target_mm,
            }
        )
    worst = max(rows, key=lambda r: r["demandMu"] / r["ductilityMu"])
    return result(
        summary={
            "case": worst["case"],
            "yieldDispMm": worst["yieldDispMm"],
            "ultimateDispMm": worst["ultimateDispMm"],
            "ductilityRatio": worst["ductilityMu"],
            "ductilityDemand": worst["demandMu"],
        },
        tables=[
            table(
                "Displacement ductility",
                [
                    ("case", "Case"),
                    ("yieldDispMm", "Δy", "mm"),
                    ("targetMm", "δt", "mm"),
                    ("demandMu", "μ demand = δt/Δy"),
                    ("ultimateDispMm", "Δ last", "mm"),
                    ("ductilityMu", "μ reached = Δ last/Δy"),
                    ("ok", "Demand reached"),
                ],
                rows,
            )
        ],
        notes=["Δy of the bilinear curve of the target displacement."],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.overstrengthRatio",
    "Overstrength Ratio",
    part="fem",
    fields=[
        number(
            "designBaseShearKn",
            "Design base shear Vd (0 = of the model)",
            0.0,
            unit="kN",
            min=0.0,
            help=DESIGN_SHEAR_HELP,
        ),
        CASES,
    ],
    requires_project=True,
)
def overstrength_ratio(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The peak base shear of every pushover over the design base shear."""
    rows = overstrength_rows(ctx, values, "designBaseShearKn")
    least = min(rows, key=lambda r: r["overstrengthOmega"])
    return result(
        summary={
            "case": least["case"],
            "overstrengthRatio": least["overstrengthOmega"],
            "peakShearKn": least["peakPushoverKn"],
            "designShearKn": least["designShearKn"],
        },
        tables=[table("Overstrength", OVERSTRENGTH_COLUMNS, rows)],
        notes=["The summary shows the direction with the least overstrength."],
        problems=warnings(pushover_runs(ctx, values["case"])),
    )


@feature(
    "femCapacity.capacityPlot",
    "Capacity Plot",
    part="fem",
    fields=[CASE],
    requires_project=True,
)
def capacity_plot(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Draw the capacity curve with its bilinear fit, first yield, peak and target (SVG)."""
    run = pushover_run(ctx, values)
    path = export_fem_file(ctx, "pushover-capacity-plot.svg", curve_svg(run))
    return result(
        summary={"case": run.label, "points": len(run.disp), "svgPath": str(path)},
        tables=[table(f"Points of the curve, {run.label}", CURVE_COLUMNS, curve_rows(run))],
        notes=[f"Plot saved to {path}"],
        problems=run.warnings,
    )


@feature(
    "femCapacity.curveComparison",
    "Curve Comparison",
    part="fem",
    fields=[],
    requires_project=True,
)
def curve_comparison(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Strength, stiffness and displacement of every pushover side by side."""
    runs = pushover_runs(ctx)
    patterns = {"firstMode": "First mode", "seismic": "Storey forces", "uniform": "Uniform"}
    rows = [
        {
            **row,
            "maxDispMm": row["maxDispMm"],
            "pattern": patterns.get(run.target["pattern"], "Other")
            if run.target_mm is not None
            else None,
            "k1": 1e3 * float(run.shear[1] / run.disp[1]),
        }
        for run, row in zip(runs, target_rows(runs), strict=True)
    ]
    weakest = min(rows, key=lambda r: r["maxShearKn"])
    return result(
        summary={"casesCompared": len(rows), "weakestCase": weakest["case"]},
        tables=[
            table(
                "Pushover curves",
                [
                    TARGET_COLUMNS[0],
                    ("pattern", "Load pattern"),
                    ("k1", "First stiffness", "kN/m"),
                    *TARGET_COLUMNS[1:],
                ],
                rows,
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.chartExport",
    "Chart Export",
    part="fem",
    fields=[text("filename", "SVG filename", "capacity-demand-chart.svg"), CASE],
    requires_project=True,
)
def chart_export(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the capacity curve with its bilinear fit and target displacement as SVG."""
    run = pushover_run(ctx, values)
    name = values["filename"].strip() or "capacity-demand-chart.svg"
    path = export_fem_file(ctx, name, curve_svg(run))
    return result(
        summary={"case": run.label, "exportPath": str(path), "points": len(run.disp)},
        tables=[table("What the chart shows", TARGET_COLUMNS, target_rows([run]))],
        notes=[f"Chart exported to {path}"],
        problems=run.warnings,
    )


@feature(
    "femCapacity.reportFigures",
    "Report Figures",
    part="fem",
    fields=[],
    requires_project=True,
)
def report_figures(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write a capacity curve figure of every pushover for the report."""
    runs = pushover_runs(ctx)
    rows = []
    for i, run in enumerate(runs, 1):
        path = export_fem_file(ctx, f"pushover-figure-{run.code.lower()}.svg", curve_svg(run))
        rows.append(
            {
                "figure": f"Fig P-{i}",
                "title": f"Capacity curve, {run.label}",
                "points": len(run.disp),
                "path": str(path),
            }
        )
    return result(
        summary={"figuresPrepared": len(rows)},
        tables=[
            table(
                "Pushover report figures",
                [
                    ("figure", "Figure"),
                    ("title", "Caption"),
                    ("points", "Points"),
                    ("path", "File"),
                ],
                rows,
            )
        ],
        problems=warnings(runs),
    )


@feature(
    "femCapacity.modelSummary",
    "Model Summary",
    part="fem",
    fields=[],
    requires_project=True,
)
def model_summary(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """What the pushover model holds and how it was pushed."""
    runs = pushover_runs(ctx)
    model = runs[0].model
    sections = {int(s["id"]): s for s in model["sections"]}
    fibre = {s["id"] for s in model["sections"] if s["type"] == "FiberSection"}

    def is_fibre(element: dict[str, Any]) -> bool:
        section = sections.get(int(element.get("section_id") or 0))
        while section is not None and section.get("type") == "SectionAggregator":
            section = sections.get(int(section.get("section_id") or 0))
        return section is not None and section["id"] in fibre

    nonlinear = sum(1 for e in model["elements"] if is_fibre(e))
    first = runs[0]
    items = [
        ("Pushover runs", len(runs)),
        ("Nodes", len(model["nodes"])),
        ("Elements", len(model["elements"])),
        ("Elements with fibre sections", nonlinear),
        ("Elements that stay elastic", len(model["elements"]) - nonlinear),
        ("Fibre sections", len(fibre)),
        ("Materials", len(model["materials"])),
        ("Member ends followed as hinges", len(first.ends)),
        ("Control node", int(first.analysis["control_node"])),
        ("Height of the control node [m]", first.height),
        ("Seismic weight [kN]", first.first["W"] / 1e3),
    ]
    return result(
        summary={
            "pushoverRuns": len(runs),
            "nodes": len(model["nodes"]),
            "elements": len(model["elements"]),
            "fibreElements": nonlinear,
        },
        tables=[
            table(
                "Pushover model",
                [("item", "Property"), ("value", "Value")],
                [{"item": a, "value": b} for a, b in items],
            ),
            table(
                "Pushover cases",
                [
                    ("case", "Case"),
                    ("asked", "Asked roof Δ", "mm"),
                    ("steps", "Steps done"),
                    ("reachedMm", "Reached", "mm"),
                ],
                [
                    {
                        "case": r.label,
                        "asked": 1e3 * abs(float(r.analysis["target_disp"])),
                        "steps": r.last,
                        "reachedMm": float(r.disp[-1]),
                    }
                    for r in runs
                ],
            ),
        ],
        problems=warnings(runs),
    )
