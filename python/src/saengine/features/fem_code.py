"""Design Reinforcement - Code Checks tab: envelopes, utilisation maps, critical/failing members, and traceability."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import UTC
from typing import Any

import numpy as np

from saengine.codes import context as code_context
from saengine.codes.report_clauses import in_force
from saengine.design import check as design_check
from saengine.design import clauses
from saengine.features import (
    FeatureContext,
    FeatureInputError,
    checkbox,
    design_results,
    feature,
    number,
    result,
    select,
    table,
    text,
)
from saengine.features import table_results as tr
from saengine.features.fem_common import (
    combination_pairs,
    export_fem_file,
    format_json,
    load_bim,
    load_objects,
    load_settings,
    optional_osmodel,
    require_results,
)
from saengine.features.fem_loads import (
    FORCES,
    chosen_results,
    force_extremes,
    governing,
    station_forces,
    unread_combinations,
)
from saengine.fem import result_tables
from saengine.structural import combinations

#: The columns of a member with its governing check.
GOVERNING_COLUMNS = [
    ("member", "Member"),
    ("kind", "Kind"),
    ("type", "Type"),
    ("utilisation", "DCR"),
    ("status", "Status"),
    ("governing", "Governing check"),
    ("combination", "Combination"),
]


def _governing_rows(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per member with its governing check, the most utilised first. A member without
    any capacity has an infinite ratio, shown empty with the status Fail."""
    rows = []
    for m in members:
        check = m["governingCheck"]
        failing = [c for c in m["checks"] if design_results.status(c) == "Fail"]
        if not m["ok"] and failing:
            # The reason a member fails is a check it fails, not the largest ratio of the rest.
            check = max(failing, key=lambda c: c["utilisation"])
        rows.append(
            {
                "member": m["member"],
                "kind": m.get("kind"),
                "type": m.get("type"),
                "utilisation": m["utilisation"],
                "ok": m["ok"],
                "status": "OK" if m["ok"] else "Fail",
                "governing": check.get("name"),
                "combination": check.get("combination"),
            }
        )
    return sorted(rows, key=lambda r: -r["utilisation"])


def _dcr(value: float) -> str:
    return f"{value:.3f}" if math.isfinite(value) else "no capacity"


def _check_rows(member: dict[str, Any]) -> list[dict[str, Any]]:
    """Every check of one member, failures and the highest ratios first; what a check does not
    state stays empty."""
    rows = [
        {
            "check": c.get("name"),
            "demand": c.get("demand"),
            "capacity": c.get("capacity"),
            "unit": c.get("unit"),
            "dcr": c["utilisation"],
            "status": design_results.status(c),
            "combination": c.get("combination"),
            "clause": c.get("clause"),
            "note": c.get("note"),
        }
        for c in member["checks"]
    ]
    # The strength and service checks give the member its ratio; the rules on bars come after.
    return sorted(
        rows,
        key=lambda r: (r["status"] != "Fail", str(r["check"]).startswith("Detailing"), -r["dcr"]),
    )


def _factors(factors: dict[str, float]) -> str:
    return " + ".join(f"{v:g} {k}" for k, v in factors.items() if v).replace("+ -", "- ")


def _leading(factors: dict[str, float]) -> str:
    """The set a combination belongs to: earthquake, wind or gravity."""
    used = [case for case, factor in factors.items() if factor]
    if any(c.upper().startswith(("EX", "EY", "EZ")) for c in used):
        return "Earthquake"
    if any(c.upper().startswith("W") for c in used):
        return "Wind"
    return "Gravity"


def _shown(value: Any) -> str:
    return f"{value:g}" if isinstance(value, int | float) else "not stated"


def _spaced(name: str) -> str:
    """ "shearSeismic" -> "shear seismic"."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()


#: What usually helps, by the name of the governing check (the first pattern that matches).
_REMEDIES = (
    (r"hoop|\btie|confine|stirrup", "Space the ties closer, or use a larger tie."),
    (
        r"shear|torsion",
        "Space the stirrups closer or add legs; if the section limits it, make it larger.",
    ),
    (r"deflection", "Make the section deeper, or add tension bars."),
    (r"crack", "Use smaller bars at a closer spacing."),
    (r"slender", "Make the column wider in this direction, or brace it."),
    (r"axial|biaxial", "Add longitudinal bars, make the column larger, or use stronger concrete."),
    (r"hogging|top", "Add top bars, or make the section deeper."),
    (r"sagging|bottom", "Add bottom bars, or make the section deeper."),
    (r"flexure|moment|chord", "Add longitudinal bars, or make the section deeper."),
    (r"width|dimension|depth", "Change the section's size: more bars do not help."),
)


@feature(
    "femCode.designEnvelopes",
    "Design Envelopes",
    part="fem",
    fields=[text("memberId", "Member (blank = every member)", "")],
    requires_project=True,
)
def design_envelopes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The least and greatest of all six forces of each member over the design combinations,
    and the combinations that govern its moment, shear and axial force."""
    found, names = force_extremes(ctx, "", values["memberId"])
    rows = []
    for r in found:
        row = {"member": r["member"]}
        for force in FORCES:
            row[f"{force}min"], row[f"{force}max"] = r[f"{force}min"], r[f"{force}max"]
        for force in ("P", "V2", "M3"):
            row[f"{force}By"] = governing(r, force)["by"]
        rows.append(row)
    largest = {}
    for force in ("P", "V2", "M3"):
        top = max(found, key=lambda r: abs(governing(r, force)["value"]))
        value = governing(top, force)
        largest[force] = f"{value['value']:g} {FORCES[force]}, {top['member']} at {value['at']:g} m"
    return result(
        summary={
            "envelopeSets": len(names),
            "members": len(rows),
            "largestAxial": largest["P"],
            "largestShear": largest["V2"],
            "largestMoment": largest["M3"],
        },
        tables=[
            table(
                "Design forces per member",
                [
                    ("member", "Member"),
                    *(
                        (f"{f}{s}", f"{f} {s}", u)
                        for f, u in FORCES.items()
                        for s in ("min", "max")
                    ),
                    ("PBy", "P from"),
                    ("V2By", "V2 from"),
                    ("M3By", "M3 from"),
                ],
                rows,
            ),
            table(
                "Combinations read",
                [("combination", "Combination")],
                [{"combination": n} for n in names],
            ),
        ],
        notes=[
            (
                "Tension and sagging are positive. Both signs of the response spectrum combinations "
                "are included. The least and greatest of different forces need not act together."
            ),
            *unread_combinations(ctx),
        ],
    )


@feature(
    "femCode.forceEnvelopes",
    "Force Envelopes",
    part="fem",
    fields=[
        text("memberPrefix", "Member or start of its name (blank = all)", ""),
        text("caseCode", "Case or combination (blank = all design combinations)", ""),
    ],
    requires_project=True,
)
def force_envelopes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The least and greatest forces at each station along the members."""
    entries = chosen_results(ctx, "members", values["caseCode"])
    prefix = values["memberPrefix"].strip().lower()
    rows = station_forces(ctx, entries, lambda name: name.lower().startswith(prefix))
    # The name of a member is that member: "C-A1-L1" does not ask for "C-A1-L10".
    rows = [r for r in rows if r["member"].lower() == prefix] or rows
    if not rows:
        raise FeatureInputError(f"No member's name starts with '{values['memberPrefix'].strip()}'.")
    label = tr.code(entries[0]) if len(entries) == 1 else f"{len(entries)} design combinations"
    notes = ["Tension and sagging are positive.", *unread_combinations(ctx, values["caseCode"])]
    if len(rows) > design_results.MAX_ROWS:
        notes.append(
            f"The first {design_results.MAX_ROWS} of {len(rows)} stations are listed: name a "
            "member to see the others."
        )
    return result(
        summary={
            "result": label,
            "members": len({r["member"] for r in rows}),
            "stations": len(rows),
            "leastMoment": min(r["M3min"] for r in rows),
            "greatestMoment": max(r["M3max"] for r in rows),
        },
        tables=[
            table(
                f"Member forces: {label}",
                [
                    ("member", "Member"),
                    ("station", "Station", "m"),
                    *(
                        (f"{f}{s}", f"{f} {s}", u)
                        for f, u in FORCES.items()
                        for s in ("min", "max")
                    ),
                ],
                rows[: design_results.MAX_ROWS],
            )
        ],
        notes=notes,
    )


@feature(
    "femCode.combinationSets",
    "Combination Sets",
    part="fem",
    fields=[],
    requires_project=True,
)
def combination_sets(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The combinations of the project's design, grouped by the loads that lead them, and the
    service combinations of the code pack."""
    require_results(ctx)
    settings = load_settings(ctx)
    _, model = optional_osmodel(ctx)
    if model is None:
        raise FeatureInputError("Derive the analysis model first: it has the load cases.")
    present = combinations.model_cases(model)
    with in_force(ctx.root):
        design = combinations.design_combinations(settings, present)
        service = combinations.service_combinations(present)
    rows = [
        {"set": _leading(dict(c.factors)), "name": c.name, "factors": _factors(dict(c.factors))}
        for c in design
    ] + [
        {"set": "Service", "name": name, "factors": _factors(factors)}
        for name, factors in combination_pairs(service)
    ]
    spectrum = [
        {
            "set": "Response spectrum",
            "name": str(e["label"]),
            "factors": "both signs of the earthquake part",
        }
        for e in tr.entries(ctx, "members")
        if e["group"] == "spectrum"
    ]
    rows += spectrum
    counts = {s: sum(r["set"] == s for r in rows) for s in dict.fromkeys(r["set"] for r in rows)}
    return result(
        summary={"designCombinations": len(design) + len(spectrum), "service": len(service)},
        tables=[
            table(
                "Combinations",
                [("set", "Set"), ("name", "Name"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=[", ".join(f"{s}: {n}" for s, n in counts.items()) + "."],
    )


@feature(
    "femCode.utilisationMap",
    "Utilisation Map",
    part="fem",
    fields=[],
    requires_project=True,
)
def utilisation_map(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The utilisation of every checked member with the check and combination that govern it."""
    rows = _governing_rows(design_results.members(ctx))
    notes = ["DCR: demand over capacity. An empty one means the member has no capacity at all."]
    return result(
        summary={
            "membersChecked": len(rows),
            "failing": sum(not r["ok"] for r in rows),
            "maxUtilisation": rows[0]["utilisation"],
            "governingMember": rows[0]["member"],
        },
        tables=[table("Member utilisation", GOVERNING_COLUMNS, design_results.capped(rows, notes))],
        notes=notes,
    )


@feature(
    "femCode.criticalMembers",
    "Critical Members",
    part="fem",
    fields=[number("topN", "Top governing members", 15, min=1, max=100)],
    requires_project=True,
)
def critical_members(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members with the highest utilisation, the worst first."""
    found = _governing_rows(design_results.members(ctx))
    rows = found[: int(values["topN"])]
    return result(
        summary={
            "criticalShown": len(rows),
            "membersChecked": len(found),
            "peakDcr": rows[0]["utilisation"],
            "peakMember": rows[0]["member"],
        },
        tables=[table("Most utilised members", GOVERNING_COLUMNS, rows)],
        notes=[f"The {len(rows)} most utilised of {len(found)} checked members."],
    )


@feature(
    "femCode.overstressList",
    "Overstress List",
    part="fem",
    fields=[number("thresholdDcr", "Overstress DCR threshold", 1.0, min=0.5, max=2.0)],
    requires_project=True,
)
def overstress_list(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members whose utilisation is above the threshold, the worst first."""
    limit = values["thresholdDcr"]
    found = _governing_rows(design_results.members(ctx))
    over = [r for r in found if r["utilisation"] > limit]
    notes = [] if over else [f"None of the {len(found)} checked members is above {limit:g}."]
    others = sum(not r["ok"] and r["utilisation"] <= limit for r in found)
    if others:
        notes.append(
            f"{others} other member{'s fail' if others > 1 else ' fails'} a check below this "
            "ratio: see Failed Members."
        )
    return result(
        summary={
            "thresholdDcr": limit,
            "overstressedCount": len(over),
            "membersChecked": len(found),
        },
        tables=[table(f"Members above DCR {limit:g}", GOVERNING_COLUMNS, over)],
        notes=notes,
    )


@feature(
    "femCode.designReport",
    "Design Report",
    part="fem",
    fields=[],
    requires_project=True,
)
def design_report(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export the utilisation of every checked member, with its governing check and
    combination, as a Markdown report."""
    rows = _governing_rows(design_results.members(ctx))
    with in_force(ctx.root):
        pack = str(code_context.code_name())
    failing = sum(not r["ok"] for r in rows)
    lines = [
        "# Structural Design Summary Report",
        "",
        f"- Design code: {pack}",
        f"- Members checked: {len(rows)}",
        f"- Passing: {len(rows) - failing}",
        f"- Failing: {failing}",
        "",
        "| Member | Kind | Type | DCR | Status | Governing check | Combination |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {r['member']} | {r['kind']} | {r['type']} | {_dcr(r['utilisation'])} "
            f"| {r['status']} | {r['governing'] or '-'} | {r['combination'] or '-'} |"
            for r in rows
        ),
    ]
    path = export_fem_file(ctx, "design-summary-report.md", "\n".join(lines) + "\n")
    notes = [f"Report exported to {path}"]
    return result(
        summary={
            "membersChecked": len(rows),
            "failing": failing,
            "maxUtilisation": rows[0]["utilisation"],
            "reportPath": str(path),
        },
        tables=[
            table("Design summary report", GOVERNING_COLUMNS, design_results.capped(rows, notes))
        ],
        notes=notes,
    )


@feature(
    "femCode.calculationSheet",
    "Calculation Sheet",
    part="fem",
    fields=[text("memberId", "Member (blank = most utilised)", "")],
    requires_project=True,
)
def calculation_sheet(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Export every check of one member, with demand, capacity, combination and basis, as a
    Markdown calculation sheet."""
    target = design_results.one_member(ctx, values["memberId"])
    rows = _check_rows(target)
    lines = [
        f"# Calculation Sheet: {target['member']}",
        "",
        f"- Kind: {target.get('kind')}, type: {target.get('type')}",
        f"- Utilisation: {_dcr(target['utilisation'])} ({'OK' if target['ok'] else 'Fail'})",
        "",
    ]
    for r in rows:
        lines += [
            f"## {r['check']}: {r['status']}",
            "",
            f"- Demand {_shown(r['demand'])} against capacity {_shown(r['capacity'])} "
            f"{r['unit'] or ''}".rstrip(),
            f"- DCR: {_dcr(r['dcr'])}",
            *([f"- Combination: {r['combination']}"] if r["combination"] else []),
            *([f"- Clause: {r['clause']}"] if r["clause"] else []),
            *([f"- Basis: {r['note']}"] if r["note"] else []),
            "",
        ]
    name = re.sub(r"[^\w.+-]", "_", target["member"])
    path = export_fem_file(ctx, f"calc-sheet-{name}.md", "\n".join(lines))
    return result(
        summary={
            "member": target["member"],
            "type": target.get("type"),
            "checks": len(rows),
            "failing": sum(r["status"] == "Fail" for r in rows),
            "utilisation": target["utilisation"],
            "sheetPath": str(path),
        },
        tables=[
            table(
                f"Calculation sheet: {target['member']}",
                [
                    ("check", "Check"),
                    ("demand", "Demand"),
                    ("capacity", "Capacity"),
                    ("unit", "Unit"),
                    ("dcr", "DCR"),
                    ("status", "Status"),
                    ("combination", "Combination"),
                    ("note", "Basis"),
                ],
                rows,
            )
        ],
        notes=[f"Calculation sheet exported to {path}"],
    )


@feature(
    "femCode.codeReferences",
    "Code References",
    part="fem",
    fields=[],
    requires_project=False,
)
def code_references(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List design clause references from the active code pack."""
    with in_force(ctx.root):
        pack_name = code_context.code_name()
        rows = [
            {"topic": f"{group}: {key}", "reference": clauses.clause(group, key)}
            for group, key in clauses.clause_keys()
        ]
    if not rows:
        raise FeatureInputError(f"{pack_name} has no clause table.")
    return result(
        summary={"activePack": str(pack_name), "references": len(rows)},
        tables=[
            table(
                "Active code pack clause references",
                [("topic", "Design Topic"), ("reference", "Clause Reference")],
                rows,
            )
        ],
        notes=[f"Clause citations resolved dynamically from active code pack ({pack_name})."],
    )


@feature(
    "femCode.checkScope",
    "Check Scope",
    part="fem",
    fields=[
        checkbox("includeBeams", "Show beams", True),
        checkbox("includeColumns", "Show columns", True),
        checkbox("includeSlabs", "Show slabs", True),
        checkbox("includeWalls", "Show walls", True),
    ],
    requires_project=False,
)
def check_scope(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """What the design run checked: the members of the building model of each kind against those
    with checks, and the ones left out."""
    bim = load_bim(ctx)
    if bim is None:
        raise FeatureInputError("Generate the building model (06 BIM) first.")
    shown = {
        "beam": values["includeBeams"],
        "column": values["includeColumns"],
        "slab": values["includeSlabs"],
        "wall": values["includeWalls"],
    }
    notes = []
    try:
        checked = {m["member"]: m for m in design_results.members(ctx)}
    except FeatureInputError as error:
        checked = {}
        notes.append(f"Nothing is checked yet. {error}")
    rows, missing = [], []
    for kind in (k for k, wanted in shown.items() if wanted):
        ids = [el.id for el in bim.elements if el.kind == kind]
        done = [i for i in ids if i in checked]
        rows.append(
            {
                "kind": f"{kind.capitalize()}s",
                "count": len(ids),
                "checked": len(done),
                "failing": sum(not checked[i]["ok"] for i in done),
                "notChecked": len(ids) - len(done),
            }
        )
        missing += [{"member": i, "kind": kind} for i in ids if i not in checked]
    modelled = {el.id for el in bim.elements}
    others = sorted(i for i in checked if i not in modelled)
    if others:
        notes.append(
            f"The design run also checked {len(others)} parts that are not single members: "
            f"{', '.join(others[:8])}{', ...' if len(others) > 8 else ''}."
        )
    if missing and checked:
        notes.append(
            "A member has no checks when the design run does not cover its kind, or when its type "
            "has no reinforcement or section."
        )
    return result(
        summary={
            "totalElements": sum(r["count"] for r in rows),
            "checked": sum(r["checked"] for r in rows),
            "notChecked": len(missing),
        },
        tables=[
            table(
                "Members in the model and members checked",
                [
                    ("kind", "Category"),
                    ("count", "In the model"),
                    ("checked", "Checked"),
                    ("failing", "Failing"),
                    ("notChecked", "Not checked"),
                ],
                rows,
            ),
            *(
                [table("Not checked", [("member", "Member"), ("kind", "Kind")], missing)]
                if missing and checked
                else []
            ),
        ],
        notes=notes,
    )


@feature(
    "femCode.memberGroups",
    "Member Groups",
    part="fem",
    fields=[],
    requires_project=False,
)
def member_groups(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members of the building model by their object type, which share section and bars, with
    the highest utilisation of each group once the design has run."""
    bim = load_bim(ctx)
    if bim is None:
        raise FeatureInputError("Generate the building model (06 BIM) first.")
    _, objs = load_objects(ctx)
    groups: dict[tuple[str, str], list[str]] = {}
    for el in bim.elements:
        groups.setdefault((str(el.type), str(el.kind)), []).append(el.id)
    notes = []
    try:
        checked = {m["member"]: m for m in design_results.members(ctx)}
    except FeatureInputError as error:
        checked = {}
        notes.append(f"No utilisations yet. {error}")
    rows = []
    for (type_id, kind), ids in sorted(groups.items()):
        done = [checked[i] for i in ids if i in checked]
        worst = max(done, key=lambda m: m["utilisation"], default=None)
        rows.append(
            {
                "type": type_id,
                "name": getattr(objs.get(type_id), "name", None),
                "kind": kind,
                "members": len(ids),
                "checked": len(done),
                "utilisation": worst and worst["utilisation"],
                "worst": worst and worst["member"],
            }
        )
    return result(
        summary={"groups": len(rows), "totalMembers": len(bim.elements)},
        tables=[
            table(
                "Design groups by object type",
                [
                    ("type", "Object Type"),
                    ("name", "Name"),
                    ("kind", "Kind"),
                    ("members", "Members"),
                    ("checked", "Checked"),
                    ("utilisation", "Highest DCR"),
                    ("worst", "Governing member"),
                ],
                rows,
            )
        ],
        notes=[*notes, "The members of a type share its section and bars: the worst one governs."],
    )


@feature(
    "femCode.loadCaseSets",
    "Load Case Sets",
    part="fem",
    fields=[],
    requires_project=True,
)
def load_case_sets(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """List solved load case sets available for persistent, wind, and seismic checks."""
    out_dir, model_path = require_results(ctx)
    idx = result_tables.table_index(out_dir, model_path)
    rows = [
        {"key": str(e["key"]), "label": str(e["label"]), "group": str(e["group"])}
        for e in idx.get("results", [])
    ]
    return result(
        summary={"caseSets": len(rows)},
        tables=[
            table(
                "Design load case sets",
                [("key", "Key"), ("label", "Label"), ("group", "Group")],
                rows,
            )
        ],
        notes=["Enumerates active load cases and combinations from 08 FEM/model.results."],
    )


@feature(
    "femCode.designSituations",
    "Design Situations",
    part="fem",
    fields=[
        select(
            "situation",
            "Design situation",
            [
                ("persistent", "Persistent and transient"),
                ("seismic", "Seismic"),
                ("accidental", "Accidental or fire"),
            ],
            "persistent",
        )
    ],
    requires_project=False,
)
def design_situations(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The strength combinations of the code pack that belong to a design situation: those with
    the earthquake are seismic, those the pack names accidental are accidental, the rest are
    persistent."""
    _, model = optional_osmodel(ctx)
    present = (
        combinations.model_cases(model) if model else {"D", "SD", "L", "Lr", "WX", "WY", "EX", "EY"}
    )
    wanted = values["situation"]
    with in_force(ctx.root):
        found = combination_pairs(combinations.strength_combinations(present))
        pack = str(code_context.code_name())
    rows = []
    used = list(dict.fromkeys(case for _, factors in found for case in factors))
    for name, factors in found:
        if re.search(r"accident|fire", name, re.IGNORECASE):
            situation = "accidental"
        else:
            situation = "seismic" if _leading(factors) == "Earthquake" else "persistent"
        if situation == wanted:
            rows.append(
                {"loads": _leading(factors), "combination": name, "factors": _factors(factors)}
            )
    if not rows:
        raise FeatureInputError(f"{pack} lists no {wanted} strength combinations for these loads.")
    return result(
        summary={"situation": wanted, "combinations": len(rows), "ofStrengthSet": len(found)},
        tables=[
            table(
                f"Combinations of the {wanted} situation",
                [("loads", "Led by"), ("combination", "Name"), ("factors", "Factors")],
                rows,
            )
        ],
        notes=[f"From {pack}, for the load cases {', '.join(used)}."],
    )


@feature(
    "femCode.partialFactors",
    "Partial Factors",
    part="fem",
    fields=[],
    requires_project=False,
)
def partial_factors(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The resistance factors φ, and the partial factors on the materials where the code designs
    with them, from the active code pack."""
    from saengine.design import design_strength

    def listed(source: Any, prefix: str) -> list[dict[str, Any]]:
        data = source.model_dump() if hasattr(source, "model_dump") else dict(source or {})
        return [
            {"factor": f"{prefix}{_spaced(k)}", "value": float(v)}
            for k, v in data.items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        ]

    with in_force(ctx.root):
        pack = str(code_context.current().name)
        factors = code_context.pack_table("factors")
        rows = listed(getattr(factors, "phi", None), "φ ")
        rules = design_strength.rules()
        rows += [r for r in listed(rules, "") if r["factor"].startswith("gamma")]
    if not rows:
        raise FeatureInputError(f"{pack} has no table of resistance factors.")
    return result(
        summary={"pack": pack, "factorsCount": len(rows)},
        tables=[
            table(
                "Resistance factors of the code pack",
                [("factor", "Factor"), ("value", "Value")],
                rows,
            )
        ],
        notes=["Read from the active code pack; the design uses the same values."],
    )


@feature(
    "femCode.failedMembers",
    "Failed Members",
    part="fem",
    fields=[],
    requires_project=True,
)
def failed_members(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members that fail a check, with the worst check each one fails."""
    rows = _governing_rows(design_results.members(ctx))
    failed = [r for r in rows if not r["ok"]]
    return result(
        summary={"failedMembers": len(failed), "totalChecked": len(rows)},
        tables=[table("Failing members", GOVERNING_COLUMNS, failed)],
        notes=[] if failed else [f"All {len(rows)} checked members pass."],
    )


@feature(
    "femCode.ratioHistogram",
    "Ratio Histogram",
    part="fem",
    fields=[number("bins", "Number of DCR bins", 8, min=3, max=25)],
    requires_project=True,
)
def ratio_histogram(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """How many members fall in each band of utilisation."""
    every = np.array([m["utilisation"] for m in design_results.members(ctx)], dtype=float)
    vals = every[np.isfinite(every)]
    without = int(every.size - vals.size)
    rows = []
    if vals.size:
        counts, edges = np.histogram(
            vals, bins=int(values["bins"]), range=(0.0, max(1.2, float(vals.max())))
        )
        rows = [
            {
                "binRange": f"{edges[i]:.2f} – {edges[i + 1]:.2f}",
                "count": int(counts[i]),
                "share": 100.0 * counts[i] / every.size,
            }
            for i in range(len(counts))
        ]
    if without:
        rows.append(
            {"binRange": "No capacity", "count": without, "share": 100.0 * without / every.size}
        )
    return result(
        summary={
            "members": int(every.size),
            "meanDcr": float(vals.mean()) if vals.size else None,
            "maxDcr": float(vals.max()) if vals.size else None,
            "aboveOne": int((every > 1.0).sum()),
        },
        tables=[
            table(
                "Utilisation ratio distribution",
                [("binRange", "DCR Range"), ("count", "Members"), ("share", "Share", "%")],
                rows,
            )
        ],
        notes=[f"{without} members have no capacity: they are not in the mean."] if without else [],
    )


@feature(
    "femCode.governingCase",
    "Governing Case",
    part="fem",
    fields=[],
    requires_project=True,
)
def governing_case(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The combination and the check that govern each member, and how many members each
    combination governs."""
    rows = _governing_rows(design_results.members(ctx))
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(
            r["combination"] or "No combination (a rule on sizes or bars)", []
        ).append(r)
    counts = sorted(
        (
            {
                "combination": name,
                "members": len(found),
                "maxUtilisation": max(r["utilisation"] for r in found),
                "worstMember": found[0]["member"],
            }
            for name, found in groups.items()
        ),
        key=lambda r: -r["members"],
    )
    formed = [c for c in counts if not c["combination"].startswith("No combination")]
    notes: list[str] = []
    return result(
        summary={
            "members": len(rows),
            "combinations": len(formed),
            "governsMost": formed[0]["combination"] if formed else None,
            "governedByRule": len(rows) - sum(c["members"] for c in formed),
        },
        tables=[
            table(
                "Members governed by each combination",
                [
                    ("combination", "Combination"),
                    ("members", "Members"),
                    ("maxUtilisation", "Highest DCR"),
                    ("worstMember", "Member"),
                ],
                counts,
            ),
            table(
                "Governing check and combination per member",
                GOVERNING_COLUMNS,
                design_results.capped(rows, notes),
            ),
        ],
        notes=notes,
    )


@feature(
    "femCode.checkDetails",
    "Check Details",
    part="fem",
    fields=[text("memberId", "Member (blank = most utilised)", "")],
    requires_project=True,
)
def check_details(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Every check of one member with its demand, capacity, combination and basis."""
    m = design_results.one_member(ctx, values["memberId"])
    rows = _check_rows(m)
    return result(
        summary={
            "member": m["member"],
            "type": m.get("type"),
            "checks": len(rows),
            "failing": sum(r["status"] == "Fail" for r in rows),
            "utilisation": m["utilisation"],
            "governing": m["governingCheck"].get("name"),
        },
        tables=[
            table(
                f"Checks of {m['member']}",
                [
                    ("check", "Check"),
                    ("demand", "Demand"),
                    ("capacity", "Capacity"),
                    ("unit", "Unit"),
                    ("dcr", "DCR"),
                    ("status", "Status"),
                    ("combination", "Combination"),
                    ("note", "Basis"),
                ],
                rows,
            )
        ],
        notes=["Info: the check is reported and does not fail the member."]
        if any(r["status"] == "Info" for r in rows)
        else [],
    )


@feature(
    "femCode.redesignSuggestions",
    "Redesign Suggestions",
    part="fem",
    fields=[number("thresholdDcr", "List members above DCR", 0.95, min=0.1, max=2.0)],
    requires_project=True,
)
def redesign_suggestions(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The members that fail or are near their limit, with what usually helps for the check
    that governs each one."""
    limit = values["thresholdDcr"]
    rows = []
    for r in _governing_rows(design_results.members(ctx)):
        if r["ok"] and r["utilisation"] <= limit:
            continue
        name = str(r["governing"] or "")
        advice = next(
            (text for pattern, text in _REMEDIES if re.search(pattern, name, re.IGNORECASE)),
            "Read the basis of this check in Check Details.",
        )
        rows.append({**r, "suggestion": advice})
    return result(
        summary={"suggestions": len(rows), "failing": sum(not r["ok"] for r in rows)},
        tables=[
            table(
                "What to change",
                [*GOVERNING_COLUMNS, ("suggestion", "What usually helps")],
                rows,
            )
        ],
        notes=[
            (
                "General advice by the kind of check. Design Reinforcement works out the bars that "
                "pass, and Iterate Sizes the sections."
            )
        ]
        if rows
        else [f"All members pass and none is above {limit:g}."],
    )


@feature(
    "femCode.checkLog",
    "Check Log",
    part="fem",
    fields=[],
    requires_project=True,
)
def check_log(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Write a log of the design checks (time, code pack, every member with its governing check)
    to 08 FEM/exports."""
    from datetime import datetime

    rows = _governing_rows(design_results.members(ctx))
    with in_force(ctx.root):
        pack = str(code_context.code_name())
    kinds = []
    for kind in dict.fromkeys(r["kind"] for r in rows):
        found = [r for r in rows if r["kind"] == kind]
        kinds.append(
            {
                "kind": kind,
                "members": len(found),
                "failing": sum(not r["ok"] for r in found),
                "maxUtilisation": found[0]["utilisation"],
                "worstMember": found[0]["member"],
                "governing": found[0]["governing"],
            }
        )
    head = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "codePack": pack,
        "membersChecked": len(rows),
        "passing": sum(r["ok"] for r in rows),
        "failing": sum(not r["ok"] for r in rows),
    }
    finite = [
        {**r, "utilisation": r["utilisation"] if math.isfinite(r["utilisation"]) else None}
        for r in rows
    ]
    path = export_fem_file(ctx, "design-check-log.json", format_json({**head, "members": finite}))
    return result(
        summary={**head, "logPath": str(path)},
        tables=[
            table(
                "Checks by kind of member",
                [
                    ("kind", "Kind"),
                    ("members", "Members"),
                    ("failing", "Failing"),
                    ("maxUtilisation", "Highest DCR"),
                    ("worstMember", "Member"),
                    ("governing", "Governing check"),
                ],
                kinds,
            )
        ],
        notes=[f"Log with every member written to {path}"],
    )


@feature(
    "femCode.assumptionRegister",
    "Assumption Register",
    part="fem",
    fields=[],
    requires_project=False,
)
def assumption_register(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """The basis of the strength checks as the code pack in force states it, and the project
    settings that go with it."""
    settings = load_settings(ctx)
    titles = {
        "basis": "Design method",
        "phi": "Strength reduction factor",
        "beam_shear": "Beam shear strength",
        "axial_cap": "Largest axial compression",
    }
    with in_force(ctx.root):
        basis = design_check.strength_basis()
        pack = str(code_context.code_name())
    rows = [{"assumption": "Design code", "value": pack, "source": "Project settings"}]
    rows += [
        {
            "assumption": titles.get(key, _spaced(key.replace("_", " "))),
            "value": re.sub(r"^\((.*)\)$", r"\1", str(value).strip()),
            "source": "Code pack",
        }
        for key, value in basis.items()
        if str(value).strip()
    ]
    aggregate = getattr(getattr(settings, "construction", None), "aggregate", None)
    rows.append(
        {
            "assumption": "Aggregate type",
            "value": str(getattr(aggregate, "value", aggregate)) if aggregate else "Not set",
            "source": "Project settings",
        }
    )
    return result(
        summary={"assumptionsRecorded": len(rows), "codePack": pack},
        tables=[
            table(
                "Design assumption register",
                [("assumption", "Assumption"), ("value", "Setting"), ("source", "From")],
                rows,
            )
        ],
    )


@feature(
    "femCode.reviewerNotes",
    "Reviewer Notes",
    part="fem",
    fields=[
        text("reviewer", "Reviewer name", ""),
        text("comment", "Review note", ""),
        select(
            "status",
            "Review decision",
            [
                ("Accepted", "Accepted"),
                ("Commented", "Commented"),
                ("ActionRequired", "Action Required"),
            ],
            "Commented",
        ),
    ],
    requires_project=True,
)
def reviewer_notes(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Attach peer-review comments tied to governing DCR checks and maintain review register."""
    import json
    from datetime import datetime

    if not values["reviewer"].strip() or not values["comment"].strip():
        raise FeatureInputError("Enter the reviewer's name and the review note to record.")
    members = design_results.members(ctx)
    peak_dcr = max((m["utilisation"] for m in members), default=0.0)
    failing = sum(1 for m in members if not m["ok"])
    entry = {
        "reviewer": values["reviewer"].strip(),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "membersChecked": len(members),
        "peakDcr": round(peak_dcr, 3),
        "failingMembers": failing,
        "status": values["status"],
        "comment": values["comment"].strip(),
    }
    reg_file = ctx.path("08 FEM/exports/reviewer-notes.json")
    register: list[dict[str, Any]] = []
    if reg_file is not None and reg_file.exists():
        try:
            loaded = json.loads(reg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                register = [r for r in loaded if isinstance(r, dict)]
        except ValueError:
            register = []
    register.append(entry)
    export_fem_file(ctx, "reviewer-notes.json", json.dumps(register, indent=2) + "\n")
    md = [
        "# Design Peer Review Log",
        "",
        "| Date | Reviewer | Members | Peak DCR | Failing | Status | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in register:
        md.append(
            f"| {r['date']} | {r['reviewer']} | {r['membersChecked']} | {r['peakDcr']} | {r['failingMembers']} | {r['status']} | {r['comment']} |"
        )
    path = export_fem_file(ctx, "reviewer-notes.md", "\n".join(md) + "\n")
    return result(
        summary={
            "reviewer": entry["reviewer"],
            "peakDcr": entry["peakDcr"],
            "failingMembers": failing,
            "noteCount": len(register),
            "notePath": str(path),
        },
        tables=[
            table(
                "Peer review log",
                [
                    ("reviewer", "Reviewer"),
                    ("membersChecked", "Members"),
                    ("peakDcr", "Peak DCR"),
                    ("status", "Status"),
                    ("comment", "Comment"),
                ],
                register,
            )
        ],
        notes=[f"Review entry appended ({len(register)} total) and saved to {path}."],
    )


@feature(
    "femCode.calculationTrace",
    "Calculation Trace",
    part="fem",
    fields=[text("memberId", "Member (blank = most utilised)", "")],
    requires_project=True,
)
def calculation_trace(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """How each check of one member was worked out: the clause, the inputs and the terms of the
    resistance."""
    m = design_results.one_member(ctx, values["memberId"])
    rows = _check_rows(m)
    return result(
        summary={
            "member": m["member"],
            "tracedChecks": len(rows),
            "withClause": sum(bool(r["clause"]) for r in rows),
        },
        tables=[
            table(
                f"Trace of the checks of {m['member']}",
                [
                    ("check", "Check"),
                    ("clause", "Clause"),
                    ("combination", "Combination"),
                    ("note", "Derivation"),
                ],
                rows,
            )
        ],
        notes=["Where the clause is empty, the name or the derivation of the check names it."],
    )


@feature(
    "femCode.designVersionCompare",
    "Design Version Compare",
    part="fem",
    fields=[
        text("saveAs", "Keep this design as (blank = only compare)", ""),
        text("compareWith", "Compare with (blank = the last kept)", ""),
    ],
    requires_project=True,
)
def design_version_compare(ctx: FeatureContext, values: dict[str, Any]) -> dict[str, Any]:
    """Compare the design checks now with a design kept before: the members whose utilisation,
    status or type changed. Give a name to keep the design of now."""
    import json
    from datetime import datetime

    now = {
        m["member"]: {
            "utilisation": m["utilisation"] if math.isfinite(m["utilisation"]) else None,
            "ok": m["ok"],
            "type": m.get("type"),
        }
        for m in design_results.members(ctx)
    }
    digest = hashlib.sha256(format_json(now).encode("utf-8")).hexdigest()[:12]
    store = ctx.path("08 FEM/exports/design-versions.json")
    kept: list[dict[str, Any]] = []
    if store is not None and store.exists():
        try:
            kept = json.loads(store.read_text(encoding="utf-8"))
        except ValueError as error:
            raise FeatureInputError(
                "08 FEM/exports/design-versions.json cannot be read: rename or remove it."
            ) from error
    wanted, name = values["compareWith"].strip(), values["saveAs"].strip()
    before = next((v for v in reversed(kept) if not wanted or v["name"] == wanted), None)
    if wanted and before is None:
        names = ", ".join(v["name"] for v in kept) or "none"
        raise FeatureInputError(f"No design is kept as '{wanted}'. Kept: {names}.")
    if name in {v["name"] for v in kept}:
        raise FeatureInputError(f"A design is already kept as '{name}': choose another name.")
    notes, rows = [], []
    if before is None:
        notes.append("No design is kept yet, so there is nothing to compare with.")
    else:
        old = before["members"]
        for member in [*now, *(m for m in old if m not in now)]:
            a, b = old.get(member), now.get(member)
            if a == b:
                continue
            shares = [v["utilisation"] if v else None for v in (a, b)]
            rows.append(
                {
                    "member": member,
                    "change": "Added" if a is None else "Removed" if b is None else "Changed",
                    "typeBefore": a and a["type"],
                    "typeNow": b and b["type"],
                    "before": shares[0],
                    "now": shares[1],
                    "difference": shares[1] - shares[0] if None not in shares else None,
                    "statusBefore": a and ("OK" if a["ok"] else "Fail"),
                    "statusNow": b and ("OK" if b["ok"] else "Fail"),
                }
            )
        rows.sort(key=lambda r: -abs(r["difference"] or 0.0))
        notes.append(f"Compared with '{before['name']}', kept {before['date']}.")
        if not rows:
            notes.append("Nothing changed: every member has the same type, status and ratio.")
    if name:
        kept.append(
            {
                "name": name,
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
                "digest": digest,
                "members": now,
            }
        )
        export_fem_file(ctx, "design-versions.json", format_json(kept))
        notes.append(f"The design of now is kept as '{name}'.")
    return result(
        summary={
            "designDigest": digest,
            "comparedWith": before and before["name"],
            "membersCompared": len(now) if before else 0,
            "changed": len(rows) if before else None,
            "keptVersions": len(kept),
        },
        tables=[
            table(
                "Changed members",
                [
                    ("member", "Member"),
                    ("change", "Change"),
                    ("typeBefore", "Type before"),
                    ("typeNow", "Type now"),
                    ("before", "DCR before"),
                    ("now", "DCR now"),
                    ("difference", "Difference"),
                    ("statusBefore", "Status before"),
                    ("statusNow", "Status now"),
                ],
                rows,
            )
        ]
        if before
        else [],
        notes=notes,
    )
