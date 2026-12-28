# SAEngine: Structural Analysis Engine
# Copyright (C) 2026 SAEngine contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""The tables of the last analysis as the feature windows read them.

:mod:`saengine.fem.result_tables` answers a table as column titles with their units ("M3 [kN·m]
max") and rows as lists. This is the only place that takes them apart: a window asks for a value
by its short name ("M3max") and is refused a name the table does not have, so it can never show
another column, or a zero, in its place."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from saengine.features import FeatureContext, FeatureInputError
from saengine.features.fem_common import require_results
from saengine.fem import result_tables

_TITLE = re.compile(r"^(?P<name>[^\[]+?)\s*(?:\[(?P<unit>[^\]]*)\])?\s*(?P<side>min|max)?$")
_COMBINED = ("combination", "spectrum")


@dataclass(frozen=True)
class ResultTable:
    """One table: ``columns`` are (key, title, unit), ``rows`` records by those keys."""

    key: str
    label: str
    title: str
    columns: list[tuple[str, str, str]]
    rows: list[dict[str, Any]]
    notes: list[str]

    def has(self, *keys: str) -> bool:
        return set(keys) <= {c[0] for c in self.columns}

    def need(self, *keys: str) -> None:
        """Refuse when the table has no such column."""
        have = [c[0] for c in self.columns]
        missing = [k for k in keys if k not in have]
        if missing:
            raise FeatureInputError(
                f"{self.title} has no {', '.join(missing)}; it has {', '.join(have)}."
            )


def _column(title: str) -> tuple[str, str, str]:
    found = _TITLE.match(title.strip())
    if found is None:
        return title, title, ""
    side = found["side"] or ""
    name = found["name"].strip()
    return name + side, f"{name} {side}".strip(), found["unit"] or ""


def entries(ctx: FeatureContext, table_id: str) -> list[dict[str, Any]]:
    """The results that have the table, in the order of the analysis; refused without any."""
    out_dir, model_path = require_results(ctx)
    found = [
        e
        for e in result_tables.table_index(out_dir, model_path)["results"]
        if any(t["id"] == table_id for t in e["tables"])
    ]
    if not found:
        raise FeatureInputError(f"The last analysis has no {table_id} table.")
    return found


def code(entry: dict[str, Any]) -> str:
    """The short name of a load case ("EX" of "EX: Earthquake in X"); a combination's label."""
    label = str(entry["label"])
    return label.split(":")[0].strip() if entry["group"] == "case" else label


def choose(found: list[dict[str, Any]], wanted: str = "") -> dict[str, Any]:
    """The result called ``wanted``: its code or key, else the only label holding it.
    Without a name: the first design combination, else the first case."""
    name = wanted.strip().lower()
    if not name:
        return next((e for e in found if e["group"] in _COMBINED), found[0])
    for entry in found:
        if name in (code(entry).lower(), str(entry["key"]).lower(), str(entry["label"]).lower()):
            return entry
    holding = [e for e in found if name in str(e["label"]).lower()]
    if len(holding) == 1:
        return holding[0]
    if holding:
        raise FeatureInputError(
            f"'{wanted.strip()}' fits {len(holding)} results: "
            f"{'; '.join(str(e['label']) for e in holding[:6])}{'; ...' if len(holding) > 6 else ''}. "
            "Enter one of them."
        )
    names = ", ".join(code(e) for e in found[:12]) + (", ..." if len(found) > 12 else "")
    raise FeatureInputError(f"No result is called '{wanted.strip()}'. There are: {names}.")


def read(ctx: FeatureContext, entry: dict[str, Any], table_id: str) -> ResultTable:
    """The table of one result."""
    out_dir, model_path = require_results(ctx)
    try:
        raw = result_tables.result_table(out_dir, model_path, entry["key"], table_id)
    except ValueError as error:
        raise FeatureInputError(f"{entry['label']}: {error}.") from error
    columns = [_column(str(c)) for c in raw["columns"]]
    keys = [c[0] for c in columns]
    return ResultTable(
        key=str(entry["key"]),
        label=str(entry["label"]),
        title=str(raw["title"]),
        columns=columns,
        rows=[dict(zip(keys, row, strict=True)) for row in raw["rows"]],
        notes=[str(n) for n in raw.get("notes", [])],
    )


def pick(ctx: FeatureContext, table_id: str, wanted: str = "") -> ResultTable:
    """The table of the result called ``wanted`` (see :func:`choose`)."""
    return read(ctx, choose(entries(ctx, table_id), wanted), table_id)


def envelope(ctx: FeatureContext) -> ResultTable:
    """The least and greatest member forces over all design combinations (Pmin, Pmax, ...)."""
    return read(ctx, entries(ctx, "envelope")[0], "envelope")
