"""``run.step`` of SAEngine FEM on its own: the steps of 08 FEM alone
(:func:`saengine.pipeline.steps.run_fem`). In the single app :mod:`.run` has them all."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from saengine.actions.catalogue._util import Params, open_saved, ran
from saengine.actions.registry import action
from saengine.actions.result import ActionResult
from saengine.actions.view import ProjectView

STEPS: dict[str, tuple[str, ...]] = {
    "derive": ("derive",),
    "analyse": ("derive", "analysis", "ssi"),
    "design": ("design",),
}


class StepParams(Params):
    step: Literal["derive", "analyse", "design", "analysis", "ssi", "pushover"] = Field(
        description="derive (the analysis model), analyse, design (the member checks); or one "
        "step alone: analysis, ssi, pushover."
    )
    strict: bool = Field(default=True, description="Fail the action when a step fails.")


@action(
    "run.step",
    summary="Run part of the analysis: derive (the analysis model), analyse or design (member "
    "checks); or analysis, ssi or pushover alone.",
    params=StepParams,
    parts=("fem",),
    kind="run",
    example={"step": "analyse"},
)
def run_step(view: ProjectView, p: StepParams) -> ActionResult:
    from saengine.actions.run import current_should_stop
    from saengine.pipeline.steps import run_fem

    steps = STEPS.get(p.step) or (p.step,)
    return ran(run_fem(open_saved(view), steps, should_stop=current_should_stop()), p.strict)
