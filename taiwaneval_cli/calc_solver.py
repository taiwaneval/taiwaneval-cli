"""Keep terminal provider failures out of the Calc integer scorer."""

from inspect_ai.event import ModelEvent
from inspect_ai.log import transcript
from inspect_ai.solver import Generate, Solver, TaskState, solver


def provider_failed(response: object) -> bool:
    if not isinstance(response, dict):
        return False
    if response.get("error"):
        return True
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    choice = choices[0]
    return bool(choice.get("error")) or choice.get("finish_reason") == "error"


@solver
def checked_generate() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state = await generate(state)
        # Inspect maps finish_reason=error to unknown. Only the final call
        # determines whether generation failed after any successful retry.
        for event in reversed(transcript().events):
            if isinstance(event, ModelEvent) and event.call:
                if provider_failed(event.call.response):
                    raise RuntimeError("calc_provider_error")
                break
        return state

    return solve
