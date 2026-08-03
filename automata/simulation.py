from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class AcceptanceMode(str, Enum):
    FINAL_STATE = "final_state"
    EMPTY_STACK = "empty_stack"
    FINAL_STATE_AND_EMPTY_STACK = "final_state_and_empty_stack"


def _immutable(value):
    if isinstance(value, dict):
        return tuple((_immutable(key), _immutable(item))
                     for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_immutable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_immutable(item) for item in value), key=repr))
    return value


@dataclass(frozen=True, slots=True)
class SimulationResult:
    accepted: bool
    state: Optional[str] = None
    states: tuple[str, ...] = ()
    output: tuple[Any, ...] = ()
    stacks: tuple[tuple[Any, ...], ...] = ()
    tapes: tuple[tuple[Any, ...], ...] = ()
    head_positions: tuple[int, ...] = ()
    steps: int = 0
    reason: Optional[str] = "halted"

    def __post_init__(self):
        for field_name in (
                "states", "output", "stacks", "tapes", "head_positions"):
            object.__setattr__(self, field_name,
                               _immutable(getattr(self, field_name)))

    def __bool__(self):
        return self.accepted
