from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from automata.errors import InputValidationError


class AcceptanceMode(str, Enum):
    FINAL_STATE = "final_state"
    EMPTY_STACK = "empty_stack"
    FINAL_STATE_AND_EMPTY_STACK = "final_state_and_empty_stack"


def normalize_finite_input(simulation_input):
    if isinstance(simulation_input, str):
        tokens = tuple(simulation_input)
        bookkeeping_key = simulation_input
    else:
        try:
            tokens = tuple(iter(simulation_input))
        except TypeError as error:
            raise InputValidationError(
                "Simulation input must be a string or iterable of tokens") from error
        bookkeeping_key = tokens

    for token in tokens:
        try:
            hash(token)
        except TypeError as error:
            raise InputValidationError(
                f"Simulation input token must be hashable: {token!r}") from error
        if token == "":
            raise InputValidationError(
                "Epsilon is not a valid runtime input token")
    return tokens, bookkeeping_key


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
