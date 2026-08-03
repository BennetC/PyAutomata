from dataclasses import dataclass
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional

from automata.errors import InputValidationError, TransitionValidationError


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
    if isinstance(value, Mapping):
        return tuple((_immutable(key), _immutable(item))
                     for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_immutable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_immutable(item) for item in value), key=repr))
    return value


def _materialize_container(value, field_name, reject_mapping=True):
    if value is None or isinstance(value, (str, bytes)):
        raise TransitionValidationError(
            f"SimulationResult.{field_name} must be an iterable container")
    if reject_mapping and isinstance(value, Mapping):
        raise TransitionValidationError(
            f"SimulationResult.{field_name} does not accept mapping shapes")
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_immutable(item) for item in value), key=repr))
    try:
        return tuple(value)
    except TypeError as error:
        raise TransitionValidationError(
            f"SimulationResult.{field_name} must be an iterable container") from error


def _materialize_nested_containers(value, field_name):
    outer = _materialize_container(value, field_name)
    normalized = []
    for item in outer:
        inner = _materialize_container(item, field_name)
        normalized.append(tuple(_immutable(element) for element in inner))
    return tuple(normalized)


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
        if not isinstance(self.accepted, bool):
            raise TransitionValidationError(
                "SimulationResult.accepted must be exactly bool")
        if self.state is not None and not isinstance(self.state, str):
            raise TransitionValidationError(
                "SimulationResult.state must be str or None")
        if (isinstance(self.steps, bool) or not isinstance(self.steps, int) or
                self.steps < 0):
            raise TransitionValidationError(
                "SimulationResult.steps must be a nonnegative integer")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TransitionValidationError(
                "SimulationResult.reason must be str or None")
        states = _materialize_container(self.states, "states")
        if any(not isinstance(state, str) for state in states):
            raise TransitionValidationError(
                "SimulationResult states must contain only strings")
        object.__setattr__(self, "states", states)
        if isinstance(self.output, (Mapping, set, frozenset)):
            output = _immutable(self.output)
        else:
            output = _materialize_container(
                self.output, "output", reject_mapping=False)
            output = tuple(_immutable(item) for item in output)
        object.__setattr__(self, "output", output)
        object.__setattr__(
            self, "stacks",
            _materialize_nested_containers(self.stacks, "stacks"))
        object.__setattr__(
            self, "tapes",
            _materialize_nested_containers(self.tapes, "tapes"))
        head_positions = _materialize_container(
            self.head_positions, "head_positions")
        object.__setattr__(self, "head_positions", head_positions)
        if any(
                isinstance(position, bool) or not isinstance(position, int) or
                position < 0 for position in self.head_positions):
            raise TransitionValidationError(
                "SimulationResult head positions must be nonnegative integers")

    def __bool__(self):
        return self.accepted
