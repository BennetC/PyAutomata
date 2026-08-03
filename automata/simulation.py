from dataclasses import dataclass
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional

from automata.errors import InputValidationError, TransitionValidationError


class AcceptanceMode(str, Enum):
    FINAL_STATE = "final_state"
    EMPTY_STACK = "empty_stack"
    BOTH = "both"

    @classmethod
    def _missing_(cls, value):
        if (isinstance(value, str)
                and value == "final_state_and_empty_stack"):
            return cls.BOTH
        return None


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
    halt_reason: str = "halted"
    final_states: tuple[str, ...] = ()
    input_tokens: tuple[Any, ...] = ()
    consumed: int = 0
    output: tuple[Any, ...] = ()
    steps: int = 0
    stacks: Optional[tuple[tuple[Any, ...], ...]] = None
    tapes: Optional[tuple[tuple[Any, ...], ...]] = None
    head_positions: Optional[tuple[int, ...]] = None

    def __post_init__(self):
        if not isinstance(self.accepted, bool):
            raise TransitionValidationError(
                "SimulationResult.accepted must be exactly bool")
        if (isinstance(self.steps, bool) or not isinstance(self.steps, int) or
                self.steps < 0):
            raise TransitionValidationError(
                "SimulationResult.steps must be a nonnegative integer")
        if not isinstance(self.halt_reason, str) or self.halt_reason == "":
            raise TransitionValidationError(
                "SimulationResult.halt_reason must be a non-empty string")
        states = _materialize_container(self.final_states, "final_states")
        if any(not isinstance(state, str) or state == "" for state in states):
            raise TransitionValidationError(
                "SimulationResult.final_states must contain non-empty strings")
        object.__setattr__(self, "final_states", tuple(sorted(set(states))))
        tokens = _materialize_container(
            self.input_tokens, "input_tokens", reject_mapping=True)
        for token in tokens:
            try:
                hash(token)
            except TypeError as error:
                raise TransitionValidationError(
                    "SimulationResult.input_tokens must be hashable") from error
            if token == "":
                raise TransitionValidationError(
                    "SimulationResult.input_tokens cannot contain epsilon")
        object.__setattr__(self, "input_tokens", tokens)
        if (isinstance(self.consumed, bool)
                or not isinstance(self.consumed, int)
                or self.consumed < 0 or self.consumed > len(tokens)):
            raise TransitionValidationError(
                "SimulationResult.consumed must be a valid token count")
        if isinstance(self.output, (Mapping, set, frozenset)):
            object.__setattr__(self, "output", _immutable(self.output))
        else:
            output = _materialize_container(
                self.output, "output", reject_mapping=False)
            object.__setattr__(self, "output", tuple(
                _immutable(item) for item in output))
        if self.stacks is not None:
            object.__setattr__(self, "stacks",
                               _materialize_nested_containers(
                                   self.stacks, "stacks"))
        if self.tapes is not None:
            object.__setattr__(self, "tapes",
                               _materialize_nested_containers(
                                   self.tapes, "tapes"))
        if (self.tapes is None) != (self.head_positions is None):
            raise TransitionValidationError(
                "SimulationResult.tapes and head_positions must appear together")
        if self.head_positions is not None:
            head_positions = _materialize_container(
                self.head_positions, "head_positions")
            object.__setattr__(self, "head_positions", head_positions)
        if self.head_positions is not None and any(
                isinstance(position, bool) or not isinstance(position, int) or
                position < 0 for position in self.head_positions):
            raise TransitionValidationError(
                "SimulationResult head positions must be nonnegative integers")
        if self.tapes is not None:
            if len(self.tapes) != len(self.head_positions):
                raise TransitionValidationError(
                    "SimulationResult tape/head arity must match")
            if any(position >= len(tape) for tape, position in zip(
                    self.tapes, self.head_positions)):
                raise TransitionValidationError(
                    "SimulationResult head position must address its tape")

    def __bool__(self):
        return self.accepted
