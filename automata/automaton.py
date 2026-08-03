import math
from numbers import Real

from automata.errors import (
    DuplicateTransitionError,
    DuplicateStateError,
    InvalidSelectorError,
    StateNotFoundError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.state import (
    By,
    State,
    AutomatonState,
    MooreState,
    validate_state_identity,
)
from automata.simulation import SimulationResult, normalize_finite_input
from automata.transition import Transition, MealyTransition


class Automaton:
    def __init__(self, name, description, automaton_type, allow_partial=False):
        if not isinstance(allow_partial, bool):
            raise TransitionValidationError(
                "allow_partial must be exactly bool")
        self.type = automaton_type
        self.name = name
        self.description = description
        self.states = {}
        self.initial_state = None
        self.current_state = None
        self.current_states = None
        self.alphabet = set()
        self.stack_alphabet = set('|')
        self.allow_partial = allow_partial
        self.inputs = []
        self.deterministic = True
        self.output = {}
        self.last_result = None
        self.simulation_result = None

        if self.type not in [
                "DPDA", "NPDA", "MSPDA", "Turing",
                "Multi-Tape Turing"]:
            self.add_transition = self._add_transition

    def _publish_result(self, result):
        self.last_result = result
        self.simulation_result = {
            "accepted": result.accepted,
            "state": result.state,
            "states": result.states,
            "output": result.output,
            "stacks": result.stacks,
            "tapes": result.tapes,
            "head_positions": result.head_positions,
            "steps": result.steps,
            "reason": result.reason,
        }
        return result

    def process_input(self, simulation_input):
        self._require_initial_state()
        self.current_state = self.initial_state
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        output = []
        steps = 0

        if self.type == "MOORE":
            output.append(self.current_state.output)

        for symbol in tokens:
            if symbol not in self.alphabet:
                return self._finish_finite_result(
                    bookkeeping_key, False, output, steps, "invalid_symbol")
            transition = self.current_state.transitions.get(symbol)
            if not transition:
                return self._finish_finite_result(
                    bookkeeping_key, False, output, steps,
                    "missing_transition")
            if self.type == "MEALY":
                output.append(transition.output)
            self.current_state = transition.target
            steps += 1
            if self.type == "MOORE":
                output.append(self.current_state.output)

        if self.type == 'DFA':
            accepted = self.current_state.is_final
        else:
            accepted = True
        return self._finish_finite_result(
            bookkeeping_key, accepted, output, steps, "halted")

    def _finish_finite_result(
            self, bookkeeping_key, accepted, output, steps, reason):
        result = SimulationResult(
            accepted=accepted,
            state=self.current_state.name,
            output=tuple(output),
            steps=steps,
            reason=reason,
        )
        if self.type == "DFA":
            self.output[bookkeeping_key] = {
                "state": result.state,
                "accepted": result.accepted,
            }
        else:
            self.output[bookkeeping_key] = {
                "output": list(result.output),
                "state": result.state,
            }
        return self._publish_result(result)

    def add_state(self, name, state_id=None, is_final=False, output=None):
        if not isinstance(is_final, bool):
            raise TransitionValidationError(
                "is_final must be exactly bool")
        if self.type == "MOORE":
            try:
                hash(output)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Moore output must be hashable: {output!r}") from error
        if state_id is None:
            used_integer_ids = {
                state.id for state in self.states.values()
                if isinstance(state.id, int) and not isinstance(state.id, bool)
            }
            state_id = 1
            while state_id in used_integer_ids:
                state_id += 1
        validate_state_identity(name, state_id)
        if name in self.states:
            raise DuplicateStateError(f"Duplicate state name: {name!r}")
        if any(state.id == state_id for state in self.states.values()):
            raise DuplicateStateError(f"Duplicate state ID: {state_id!r}")
        if self.type == "MOORE":
            if output not in self.stack_alphabet:
                self.stack_alphabet.add(output)
            state = MooreState(name, state_id, output)
        elif self.type in [
                "DFA", "NFA", "NPDA", "DPDA", "MSPDA", "Turing",
                "Multi-Tape Turing"]:
            state = AutomatonState(name, state_id, is_final)
        else:
            state = State(name, state_id)
        state.transitions = {}
        self.states[name] = state
        if not self.initial_state:
            self.initial_state = state
            self.current_state = state

    def _require_initial_state(self):
        if self.initial_state is None:
            self.current_state = None
            if self.type in {"NFA", "NPDA"}:
                self.current_states = set()
            if self.type in {"DPDA", "NPDA"}:
                self.stack = list(self._configured_initial_stack)
            if self.type == "MSPDA":
                self.stacks = [
                    list(stack) for stack in self._configured_initial_stacks]
            if self.type == "Turing":
                self.tape = [self.blank_symbol, self.blank_symbol]
                self.head_position = 1
            if self.type == "Multi-Tape Turing":
                self.tapes = [
                    [self.blank_symbol, self.blank_symbol]
                    for _ in range(self.tape_amount)]
                self.head_positions = [1 for _ in range(self.tape_amount)]
            raise StateNotFoundError("Initial state is not configured")

    @staticmethod
    def _validate_bool(value, field_name):
        if not isinstance(value, bool):
            raise TransitionValidationError(
                f"{field_name} must be exactly bool")
        return value

    @staticmethod
    def _validate_optional_bool(value, field_name):
        if value is not None and not isinstance(value, bool):
            raise TransitionValidationError(
                f"{field_name} must be exactly bool or None")
        return value

    def _get_source_and_target(self, by, source, target):
        return self._get_state(source, by), self._get_state(target, by)

    def _get_state(self, identifier, by):
        if by == By.NAME:
            for state in self.states.values():
                if state.name == identifier:
                    return state
            raise StateNotFoundError(
                f"State not found by name: {identifier!r}")
        if by == By.ID:
            for state in self.states.values():
                if state.id == identifier:
                    return state
            raise StateNotFoundError(
                f"State not found by ID: {identifier!r}")
        raise InvalidSelectorError(f"Invalid state selector: {by!r}")

    def _add_transition(self, source, target, symbols, output=None, x=0, y=0, by=By.NAME):
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        symbol_batch = list(symbols) if isinstance(symbols, list) else [symbols]
        if not symbol_batch:
            raise TransitionValidationError(
                "Transition symbol batch must not be empty")
        for symbol in symbol_batch:
            try:
                hash(symbol)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Transition symbol must be hashable: {symbol!r}") from error
            if symbol == "":
                raise TransitionValidationError(
                    "Empty transition symbols require the NFA epsilon API")
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or
                    isinstance(coordinate, bool) or
                    not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        if self.type == "MEALY":
            try:
                hash(output)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Mealy output must be hashable: {output!r}") from error

        pending_keys = set()
        for symbol in symbol_batch:
            if self.type == "NFA":
                key = (symbol, target_state.id)
                existing = source_state.transitions.get(symbol, [])
                if not isinstance(existing, list):
                    existing = [existing]
                duplicate = any(
                    transition.target is target_state for transition in existing)
            else:
                key = symbol
                duplicate = symbol in source_state.transitions
            if duplicate or key in pending_keys:
                raise DuplicateTransitionError(
                    f"Duplicate transition for symbol {symbol!r}")
            pending_keys.add(key)

        transitions = []
        for symbol in symbol_batch:
            if self.type == "MEALY":
                transition = MealyTransition(
                    symbol, source_state, target_state, output, x=x, y=y)
            else:
                transition = Transition(
                    symbol, source_state, target_state, x=x, y=y)
            transitions.append((symbol, transition))

        self.alphabet.update(symbol_batch)
        if self.type == "MEALY":
            self.stack_alphabet.add(output)
        for symbol, transition in transitions:
            if self.type == "NFA":
                source_state.transitions.setdefault(symbol, []).append(transition)
            else:
                source_state.transitions[symbol] = transition
            source_state.used_symbols.add(symbol)

    def add_input(self, simulation_input):
        self.inputs.append(simulation_input)

    def set_initial_state(self, identifier, by=By.NAME):
        self.initial_state = self._get_state(identifier, by)
        self.current_state = self.initial_state

    def check_automaton(self):
        if self.allow_partial:
            return True

        incomplete_states = {}
        for state in self.states.values():
            missing = self.alphabet - state.used_symbols
            if missing:
                incomplete_states[state.name] = [symbol for symbol in missing]

        if incomplete_states:
            formatted_states = [
                f"State {state}: {', '.join(map(str, missing_symbols))}"
                for state, missing_symbols in incomplete_states.items()
            ]
            error_message = "\n".join(formatted_states)
            raise TransitionValidationError(
                f"Automaton is incomplete:\n{error_message}")
        return True

    def auto_complete(self):
        if self.type != "DFA":
            raise UnsupportedOperationError(
                f"auto_complete is not supported for {self.type}")

        missing_edges = [
            (state.name, symbol)
            for state in self.states.values()
            for symbol in self.alphabet - state.used_symbols
        ]
        if not missing_edges:
            return self

        trap_name = "__trap__"
        suffix = 1
        while trap_name in self.states:
            trap_name = f"__trap__{suffix}"
            suffix += 1

        self.add_state(trap_name, is_final=False)
        for state_name, symbol in missing_edges:
            self.add_transition(state_name, trap_name, symbol)
        for symbol in self.alphabet:
            self.add_transition(trap_name, trap_name, symbol)
        return self
