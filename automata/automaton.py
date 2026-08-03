from automata.errors import (
    DuplicateStateError,
    InvalidSelectorError,
    StateNotFoundError,
)
from automata.state import (
    By,
    State,
    AutomatonState,
    MooreState,
    validate_state_identity,
)
from automata.simulation import SimulationResult
from automata.transition import Transition, MealyTransition


class Automaton:
    def __init__(self, name, description, automaton_type, allow_partial=False):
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

        if self.type not in ["DPDA", "NPDA", "Turing"]:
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
        self.current_state = self.initial_state
        output = []
        steps = 0

        if self.type == "MOORE":
            output.append(self.current_state.output)

        for symbol in simulation_input:
            if symbol not in self.alphabet:
                return self._finish_finite_result(
                    simulation_input, False, output, steps, "invalid_symbol")
            transition = self.current_state.transitions.get(symbol)
            if not transition:
                return self._finish_finite_result(
                    simulation_input, False, output, steps,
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
            simulation_input, accepted, output, steps, "halted")

    def _finish_finite_result(
            self, simulation_input, accepted, output, steps, reason):
        result = SimulationResult(
            accepted=accepted,
            state=self.current_state.name,
            output=tuple(output),
            steps=steps,
            reason=reason,
        )
        if self.type == "DFA":
            self.output[simulation_input] = {
                "state": result.state,
                "accepted": result.accepted,
            }
        else:
            self.output[simulation_input] = {
                "output": list(result.output),
                "state": result.state,
            }
        return self._publish_result(result)

    def add_state(self, name, state_id=None, is_final=False, output=None):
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
        elif self.type in ["DFA", "NFA", "NPDA", "DPDA", "Turing"]:
            state = AutomatonState(name, state_id, is_final)
        else:
            state = State(name, state_id)
        state.transitions = {}
        self.states[name] = state
        if not self.initial_state:
            self.initial_state = state
            self.current_state = state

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
        if isinstance(symbols, list):
            for symbol in symbols:
                if symbol not in self.alphabet:
                    self.alphabet.add(symbol)

            source_state, target_state = self._get_source_and_target(by, source, target)

            for symbol in symbols:
                if self.type == "MEALY":
                    if output not in self.stack_alphabet:
                        self.stack_alphabet.add(output)
                    transition = MealyTransition(
                        symbol=symbol,
                        source=source_state,
                        target=target_state,
                        output=output,
                        x=x, y=y
                    )
                else:
                    transition = Transition(
                        symbol=symbol,
                        source=source_state,
                        target=target_state,
                        x=x, y=y
                    )

                # For NFAs, store multiple transitions per symbol
                if self.type == "NFA":
                    if symbol not in source_state.transitions:
                        source_state.transitions[symbol] = []
                    source_state.transitions[symbol].append(transition)
                else:
                    # For DFAs and other types, keep the original behavior
                    if symbol in source_state.transitions:
                        raise ValueError(f"Duplicate transition found for symbol '{symbol}'")
                    source_state.transitions[symbol] = transition

                source_state.used_symbols.add(symbol)

        else:
            if symbols not in self.alphabet:    
                self.alphabet.add(symbols)

            source_state, target_state = self._get_source_and_target(by, source, target)

            if self.type == "MEALY":
                if output not in self.stack_alphabet:
                    self.stack_alphabet.add(output)
                transition = MealyTransition(
                    symbols, source_state, target_state, output, x=x, y=y)
            else:
                transition = Transition(
                    symbols, source_state, target_state, x=x, y=y)

            # For NFAs, store multiple transitions
            if self.type == "NFA":
                if symbols not in source_state.transitions:
                    source_state.transitions[symbols] = []
                source_state.transitions[symbols].append(transition)
            else:
                # For DFAs and other types, keep original behavior
                if symbols in source_state.transitions:
                    raise ValueError(f"Duplicate transition found for symbol '{symbols}'")
                source_state.transitions[symbols] = transition

            source_state.used_symbols.add(symbols)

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
            raise ValueError(f"Automaton is incomplete:\n{error_message}")
        return True

    def auto_complete(self):
        if self.type == "NFA":
            return
        for state in self.states.values():
            missing = self.alphabet - state.used_symbols
            if missing:
                pass
        # Logic for completing transitions would go here
