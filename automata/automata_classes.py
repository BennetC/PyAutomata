"""
This module defines the high-level classes for various types of formal automata.

Each class inherits from the base `Automaton` class and implements the specific logic
for its type, such as how it processes input strings and what constitutes a valid
transition. These are the main classes intended for user interaction.
"""

from collections import deque
from collections.abc import Mapping
import math
from numbers import Real
from typing import List, Set, Tuple, Union, Callable

from automata.automaton import Automaton
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.simulation import (
    AcceptanceMode,
    SimulationResult,
    normalize_finite_input,
)
from automata.state import By, State, AutomatonState
from automata.transition import (
    MappingType,
    MultiStackPDATransition,
    MultiTapeTuringTransition,
    PDATransition,
    Transition,
    TuringTransition,
)


class DFA(Automaton):
    """
        Represents a Deterministic Finite Automaton (DFA).

        A DFA is a finite-state machine that accepts or rejects strings of symbols.
        For each state and each symbol in the alphabet, there is exactly one
        transition to a next state.

        Attributes:
            name (str): The name of the DFA.
            description (str): A brief description of the DFA's purpose.
            allow_partial (bool): If True, allows the DFA to have states with
                                  undefined transitions for some symbols.
        """
    def __init__(self, name='DFA', description='', allow_partial=False):
        """
        Initializes a new DFA.

        Args:
            name (str, optional): The name of the automaton. Defaults to 'DFA'.
            description (str, optional): A description of the automaton. Defaults to ''.
            allow_partial (bool, optional): Whether to allow incomplete transition
                                            functions. If False, `check_automaton`
                                            will raise an error for missing transitions.
                                            Defaults to False.
        """
        super().__init__(name, description, 'DFA', allow_partial)

class MOORE(Automaton):
    def __init__(self, name='MOORE', description='', allow_partial=False):
        super().__init__(name, description, 'MOORE', allow_partial)

class MEALY(Automaton):
    def __init__(self, name='MEALY', description='', allow_partial=False):
        super().__init__(name, description,  'MEALY', allow_partial)


class NFA(Automaton):
    """
    Represents a Non-deterministic Finite Automaton (NFA).

    An NFA can have multiple possible next states for a given state and symbol,
    and can also have transitions on an empty input (ε-transitions). It accepts
    an input string if at least one possible path of execution leads to a final state.
    """
    def __init__(self, name='NFA', description=''):
        """
        Initializes a new NFA.

        Args:
            name (str, optional): The name of the automaton. Defaults to 'NFA'.
            description (str, optional): A description of the automaton. Defaults to ''.
        """
        super().__init__(name, description, 'NFA')

    # Add epsilon transitions for non-deterministic automata
    def add_epsilon_transition(self, source, target, by=By.NAME, x=0, y=0):
        """
        Adds an epsilon (ε) transition between two states.

        Args:
            source (str): The name or ID of the source state.
            target (str): The name or ID of the target state.
            by (By, optional): The attribute to use for identifying states
                               (By.NAME or By.ID). Defaults to By.NAME.
        """
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or isinstance(coordinate, bool)
                    or not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        source_state, target_state = self._get_source_and_target(by, source, target)

        existing = source_state.transitions.get("", [])
        if any(transition.target is target_state for transition in existing):
            raise DuplicateTransitionError(
                "Exact duplicate NFA epsilon transition")

        transition = Transition("", source_state, target_state, x, y)

        if "" not in source_state.transitions:
            source_state.transitions[""] = []
        source_state.transitions[""].append(transition)


    @staticmethod
    def _epsilon_closure(state):
        closure = {state}
        # Use a stack or queue to explore all reachable states via ε-transitions
        stack = [state]

        while stack:
            current_state = stack.pop()
            epsilon_transitions = current_state.transitions.get("", [])
            if not isinstance(epsilon_transitions, list):
                epsilon_transitions = [epsilon_transitions]

            for transition in epsilon_transitions:
                epsilon_state = transition.target
                if epsilon_state not in closure:
                    closure.add(epsilon_state)
                    stack.append(epsilon_state)

        return closure


    def process_input(self, simulation_input):
        """
        Processes an input string and determines if the NFA accepts it.

        This method simulates the NFA's execution by tracking all possible
        current states. After consuming the entire string, it checks if any
        of the final states are in the set of possible current states.

        Args:
            simulation_input (str): The string to be processed by the NFA.

        Returns:
            bool: True if the string is accepted, False otherwise.
        """

        self._require_initial_state()
        # Start with the initial state and every state reachable without input.
        self.current_states = self._epsilon_closure(self.initial_state)
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        steps = 0

        for symbol in tokens:
            if symbol not in self.alphabet:
                return self._finish_nfa_result(
                    bookkeeping_key, False, steps, "invalid_symbol", tokens)

            # Get all possible next states from all current states
            next_states = set()
            for current_state in self.current_states:

                # Get all transitions for the current state and symbol
                if symbol in current_state.transitions:
                    transitions = current_state.transitions[symbol]
                    if not isinstance(transitions, list):
                        transitions = [transitions]  # Handle both old and new format

                    for transition in transitions:
                        next_states.add(transition.target)

            # If no valid transitions were found, the input is rejected
            if not next_states:
                return self._finish_nfa_result(
                    bookkeeping_key, False, steps, "missing_transition", tokens)

            # Include every state reachable without input after consuming the symbol.
            self.current_states = set()
            for state in next_states:
                self.current_states.update(self._epsilon_closure(state))
            steps += 1


        # After processing input, check for acceptance
        accepting_states = [state for state in self.current_states if state.is_final]

        accepted = bool(accepting_states)
        return self._finish_nfa_result(
            bookkeeping_key, accepted, steps, "halted", tokens)

    def _finish_nfa_result(
            self, bookkeeping_key, accepted, steps, reason, tokens):
        state_names = tuple(sorted(state.name for state in self.current_states))
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=state_names,
            input_tokens=tokens,
            consumed=steps,
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "states": list(result.final_states),
            "accepted": result.accepted,
        }
        return self._publish_result(result)


class DPDA(Automaton):
    """
    Represents a Deterministic Pushdown Automaton (DPDA).

    A DPDA is a finite automaton equipped with a stack. It is deterministic,
    meaning for any given state, input symbol, and stack top symbol, there is
    at most one valid transition.

    Attributes:
        initial_stack (List[str]): The list of symbols on the stack at the start.
        require_empty_stack (bool): If True, the stack must be empty (or contain
                                    only the initial marker) for a string to be
                                    accepted, in addition to being in a final state.
    """
    def __init__(
            self, name='DPDA', description='', initial_stack=None,
            require_empty_stack=False, acceptance_mode=None,
            bottom_marker=None):
        """
        Initializes a new DPDA.

        Args:
            name (str, optional): The name of the automaton. Defaults to 'DPDA'.
            description (str, optional): A description of the automaton. Defaults to ''.
            initial_stack (List[str], optional): The initial stack configuration.
                                                 Defaults to ['|'].
            require_empty_stack (bool, optional): Specifies if acceptance requires
                                                  an empty stack. Defaults to False.
        """
        Automaton._validate_bool(
            require_empty_stack, "require_empty_stack")
        super().__init__(name, description, 'DPDA')
        if initial_stack is None:
            initial_stack = ['|']  # Initialize with a bottom marker
        self.initial_stack = self._validate_stack_tokens(initial_stack)
        if bottom_marker is None:
            if len(self.initial_stack) == 1:
                bottom_marker = self.initial_stack[0]
        else:
            bottom_marker = self._validate_stack_tokens([bottom_marker])[0]
        self.bottom_marker = bottom_marker
        self._configured_initial_stack = tuple(self.initial_stack)
        self.stack: List[str] = self.initial_stack.copy()
        self.stack_alphabet: Set[str] = set(self.initial_stack)  # Initialize with a bottom marker
        if self.bottom_marker is not None:
            self.stack_alphabet.add(self.bottom_marker)
        self.require_empty_stack = require_empty_stack
        self._acceptance_mode_explicit = acceptance_mode is not None
        self.acceptance_mode = self._coerce_acceptance_mode(
            acceptance_mode if acceptance_mode is not None else
            (AcceptanceMode.BOTH
             if require_empty_stack else AcceptanceMode.FINAL_STATE))

    @staticmethod
    def _coerce_acceptance_mode(mode):
        if isinstance(mode, AcceptanceMode):
            return mode
        try:
            return AcceptanceMode(mode)
        except (TypeError, ValueError) as error:
            raise TransitionValidationError(
                f"Invalid acceptance mode: {mode!r}") from error

    @staticmethod
    def _validate_stack_tokens(tokens):
        try:
            materialized = list(tokens)
        except TypeError as error:
            raise TransitionValidationError(
                "Stack symbols must be iterable") from error
        for token in materialized:
            if token is None or token == "":
                raise TransitionValidationError(
                    "None and empty string are reserved no-pop stack guards")
            try:
                hash(token)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Stack symbol must be hashable: {token!r}") from error
        return materialized

    def _prepare_initial_stack_run(self):
        self.current_state = self.initial_state
        self.stack = list(self._configured_initial_stack)
        try:
            initial_stack = DPDA._validate_stack_tokens(self.initial_stack)
        except TransitionValidationError:
            self.initial_stack = list(self._configured_initial_stack)
            raise
        self.initial_stack = list(initial_stack)
        self._configured_initial_stack = tuple(initial_stack)
        self.stack = list(initial_stack)
        self.stack_alphabet.update(initial_stack)

    def add_transition(self, source: str, target: str, symbol: Union[List[str], str],
            stack_symbol: Union[List[str], str], stack_push: Union[List[str],
            Tuple[Callable[..., any], int]], by: By=By.NAME,
            mapping_type: MappingType = MappingType.ONE_TO_ONE,
            x=0, y=0) -> None:
        """
        Adds a transition to the DPDA.

        For a DPDA, a transition is uniquely defined by the source state,
        input symbol, and the symbol at the top of the stack.

        Args:
            source (str): The name or ID of the source state.
            target (str): The name or ID of the target state.
            symbol (str): The input symbol for the transition. Use '' for an
                          epsilon (ε) transition.
            stack_symbol (str): The symbol that must be at the top of the stack
                                to take this transition.
            stack_push (List[str]): A list of symbols to push onto the stack.
                                    The symbols are pushed in order, so the last
                                    symbol in the list will be the new top.
                                    Use an empty list `[]` to signify a pop
                                    operation with no subsequent push.
            by (By, optional): The attribute to identify states by.
                               Defaults to By.NAME.
            mapping_type (MappingType, optional): How to handle multiple symbols.

        Raises:
            ValueError: If a transition for the given (symbol, stack_symbol)
                        pair already exists from the source state, which would
                        violate determinism.

        Example:
            # In state 'q1', on input 'a', if stack top is 'Z',
            # pop 'Z', push 'A' then 'Z', and go to 'q1'.
            dpda.add_transition('q1', 'q1', 'a', 'Z', ['A', 'Z'])
        """
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or isinstance(coordinate, bool)
                    or not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        symbols = list(symbol) if isinstance(symbol, list) else [symbol]
        guards = (list(stack_symbol) if isinstance(stack_symbol, list)
                  else [stack_symbol])
        if not symbols or not guards:
            raise TransitionValidationError(
                "Transition symbol and stack-guard batches must not be empty")
        if type(mapping_type) is not MappingType:
            raise TransitionValidationError(
                f"Unsupported DPDA mapping type: {mapping_type!r}")
        if mapping_type is MappingType.ALL_TO_ALL:
            pairs = [(sym, guard) for sym in symbols for guard in guards]
        elif mapping_type is MappingType.ONE_TO_ONE:
            if len(symbols) != len(guards):
                raise TransitionValidationError(
                    "Symbol and stack-guard batches must have equal lengths")
            pairs = list(zip(symbols, guards))
        else:
            raise TransitionValidationError(
                f"Unsupported DPDA mapping type: {mapping_type!r}")

        normalized_pairs = []
        for input_symbol, guard in pairs:
            try:
                hash(input_symbol)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Input symbol must be hashable: {input_symbol!r}") from error
            normalized_guard = None if guard in (None, "") else guard
            if normalized_guard is not None:
                self._validate_stack_tokens([normalized_guard])
            normalized_pairs.append((input_symbol, normalized_guard))

        if isinstance(stack_push, list):
            push_symbols = self._validate_stack_tokens(stack_push)
        elif (isinstance(stack_push, tuple) and len(stack_push) == 2 and
              callable(stack_push[0])):
            if len(normalized_pairs) != 1:
                raise TransitionValidationError(
                    "Callable stack pushes require one transition pair")
            input_symbol, guard = normalized_pairs[0]
            try:
                expanded_push = stack_push[0](
                    stack_push[1], input_symbol, guard)
            except Exception as error:
                raise TransitionValidationError(
                    "Callable DPDA stack push failed") from error
            push_symbols = self._validate_stack_tokens(expanded_push)
        else:
            raise TransitionValidationError(
                "stack_push must be a list or supported Push tuple")

        pending = []
        for input_symbol, guard in normalized_pairs:
            self._validate_dpda_determinism(
                source_state, input_symbol, guard, pending)
            pending.append((input_symbol, guard))

        transitions = [
            PDATransition(
                input_symbol, source_state, target_state, guard,
                list(push_symbols), x, y)
            for input_symbol, guard in pending
        ]
        for (input_symbol, guard), transition in zip(pending, transitions):
            source_state.transitions[(input_symbol, guard)] = transition
            source_state.used_symbols.add(input_symbol)
        self.alphabet.update(
            input_symbol for input_symbol, _ in pending if input_symbol != "")
        self.stack_alphabet.update(
            guard for _, guard in pending if guard is not None)
        self.stack_alphabet.update(push_symbols)

    def _add_single_transition(self, source: str, target: str, symbol: str, stack_symbol: str,
            stack_push: Union[List[str], Tuple[Callable[..., any], int]], by: By=By.NAME) -> None:
        self.add_transition(
            source, target, symbol, stack_symbol, stack_push, by=by)

    @staticmethod
    def _guards_overlap(left, right):
        return left is None or right is None or left == right

    def _validate_dpda_determinism(
            self, source_state, input_symbol, guard, pending):
        candidates = list(source_state.transitions) + pending
        for existing_symbol, existing_guard in candidates:
            if (input_symbol != "" and existing_symbol == input_symbol and
                    self._guards_overlap(guard, existing_guard)):
                raise DuplicateTransitionError(
                    f"Overlapping consuming transition for {input_symbol!r}")
            if (input_symbol == "" and existing_symbol == "" and
                    self._guards_overlap(guard, existing_guard)):
                raise DuplicateTransitionError(
                    "Duplicate epsilon transition for overlapping stack guard")
            if ((input_symbol == "") != (existing_symbol == "") and
                    self._guards_overlap(guard, existing_guard)):
                raise DuplicateTransitionError(
                    "Epsilon and consuming transitions overlap on stack guard")

    def follow_epsilon_transitions(self):
        """Follow all possible epsilon transitions from the current state"""
        seen = set()
        while True:
            configuration = (self.current_state.id, tuple(self.stack))
            if configuration in seen:
                break
            seen.add(configuration)
            epsilon_transition = self._find_dpda_transition("")

            if not epsilon_transition:
                break
            self._apply_dpda_transition(epsilon_transition)

    def _find_dpda_transition(self, symbol):
        stack_top = self.stack[-1] if self.stack else None
        transition = self.current_state.transitions.get((symbol, stack_top))
        if transition is None:
            transition = self.current_state.transitions.get((symbol, None))
        return transition

    def _apply_dpda_transition(self, transition):
        if transition.stack_symbol is not None:
            self.stack.pop()
        for push_symbol in reversed(transition.stack_push):
            self.stack.append(push_symbol)
        self.current_state = transition.target

    def _stack_is_logically_empty(self):
        return (not self.stack or
                (self.bottom_marker is not None and
                 self.stack == [self.bottom_marker]))

    def _resolve_acceptance_mode(self, acceptance_mode, require_empty_stack):
        self._validate_optional_bool(
            require_empty_stack, "require_empty_stack")
        if acceptance_mode is not None:
            return self._coerce_acceptance_mode(acceptance_mode)
        if self._acceptance_mode_explicit:
            return self.acceptance_mode
        if require_empty_stack is not None:
            return (AcceptanceMode.BOTH
                    if require_empty_stack else AcceptanceMode.FINAL_STATE)
        return self.acceptance_mode

    def process_input(
            self, simulation_input: str, require_empty_stack=None,
            acceptance_mode=None) -> SimulationResult:
        """
        Process an input string and return whether it's accepted

        Args:
            simulation_input: String to process
            require_empty_stack: Override default empty stack requirement
        """

        self._require_initial_state()
        self._prepare_initial_stack_run()
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        mode = self._resolve_acceptance_mode(
            acceptance_mode, require_empty_stack)
        input_pos = 0
        steps = 0
        seen = set()
        reason = "halted"

        while True:
            configuration = (
                self.current_state.id, input_pos, tuple(self.stack))
            if configuration in seen:
                reason = "epsilon_cycle"
                return self._finish_dpda_result(
                    bookkeeping_key, False, steps, reason, tokens, input_pos)
            seen.add(configuration)

            transition = self._find_dpda_transition("")
            if transition is not None:
                self._apply_dpda_transition(transition)
                steps += 1
                continue

            if input_pos >= len(tokens):
                break
            symbol = tokens[input_pos]
            if symbol not in self.alphabet:
                return self._finish_dpda_result(
                    bookkeeping_key, False, steps, "invalid_symbol",
                    tokens, input_pos)
            transition = self._find_dpda_transition(symbol)
            if transition is None:
                return self._finish_dpda_result(
                    bookkeeping_key, False, steps, "missing_transition",
                    tokens, input_pos)
            self._apply_dpda_transition(transition)
            input_pos += 1
            steps += 1

        final_state = self.current_state.is_final
        empty_stack = self._stack_is_logically_empty()
        if mode == AcceptanceMode.FINAL_STATE:
            accepted = final_state
        elif mode == AcceptanceMode.EMPTY_STACK:
            accepted = empty_stack
        else:
            accepted = final_state and empty_stack
        return self._finish_dpda_result(
            bookkeeping_key, accepted, steps, reason, tokens, input_pos)

    def _finish_dpda_result(
            self, bookkeeping_key, accepted, steps, reason, tokens, consumed):
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(self.current_state.name,),
            input_tokens=tokens,
            consumed=consumed,
            stacks=(tuple(self.stack),),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "state": result.final_states[0],
            "accepted": result.accepted,
            "stack": result.stacks[0],
        }
        return self._publish_result(result)


class NPDA(Automaton):
    def __init__(
            self, name='NPDA', description='', initial_stack=None,
            require_empty_stack=False, acceptance_mode=None,
            bottom_marker=None, max_configurations=None):
        Automaton._validate_bool(
            require_empty_stack, "require_empty_stack")
        super().__init__(name, description, 'NPDA')
        if initial_stack is None:
            initial_stack = ['|']
        self.initial_stack = DPDA._validate_stack_tokens(initial_stack)
        if bottom_marker is None:
            if len(self.initial_stack) == 1:
                bottom_marker = self.initial_stack[0]
        else:
            bottom_marker = DPDA._validate_stack_tokens([bottom_marker])[0]
        self.bottom_marker = bottom_marker
        self._configured_initial_stack = tuple(self.initial_stack)
        self.stack = self.initial_stack.copy()
        self.stack_alphabet = set(self.initial_stack)
        if self.bottom_marker is not None:
            self.stack_alphabet.add(self.bottom_marker)
        self.require_empty_stack = require_empty_stack
        self._acceptance_mode_explicit = acceptance_mode is not None
        self.acceptance_mode = DPDA._coerce_acceptance_mode(
            acceptance_mode if acceptance_mode is not None else
            (AcceptanceMode.BOTH
             if require_empty_stack else AcceptanceMode.FINAL_STATE))
        self.max_configurations = self._validate_configuration_limit(
            max_configurations)
        self.current_states: Set[Tuple[State, Tuple[str, ...]]] = set()

    def add_transition(self, source: str, target: str, symbol: Union[str, List[str]],
                       stack_symbol: Union[str, List[str]], stack_push: Union[List[str],
            Tuple[Callable[..., any], int]], by=By.NAME,
                       mapping_type: MappingType=MappingType.ONE_TO_ONE,
                       x=0, y=0) -> None:
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or isinstance(coordinate, bool)
                    or not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        symbols = list(symbol) if isinstance(symbol, list) else [symbol]
        guards = (list(stack_symbol) if isinstance(stack_symbol, list)
                  else [stack_symbol])
        if not symbols or not guards:
            raise TransitionValidationError(
                "Transition symbol and stack-guard batches must not be empty")
        if type(mapping_type) is not MappingType:
            raise TransitionValidationError(
                f"Unsupported NPDA mapping type: {mapping_type!r}")
        if mapping_type is MappingType.ALL_TO_ALL:
            pairs = [(sym, guard) for sym in symbols for guard in guards]
        elif mapping_type is MappingType.ONE_TO_ONE:
            if len(symbols) != len(guards):
                raise TransitionValidationError(
                    "Symbol and stack-guard batches must have equal lengths")
            pairs = list(zip(symbols, guards))
        else:
            raise TransitionValidationError(
                f"Unsupported NPDA mapping type: {mapping_type!r}")

        normalized_pairs = []
        for input_symbol, guard in pairs:
            try:
                hash(input_symbol)
            except TypeError as error:
                raise TransitionValidationError(
                    f"Input symbol must be hashable: {input_symbol!r}") from error
            normalized_guard = None if guard in (None, "") else guard
            if normalized_guard is not None:
                DPDA._validate_stack_tokens([normalized_guard])
            normalized_pairs.append((input_symbol, normalized_guard))

        if isinstance(stack_push, list):
            push_symbols = DPDA._validate_stack_tokens(stack_push)
        elif (isinstance(stack_push, tuple) and len(stack_push) == 2 and
              callable(stack_push[0])):
            if len(normalized_pairs) != 1:
                raise TransitionValidationError(
                    "Callable stack pushes require one transition pair")
            input_symbol, guard = normalized_pairs[0]
            try:
                expanded_push = stack_push[0](
                    stack_push[1], input_symbol, guard)
            except Exception as error:
                raise TransitionValidationError(
                    "Callable NPDA stack push failed") from error
            push_symbols = DPDA._validate_stack_tokens(expanded_push)
        else:
            raise TransitionValidationError(
                "stack_push must be a list or supported Push tuple")

        pending = []
        for input_symbol, guard in normalized_pairs:
            key = (input_symbol, guard, target_state.id, tuple(push_symbols))
            existing = {
                (transition.symbol, transition.stack_symbol,
                 transition.target.id, tuple(transition.stack_push))
                for transitions in source_state.transitions.values()
                for transition in transitions
            }
            existing.update(pending)
            if key in existing:
                raise DuplicateTransitionError(
                    "Exact duplicate NPDA transition")
            pending.append(key)

        transitions = [
            PDATransition(input_symbol, source_state, target_state, guard,
                          list(push_symbols), x, y)
            for input_symbol, guard, _, _ in pending
        ]
        for transition in transitions:
            source_state.transitions.setdefault(transition.symbol, []).append(
                transition)
            source_state.used_symbols.add(transition.symbol)
        self.alphabet.update(
            transition.symbol for transition in transitions
            if transition.symbol != "")
        self.stack_alphabet.update(
            transition.stack_symbol for transition in transitions
            if transition.stack_symbol is not None)
        self.stack_alphabet.update(push_symbols)

    def _add_single_transition(self, source: str, target: str, symbol: str,
                               stack_symbol: str, stack_push: Union[List[str], Tuple[Callable[..., any], int]]
                               , by=By.NAME) -> None:
        self.add_transition(
            source, target, symbol, stack_symbol, stack_push, by=by)

    @staticmethod
    def _apply_stack_operation(stack: List[str],
                               stack_symbol: str, stack_push: List[str]) -> Union[List[str], None]:
        if stack_symbol and (not stack or stack[-1] != stack_symbol):
            return None

        new_stack = stack[:-1] if stack_symbol else stack.copy()

        for symbol in reversed(stack_push):
            new_stack.append(symbol)

        return new_stack

    @staticmethod
    def _validate_configuration_limit(limit):
        if limit is not None and (isinstance(limit, bool) or
                                  not isinstance(limit, int) or limit <= 0):
            raise TransitionValidationError(
                "max_configurations must be a positive non-bool integer")
        return limit

    def _resolve_acceptance_mode(self, acceptance_mode, require_empty_stack):
        self._validate_optional_bool(
            require_empty_stack, "require_empty_stack")
        if acceptance_mode is not None:
            return DPDA._coerce_acceptance_mode(acceptance_mode)
        if self._acceptance_mode_explicit:
            return self.acceptance_mode
        if require_empty_stack is not None:
            return (AcceptanceMode.BOTH
                    if require_empty_stack else AcceptanceMode.FINAL_STATE)
        return self.acceptance_mode

    def _stack_is_logically_empty(self, stack):
        return (not stack or
                (self.bottom_marker is not None and
                 list(stack) == [self.bottom_marker]))

    def _configuration_accepts(self, state, input_index, input_length,
                               stack, mode):
        if input_index != input_length:
            return False
        if mode == AcceptanceMode.FINAL_STATE:
            return state.is_final
        if mode == AcceptanceMode.EMPTY_STACK:
            return self._stack_is_logically_empty(stack)
        return state.is_final and self._stack_is_logically_empty(stack)

    def process_input(
            self, simulation_input: str, require_empty_stack=None,
            acceptance_mode=None, max_configurations=None) -> SimulationResult:
        self._require_initial_state()
        self.current_state = self.initial_state
        self.stack = list(self._configured_initial_stack)
        self.current_states = {(self.initial_state, tuple(self.stack))}
        DPDA._prepare_initial_stack_run(self)
        self.current_states = {(self.initial_state, tuple(self.stack))}
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        mode = self._resolve_acceptance_mode(
            acceptance_mode, require_empty_stack)
        limit = self._validate_configuration_limit(
            self.max_configurations if max_configurations is None
            else max_configurations)

        for token in tokens:
            if token not in self.alphabet:
                return self._finish_npda_result(
                    bookkeeping_key, False, self.initial_state,
                    tuple(self.initial_stack), 0, "invalid_symbol",
                    {(self.initial_state, 0, tuple(self.initial_stack), 0)},
                    tokens, 0)

        start = (self.initial_state, 0, tuple(self.initial_stack), 0)
        queue = deque([start])
        visited = {(self.initial_state.id, 0, tuple(self.initial_stack))}
        terminal = set()
        cutoff = set()
        saturated = False
        max_depth = 0
        diagnostic_state = self.initial_state
        diagnostic_stack = tuple(self.initial_stack)
        diagnostic_index = 0

        while queue:
            state, input_index, stack, depth = queue.popleft()
            max_depth = max(max_depth, depth)
            diagnostic_state, diagnostic_stack = state, stack
            diagnostic_index = input_index
            self.current_state = state
            self.stack = list(stack)
            self.current_states = {(state, stack)}
            if self._configuration_accepts(
                    state, input_index, len(tokens), stack, mode):
                return self._finish_npda_result(
                    bookkeeping_key, True, state, stack, depth, "halted",
                    {(state, input_index, stack, depth)}, tokens, input_index)

            candidates = [("", input_index)]
            if input_index < len(tokens):
                candidates.append((tokens[input_index], input_index + 1))
            produced = False
            for symbol, next_index in candidates:
                for transition in state.transitions.get(symbol, ()):
                    new_stack = self._apply_stack_operation(
                        list(stack), transition.stack_symbol,
                        transition.stack_push)
                    if new_stack is None:
                        continue
                    produced = True
                    key = (transition.target.id, next_index,
                           tuple(new_stack))
                    if key in visited:
                        continue
                    if limit is not None and len(visited) >= limit:
                        if not saturated:
                            cutoff.add((state, input_index, stack, depth))
                            cutoff.update(
                                (queued_state, queued_index, queued_stack,
                                 queued_depth)
                                for queued_state, queued_index, queued_stack,
                                queued_depth in queue)
                        saturated = True
                        continue
                    visited.add(key)
                    queue.append((transition.target, next_index,
                                  tuple(new_stack), depth + 1))
            if not produced:
                terminal.add((state, input_index, stack, depth))

        if saturated:
            configurations = cutoff
            reason = "configuration_limit"
        else:
            configurations = terminal
            reason = "exhausted"
        if configurations:
            selected_state, selected_index, selected_stack, selected_depth = max(
                configurations,
                key=lambda config: (
                    config[1], config[3], config[0].name, repr(config[2])))
        else:
            selected_state, selected_stack = (
                diagnostic_state, diagnostic_stack)
            selected_index = diagnostic_index
            selected_depth = max_depth
        return self._finish_npda_result(
            bookkeeping_key, False, selected_state, selected_stack,
            selected_depth, reason, configurations, tokens, selected_index)

    def _finish_npda_result(
            self, bookkeeping_key, accepted, selected_state,
            selected_stack, steps, reason, configurations, tokens, consumed):
        self.current_state = selected_state
        self.stack = list(selected_stack)
        self.current_states = {(selected_state, selected_stack)}
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(selected_state.name,),
            input_tokens=tokens,
            consumed=consumed,
            stacks=(tuple(selected_stack),),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "states": result.final_states,
            "accepted": result.accepted,
            "stack": tuple(selected_stack),
        }
        return self._publish_result(result)


class Turing(Automaton):
    def __init__(self, name='Turing Machine', description='', blank_symbol='|'):
        super().__init__(name, description, 'Turing')
        self.tape = []
        self.head_position = 1
        self.blank_symbol = self._validate_tape_token(
            blank_symbol, "blank symbol")
        self.stack_alphabet = {self.blank_symbol}

    @staticmethod
    def _validate_tape_token(token, field_name):
        if token is None or token == "":
            raise TransitionValidationError(
                f"{field_name} must be nonempty")
        try:
            hash(token)
        except TypeError as error:
            raise TransitionValidationError(
                f"{field_name} must be hashable: {token!r}") from error
        return token

    @staticmethod
    def _validate_max_iterations(max_iterations):
        if (isinstance(max_iterations, bool) or
                not isinstance(max_iterations, int) or
                max_iterations < 0):
            raise TransitionValidationError(
                "max_iterations must be a nonnegative non-bool integer")
        return max_iterations

    def add_transition(self, source: str, target: str, tape_symbol: Union[str, List[str]],
                       tape_write: Union[str, List[str]], move: str, by=By.NAME,
                       mapping_type: MappingType=MappingType.ONE_TO_ONE,
                       x=0, y=0) -> None:
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        if move not in {"L", "R", "N"}:
            raise TransitionValidationError(
                "Turing move must be 'L', 'R', or 'N'")
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or
                    isinstance(coordinate, bool) or
                    not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        reads = list(tape_symbol) if isinstance(tape_symbol, list) else [tape_symbol]
        writes = list(tape_write) if isinstance(tape_write, list) else [tape_write]
        if not reads or not writes:
            raise TransitionValidationError(
                "Tape read and write batches must not be empty")
        if type(mapping_type) is not MappingType:
            raise TransitionValidationError(
                f"Unsupported Turing mapping type: {mapping_type!r}")
        if mapping_type is MappingType.ALL_TO_ALL:
            pairs = [(read, write) for read in reads for write in writes]
        elif mapping_type is MappingType.ONE_TO_ONE:
            if len(reads) != len(writes):
                raise TransitionValidationError(
                    "Tape read and write batches must have equal lengths")
            pairs = list(zip(reads, writes))
        else:
            raise TransitionValidationError(
                f"Unsupported Turing mapping type: {mapping_type!r}")

        validated = []
        pending_reads = set()
        for read, write in pairs:
            read = self._validate_tape_token(read, "tape read symbol")
            write = self._validate_tape_token(write, "tape write symbol")
            if read in source_state.transitions or read in pending_reads:
                raise DuplicateTransitionError(
                    f"Duplicate transition for tape symbol {read!r}")
            pending_reads.add(read)
            validated.append((read, write))

        transitions = [
            TuringTransition(
                source_state, target_state, read, write, move, x, y)
            for read, write in validated
        ]
        for transition in transitions:
            source_state.transitions[transition.tape_symbol] = transition
            source_state.used_symbols.add(transition.tape_symbol)
        self.stack_alphabet.update(
            token for pair in validated for token in pair)

    def _add_single_transition(self, source: str, target: str, tape_symbol: str,
                               tape_write: str, move: str, by=By.NAME,
                               x=0, y=0) -> None:
        self.add_transition(
            source, target, tape_symbol, tape_write, move, by=by,
            x=x, y=y)

    def loop(self, source:str, tape_symbol:Union[list[str], str], move:str, by=By.NAME):
        self.add_transition(source, source, tape_symbol, tape_symbol, move, by)

    def loop_right(self, source:str, tape_symbol:Union[list[str], str], by=By.NAME):
        self.add_transition(source, source, tape_symbol, tape_symbol, 'R', by)

    def loop_left(self, source:str, tape_symbol:Union[list[str], str], by=By.NAME):
        self.add_transition(source, source, tape_symbol, tape_symbol, 'L', by)

    def process_input(
            self,
            simulation_input: Union[List[str], str],
            max_iterations=1000,
            return_steps=False
    ) -> SimulationResult:
        self._require_initial_state()
        self.current_state = self.initial_state
        self.tape = [self.blank_symbol, self.blank_symbol]
        self.head_position = 1
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        self._validate_max_iterations(max_iterations)
        if any(token is None for token in tokens):
            raise InputValidationError(
                "None is not a valid runtime tape token")
        self.tape = [self.blank_symbol, *tokens, self.blank_symbol]

        iteration = 0
        while True:
            if self.current_state.is_final:
                return self._finish_turing_result(
                    bookkeeping_key, True, iteration, "halted", tokens)
            tape_symbol = self.tape[self.head_position]
            transition = self.current_state.transitions.get(tape_symbol)
            if not transition:
                return self._finish_turing_result(
                    bookkeeping_key, False, iteration,
                    "missing_transition", tokens)
            if iteration >= max_iterations:
                return self._finish_turing_result(
                    bookkeeping_key, False, iteration, "max_iterations",
                    tokens)

            self.tape[self.head_position] = transition.tape_write
            self.head_position += 1 if transition.move == 'R' else -1 if transition.move == 'L' else 0

            if self.head_position < 0:
                self.tape.insert(0, self.blank_symbol)
                self.head_position = 0
            elif self.head_position >= len(self.tape):
                self.tape.append(self.blank_symbol)

            self.current_state = transition.target
            iteration += 1

    def _finish_turing_result(
            self, bookkeeping_key, accepted, steps, reason, tokens):
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(self.current_state.name,),
            input_tokens=tokens,
            consumed=len(tokens),
            tapes=(tuple(self.tape),),
            head_positions=(self.head_position,),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "state": result.final_states[0],
            "accepted": result.accepted,
            "tape": result.tapes[0],
            "head_position": result.head_positions[0],
        }
        return self._publish_result(result)


class MultiStackPDA(Automaton):
    def __init__(
            self, stack_amount=2, name='Multi-Stack PDA', deterministic=True,
            initial_stacks: List[List[str]]=None, description='',
            require_empty_stack=False, *, acceptance_mode=None,
            bottom_markers=None, max_configurations=None):
        Automaton._validate_bool(
            require_empty_stack, "require_empty_stack")
        super().__init__(name, description, 'MSPDA')
        if (isinstance(stack_amount, bool) or
                not isinstance(stack_amount, int) or stack_amount <= 0):
            raise TransitionValidationError(
                "stack_amount must be a positive non-bool integer")
        if not isinstance(deterministic, bool):
            raise TransitionValidationError(
                "deterministic must be exactly bool")
        if initial_stacks is None:
            initial_stacks = [['|'] for _ in range(stack_amount)]
        self.stack_amount = stack_amount
        self.initial_stacks = self._materialize_initial_stacks(initial_stacks)
        if bottom_markers is None:
            bottom_markers = [
                stack[0] if len(stack) == 1 else None
                for stack in self.initial_stacks]
        else:
            bottom_markers = self._materialize_bottom_markers(bottom_markers)
        self.bottom_markers = list(bottom_markers)
        self._configured_initial_stacks = tuple(
            tuple(stack) for stack in self.initial_stacks)
        self._configured_bottom_markers = tuple(self.bottom_markers)
        self._active_bottom_markers = self._configured_bottom_markers
        self.stacks = [stack.copy() for stack in self.initial_stacks]
        self.stack_alphabet = {
            symbol for stack in self.initial_stacks for symbol in stack}
        self.stack_alphabet.update(
            marker for marker in self.bottom_markers if marker is not None)
        self.deterministic = deterministic
        self.stack_names = [f"stack_{i}" for i in range(stack_amount)]
        self.require_empty_stack = require_empty_stack
        self._acceptance_mode_explicit = acceptance_mode is not None
        self.acceptance_mode = DPDA._coerce_acceptance_mode(
            acceptance_mode if acceptance_mode is not None else
            (AcceptanceMode.BOTH
             if require_empty_stack else AcceptanceMode.FINAL_STATE))
        self.max_configurations = NPDA._validate_configuration_limit(
            max_configurations)

    def _materialize_initial_stacks(self, initial_stacks):
        try:
            outer = list(initial_stacks)
        except TypeError as error:
            raise TransitionValidationError(
                "initial_stacks must be iterable") from error
        if len(outer) != self.stack_amount:
            raise TransitionValidationError(
                "initial_stacks must match stack_amount")
        return [DPDA._validate_stack_tokens(stack) for stack in outer]

    def _materialize_bottom_markers(self, bottom_markers):
        try:
            markers = list(bottom_markers)
        except TypeError as error:
            raise TransitionValidationError(
                "bottom_markers must be iterable") from error
        if len(markers) != self.stack_amount:
            raise TransitionValidationError(
                "bottom_markers must match stack_amount")
        return [
            (None if marker is None else
             DPDA._validate_stack_tokens([marker])[0])
            for marker in markers]

    def _normalize_stack_index(self, alias):
        if isinstance(alias, int) and not isinstance(alias, bool):
            index = alias
        elif isinstance(alias, str) and alias in self.stack_names:
            index = int(alias.removeprefix("stack_"))
        else:
            raise TransitionValidationError(
                f"Invalid stack alias: {alias!r}")
        if not 0 <= index < self.stack_amount:
            raise TransitionValidationError(
                f"Stack index out of range: {index!r}")
        return index

    def _normalize_stack_operations(self, stack_operations):
        if not isinstance(stack_operations, Mapping):
            raise TransitionValidationError(
                "stack_operations must be a mapping")
        normalized = {}
        for alias, operation in stack_operations.items():
            index = self._normalize_stack_index(alias)
            if index in normalized:
                raise TransitionValidationError(
                    f"Duplicate stack alias for stack {index}")
            if not isinstance(operation, (list, tuple)) or len(operation) != 2:
                raise TransitionValidationError(
                    "Each stack operation must be a (guard, push) pair")
            guard, push = operation
            guard = None if guard in (None, "") else guard
            if guard is not None:
                DPDA._validate_stack_tokens([guard])
            if not isinstance(push, (list, tuple)):
                raise TransitionValidationError(
                    "Stack pushes must be lists or tuples")
            normalized[index] = (
                guard, DPDA._validate_stack_tokens(push))
        return dict(sorted(normalized.items()))

    def _guard_vector(self, operations):
        return tuple(
            operations.get(index, (None, ()))[0]
            for index in range(self.stack_amount))

    @staticmethod
    def _vectors_overlap(left, right):
        return all(
            DPDA._guards_overlap(left_guard, right_guard)
            for left_guard, right_guard in zip(left, right))

    def add_transition(
            self, source, target, symbol, stack_operations,
            by=By.NAME, x=0, y=0):
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        if symbol is None:
            raise TransitionValidationError(
                "Input transition symbol must not be None")
        try:
            hash(symbol)
        except TypeError as error:
            raise TransitionValidationError(
                f"Input symbol must be hashable: {symbol!r}") from error
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or
                    isinstance(coordinate, bool) or
                    not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        operations = self._normalize_stack_operations(stack_operations)
        vector = self._guard_vector(operations)
        for transitions in source_state.transitions.values():
            for existing in transitions:
                if (not self.deterministic and
                        existing.symbol == symbol and
                        existing.target is target_state and
                        tuple(
                            (index, guard, tuple(push))
                            for index, (guard, push)
                            in existing.stack_operations.items()) ==
                        tuple(
                            (index, guard, tuple(push))
                            for index, (guard, push)
                            in operations.items())):
                    raise DuplicateTransitionError(
                        "Exact duplicate nondeterministic MultiStackPDA transition")
                if not self.deterministic:
                    continue
                existing_vector = self._guard_vector(
                    existing.stack_operations)
                same_consuming = symbol != "" and existing.symbol == symbol
                epsilon_pair = symbol == "" and existing.symbol == ""
                mixed_epsilon = ((symbol == "") != (existing.symbol == ""))
                if ((same_consuming or epsilon_pair or mixed_epsilon) and
                        self._vectors_overlap(vector, existing_vector)):
                    raise DuplicateTransitionError(
                        "Overlapping deterministic MultiStackPDA transition")

        transition = MultiStackPDATransition(
            symbol, source_state, target_state, operations, x=x, y=y)
        source_state.transitions.setdefault(symbol, []).append(transition)
        source_state.used_symbols.add(symbol)
        if symbol != "":
            self.alphabet.add(symbol)
        for guard, push in operations.values():
            if guard is not None:
                self.stack_alphabet.add(guard)
            self.stack_alphabet.update(push)

    def _transition_applies(self, transition):
        for index, (guard, _) in transition.stack_operations.items():
            if guard is not None and (
                    not self.stacks[index] or
                    self.stacks[index][-1] != guard):
                return False
        return True

    def _find_multistack_transition(self, symbol):
        for transition in self.current_state.transitions.get(symbol, ()):
            if self._transition_applies(transition):
                return transition
        return None

    def _apply_multistack_transition(self, transition):
        next_stacks = [stack.copy() for stack in self.stacks]
        for index, (guard, push) in transition.stack_operations.items():
            if guard is not None:
                next_stacks[index].pop()
            for push_symbol in reversed(push):
                next_stacks[index].append(push_symbol)
        self.stacks = next_stacks
        self.current_state = transition.target

    def _all_stacks_logically_empty(self):
        return all(
            not stack or (
                marker is not None and stack == [marker])
            for stack, marker in zip(
                self.stacks, self._active_bottom_markers))

    def _resolve_acceptance_mode(self, acceptance_mode, require_empty_stack):
        self._validate_optional_bool(
            require_empty_stack, "require_empty_stack")
        if acceptance_mode is not None:
            return DPDA._coerce_acceptance_mode(acceptance_mode)
        if self._acceptance_mode_explicit:
            return self.acceptance_mode
        if require_empty_stack is not None:
            return (AcceptanceMode.BOTH
                    if require_empty_stack else AcceptanceMode.FINAL_STATE)
        return self.acceptance_mode

    def process_input(
            self, simulation_input, require_empty_stack=None,
            acceptance_mode=None, max_configurations=None):
        self._require_initial_state()
        self.current_state = self.initial_state
        self.stacks = [list(stack) for stack in self._configured_initial_stacks]
        initial_stacks = self._materialize_initial_stacks(self.initial_stacks)
        bottom_markers = self._materialize_bottom_markers(self.bottom_markers)
        self._configured_initial_stacks = tuple(
            tuple(stack) for stack in initial_stacks)
        self._configured_bottom_markers = tuple(bottom_markers)
        self._active_bottom_markers = self._configured_bottom_markers
        self.stacks = [stack.copy() for stack in initial_stacks]
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        mode = self._resolve_acceptance_mode(
            acceptance_mode, require_empty_stack)
        limit = NPDA._validate_configuration_limit(
            self.max_configurations if max_configurations is None
            else max_configurations)
        if not self.deterministic:
            return self._process_nondeterministic_multistack(
                tokens, bookkeeping_key, mode, limit)
        input_index = 0
        steps = 0
        seen = set()
        while True:
            configuration = (
                self.current_state.id, input_index,
                tuple(tuple(stack) for stack in self.stacks))
            if configuration in seen:
                return self._finish_multistack_result(
                    bookkeeping_key, False, steps, "epsilon_cycle",
                    tokens, input_index)
            seen.add(configuration)

            transition = self._find_multistack_transition("")
            if transition is not None:
                self._apply_multistack_transition(transition)
                steps += 1
                continue
            if input_index < len(tokens):
                if tokens[input_index] not in self.alphabet:
                    return self._finish_multistack_result(
                        bookkeeping_key, False, steps, "invalid_symbol",
                        tokens, input_index)
                transition = self._find_multistack_transition(
                    tokens[input_index])
                if transition is None:
                    return self._finish_multistack_result(
                        bookkeeping_key, False, steps,
                        "missing_transition", tokens, input_index)
                self._apply_multistack_transition(transition)
                input_index += 1
                steps += 1
                continue
            break

        final_state = self.current_state.is_final
        empty_stacks = self._all_stacks_logically_empty()
        if mode == AcceptanceMode.FINAL_STATE:
            accepted = final_state
        elif mode == AcceptanceMode.EMPTY_STACK:
            accepted = empty_stacks
        else:
            accepted = final_state and empty_stacks
        return self._finish_multistack_result(
            bookkeeping_key, accepted, steps, "halted", tokens, input_index)

    def _configuration_accepts_multistack(
            self, state, input_index, input_length, stacks, mode):
        if input_index != input_length:
            return False
        empty = all(
            not stack or (marker is not None and stack == (marker,))
            for stack, marker in zip(stacks, self._active_bottom_markers))
        if mode == AcceptanceMode.FINAL_STATE:
            return state.is_final
        if mode == AcceptanceMode.EMPTY_STACK:
            return empty
        return state.is_final and empty

    @staticmethod
    def _transition_applies_to_stacks(transition, stacks):
        return all(
            guard is None or (stacks[index] and stacks[index][-1] == guard)
            for index, (guard, _) in transition.stack_operations.items())

    @staticmethod
    def _apply_transition_to_stacks(transition, stacks):
        next_stacks = [list(stack) for stack in stacks]
        for index, (guard, push) in transition.stack_operations.items():
            if guard is not None:
                next_stacks[index].pop()
            for push_symbol in reversed(push):
                next_stacks[index].append(push_symbol)
        return tuple(tuple(stack) for stack in next_stacks)

    def _process_nondeterministic_multistack(
            self, tokens, bookkeeping_key, mode, limit):
        initial_stacks = tuple(tuple(stack) for stack in self.stacks)
        queue = deque([(self.initial_state, 0, initial_stacks, 0)])
        visited = {(self.initial_state.id, 0, initial_stacks)}
        terminal = set()
        cutoff = set()
        saturated = False
        invalid_symbol = False
        max_depth = 0
        diagnostic_state = self.initial_state
        diagnostic_stacks = initial_stacks
        diagnostic_index = 0

        while queue:
            state, input_index, stacks, depth = queue.popleft()
            max_depth = max(max_depth, depth)
            diagnostic_state, diagnostic_stacks = state, stacks
            diagnostic_index = input_index
            self.current_state = state
            self.stacks = [list(stack) for stack in stacks]
            if self._configuration_accepts_multistack(
                    state, input_index, len(tokens), stacks, mode):
                return self._finish_nondeterministic_multistack_result(
                    bookkeeping_key, True, state, stacks, depth,
                    "halted", {(state, input_index, stacks, depth)}, tokens,
                    input_index)

            candidates = [("", input_index)]
            if input_index < len(tokens):
                if tokens[input_index] in self.alphabet:
                    candidates.append((tokens[input_index], input_index + 1))
                else:
                    invalid_symbol = True
            applicable = False
            admitted = False
            for symbol, next_index in candidates:
                for transition in state.transitions.get(symbol, ()):
                    if not self._transition_applies_to_stacks(
                            transition, stacks):
                        continue
                    applicable = True
                    next_stacks = self._apply_transition_to_stacks(
                        transition, stacks)
                    key = (transition.target.id, next_index, next_stacks)
                    if key in visited:
                        continue
                    if limit is not None and len(visited) >= limit:
                        if not saturated:
                            cutoff.add((state, input_index, stacks, depth))
                            cutoff.update(
                                (queued_state, queued_index, queued_stacks,
                                 queued_depth)
                                for queued_state, queued_index, queued_stacks,
                                queued_depth in queue)
                        saturated = True
                        continue
                    admitted = True
                    visited.add(key)
                    queue.append((transition.target, next_index,
                                  next_stacks, depth + 1))
            if not applicable:
                terminal.add((state, input_index, stacks, depth))

        if saturated:
            configurations = cutoff
            reason = "configuration_limit"
        else:
            configurations = terminal
            reason = "invalid_symbol" if invalid_symbol else "exhausted"
        if configurations:
            selected_state, selected_index, selected_stacks, selected_depth = max(
                configurations,
                key=lambda config: (
                    config[1], config[3], config[0].name, repr(config[2])))
        else:
            selected_state, selected_stacks = (
                diagnostic_state, diagnostic_stacks)
            selected_index = diagnostic_index
            selected_depth = max_depth
        return self._finish_nondeterministic_multistack_result(
            bookkeeping_key, False, selected_state, selected_stacks,
            selected_depth, reason, configurations, tokens, selected_index)

    def _finish_nondeterministic_multistack_result(
            self, bookkeeping_key, accepted, selected_state,
            selected_stacks, steps, reason, configurations, tokens, consumed):
        self.current_state = selected_state
        self.stacks = [list(stack) for stack in selected_stacks]
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(selected_state.name,),
            input_tokens=tokens,
            consumed=consumed,
            stacks=tuple(tuple(stack) for stack in selected_stacks),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "states": result.final_states,
            "accepted": result.accepted,
            "stacks": tuple(tuple(stack) for stack in selected_stacks),
        }
        return self._publish_result(result)

    def _finish_multistack_result(
            self, bookkeeping_key, accepted, steps, reason, tokens, consumed):
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(self.current_state.name,),
            input_tokens=tokens,
            consumed=consumed,
            stacks=tuple(tuple(stack) for stack in self.stacks),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "state": result.final_states[0],
            "accepted": result.accepted,
            "stacks": result.stacks,
        }
        return self._publish_result(result)

class MultiTapeTuring(Automaton):
    def __init__(
            self, name='Multi-Tape Turing Machine', description='',
            blank_symbol='|', *, tape_amount=2):
        super().__init__(name, description, 'Multi-Tape Turing')
        if (isinstance(tape_amount, bool) or
                not isinstance(tape_amount, int) or tape_amount <= 0):
            raise TransitionValidationError(
                "tape_amount must be a positive non-bool integer")
        self.blank_symbol = Turing._validate_tape_token(
            blank_symbol, "blank symbol")
        self.tape_amount = tape_amount
        self.tapes = [
            [self.blank_symbol, self.blank_symbol]
            for _ in range(tape_amount)]
        self.head_positions = [1 for _ in range(tape_amount)]
        self.stack_alphabet = {self.blank_symbol}

    def _materialize_tape_vector(self, value, field_name):
        if isinstance(value, (str, bytes)):
            raise TransitionValidationError(
                f"{field_name} must be a vector, not a bare string")
        try:
            vector = tuple(value)
        except TypeError as error:
            raise TransitionValidationError(
                f"{field_name} must be iterable") from error
        if len(vector) != self.tape_amount:
            raise TransitionValidationError(
                f"{field_name} must contain exactly {self.tape_amount} items")
        return vector

    def add_transition(
            self, source, target, tape_symbols, tape_writes, moves,
            by=By.NAME, x=0, y=0):
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        reads = self._materialize_tape_vector(
            tape_symbols, "tape_symbols")
        writes = self._materialize_tape_vector(
            tape_writes, "tape_writes")
        move_vector = self._materialize_tape_vector(moves, "moves")
        reads = tuple(
            Turing._validate_tape_token(token, "tape read symbol")
            for token in reads)
        writes = tuple(
            Turing._validate_tape_token(token, "tape write symbol")
            for token in writes)
        for move in move_vector:
            if move not in ("L", "R", "N"):
                raise TransitionValidationError(
                    "Turing moves must be 'L', 'R', or 'N'")
        for coordinate_name, coordinate in (("x", x), ("y", y)):
            if (not isinstance(coordinate, Real) or
                    isinstance(coordinate, bool) or
                    not math.isfinite(coordinate)):
                raise TransitionValidationError(
                    f"Transition {coordinate_name} must be a finite number")
        if reads in source_state.transitions:
            raise DuplicateTransitionError(
                f"Duplicate multi-tape read vector: {reads!r}")

        transition = MultiTapeTuringTransition(
            source_state, target_state, reads, writes, move_vector,
            x=x, y=y)
        source_state.transitions[reads] = transition
        source_state.used_symbols.add(reads)
        self.stack_alphabet.update(reads)
        self.stack_alphabet.update(writes)

    def process_input(
            self, simulation_input, max_iterations=1000,
            return_steps=False):
        self._require_initial_state()
        self.current_state = self.initial_state
        self.tapes = [
            [self.blank_symbol, self.blank_symbol]
            for _ in range(self.tape_amount)]
        self.head_positions = [1 for _ in range(self.tape_amount)]
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        Turing._validate_max_iterations(max_iterations)
        if any(token is None for token in tokens):
            raise InputValidationError(
                "None is not a valid runtime tape token")
        self.tapes[0] = [self.blank_symbol, *tokens, self.blank_symbol]

        steps = 0
        while True:
            if self.current_state.is_final:
                return self._finish_multitape_result(
                    bookkeeping_key, True, steps, "halted", tokens)
            read_vector = tuple(
                tape[head] for tape, head
                in zip(self.tapes, self.head_positions))
            transition = self.current_state.transitions.get(read_vector)
            if transition is None:
                return self._finish_multitape_result(
                    bookkeeping_key, False, steps, "missing_transition",
                    tokens)
            if steps >= max_iterations:
                return self._finish_multitape_result(
                    bookkeeping_key, False, steps, "max_iterations", tokens)

            for index, write in enumerate(transition.tape_writes):
                self.tapes[index][self.head_positions[index]] = write
            for index, move in enumerate(transition.moves):
                if move == "L":
                    self.head_positions[index] -= 1
                elif move == "R":
                    self.head_positions[index] += 1
                if self.head_positions[index] < 0:
                    self.tapes[index].insert(0, self.blank_symbol)
                    self.head_positions[index] = 0
                elif self.head_positions[index] >= len(self.tapes[index]):
                    self.tapes[index].append(self.blank_symbol)
            self.current_state = transition.target
            steps += 1

    def _finish_multitape_result(
            self, bookkeeping_key, accepted, steps, reason, tokens):
        result = SimulationResult(
            accepted=accepted,
            halt_reason=reason,
            final_states=(self.current_state.name,),
            input_tokens=tokens,
            consumed=len(tokens),
            tapes=tuple(tuple(tape) for tape in self.tapes),
            head_positions=tuple(self.head_positions),
            steps=steps,
        )
        self.output[bookkeeping_key] = {
            "state": result.final_states[0],
            "accepted": result.accepted,
            "tapes": result.tapes,
            "head_positions": result.head_positions,
        }
        return self._publish_result(result)
