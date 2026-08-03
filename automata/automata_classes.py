"""
This module defines the high-level classes for various types of formal automata.

Each class inherits from the base `Automaton` class and implements the specific logic
for its type, such as how it processes input strings and what constitutes a valid
transition. These are the main classes intended for user interaction.
"""

from typing import List, Set, Tuple, Union, Callable

from automata.automaton import Automaton
from automata.errors import DuplicateTransitionError, TransitionValidationError
from automata.simulation import (
    AcceptanceMode,
    SimulationResult,
    normalize_finite_input,
)
from automata.state import By, State, AutomatonState
from automata.transition import PDATransition, Transition, MappingType, TuringTransition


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
    def add_epsilon_transition(self, source, target, by=By.NAME):
        """
        Adds an epsilon (ε) transition between two states.

        Args:
            source (str): The name or ID of the source state.
            target (str): The name or ID of the target state.
            by (By, optional): The attribute to use for identifying states
                               (By.NAME or By.ID). Defaults to By.NAME.
        """
        source_state, target_state = self._get_source_and_target(by, source, target)

        transition = Transition("", source_state, target_state)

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

        # Start with the initial state and every state reachable without input.
        self.current_states = self._epsilon_closure(self.initial_state)
        tokens, bookkeeping_key = normalize_finite_input(simulation_input)
        steps = 0

        for symbol in tokens:
            if symbol not in self.alphabet:
                return self._finish_nfa_result(
                    bookkeeping_key, False, steps, "invalid_symbol")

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
                    bookkeeping_key, False, steps, "missing_transition")

            # Include every state reachable without input after consuming the symbol.
            self.current_states = set()
            for state in next_states:
                self.current_states.update(self._epsilon_closure(state))
            steps += 1


        # After processing input, check for acceptance
        accepting_states = [state for state in self.current_states if state.is_final]

        accepted = bool(accepting_states)
        return self._finish_nfa_result(
            bookkeeping_key, accepted, steps, "halted")

    def _finish_nfa_result(
            self, bookkeeping_key, accepted, steps, reason):
        state_names = tuple(sorted(state.name for state in self.current_states))
        result = SimulationResult(
            accepted=accepted,
            states=state_names,
            steps=steps,
            reason=reason,
        )
        self.output[bookkeeping_key] = {
            "states": list(result.states),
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
        self.stack: List[str] = self.initial_stack.copy()
        self.stack_alphabet: Set[str] = set(self.initial_stack)  # Initialize with a bottom marker
        if self.bottom_marker is not None:
            self.stack_alphabet.add(self.bottom_marker)
        self.require_empty_stack = require_empty_stack
        self._acceptance_mode_explicit = acceptance_mode is not None
        self.acceptance_mode = self._coerce_acceptance_mode(
            acceptance_mode if acceptance_mode is not None else
            (AcceptanceMode.FINAL_STATE_AND_EMPTY_STACK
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

    def add_transition(self, source: str, target: str, symbol: Union[List[str], str],
            stack_symbol: Union[List[str], str], stack_push: Union[List[str],
            Tuple[Callable[..., any], Union[int, dict]]], by: By=By.NAME,
            mapping_type: MappingType = MappingType.ONE_TO_ONE) -> None:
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
        source_state, target_state = self._get_source_and_target(
            by, source, target)
        symbols = list(symbol) if isinstance(symbol, list) else [symbol]
        guards = (list(stack_symbol) if isinstance(stack_symbol, list)
                  else [stack_symbol])
        if not symbols or not guards:
            raise TransitionValidationError(
                "Transition symbol and stack-guard batches must not be empty")
        if mapping_type == MappingType.ALL_TO_ALL:
            pairs = [(sym, guard) for sym in symbols for guard in guards]
        elif mapping_type == MappingType.ONE_TO_ONE:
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
            push_symbols = self._validate_stack_tokens(
                stack_push[0](stack_push[1], input_symbol, guard))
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
                list(push_symbols))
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
            stack_push: Union[List[str], Tuple[Callable[..., any]], Union[int, dict]], by: By=By.NAME) -> None:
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
        if acceptance_mode is not None:
            return self._coerce_acceptance_mode(acceptance_mode)
        if self._acceptance_mode_explicit:
            return self.acceptance_mode
        if require_empty_stack is not None:
            return (AcceptanceMode.FINAL_STATE_AND_EMPTY_STACK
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

        self.current_state = self.initial_state
        self._validate_stack_tokens(self.initial_stack)
        self.stack = self.initial_stack.copy()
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
                    bookkeeping_key, False, steps, reason)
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
                    bookkeeping_key, False, steps, "invalid_symbol")
            transition = self._find_dpda_transition(symbol)
            if transition is None:
                return self._finish_dpda_result(
                    bookkeeping_key, False, steps, "missing_transition")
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
            bookkeeping_key, accepted, steps, reason)

    def _finish_dpda_result(
            self, bookkeeping_key, accepted, steps, reason):
        result = SimulationResult(
            accepted=accepted,
            state=self.current_state.name,
            stacks=(tuple(self.stack),),
            steps=steps,
            reason=reason,
        )
        self.output[bookkeeping_key] = {
            "state": result.state,
            "accepted": result.accepted,
            "stack": result.stacks[0],
        }
        return self._publish_result(result)


class NPDA(Automaton):
    def __init__(self, name='NPDA', description='', initial_stack=None, require_empty_stack=False):
        super().__init__(name, description, 'NPDA')
        if initial_stack is None:
            self.initial_stack = ['|'] # Initialize with a bottom marker
        else:
            self.initial_stack: List[str] = initial_stack # Initialize custom initial stack
        self.stack: List[str] = self.initial_stack.copy()
        self.stack_alphabet: Set[str] = set(self.initial_stack)  # Initialize with a bottom marker
        self.require_empty_stack = require_empty_stack
        self.current_states: Set[Tuple[State, Tuple[str, ...]]] = set()

    def add_transition(self, source: str, target: str, symbol: Union[str, List[str]],
                       stack_symbol: Union[str, List[str]], stack_push: Union[List[str],
            Tuple[Callable[..., any], Union[int, dict]]], by=By.NAME,
                       mapping_type: MappingType=MappingType.ONE_TO_ONE) -> None:
        if isinstance(stack_symbol, str):
            if stack_symbol == "":
                raise ValueError("Empty stack symbol not allowed in PDA transitions")
        elif any(symbol == "" for symbol in stack_symbol):
            raise ValueError("Empty stack symbol not allowed in PDA transitions")

        if isinstance(symbol, list) or isinstance(stack_symbol, list):
            if mapping_type == MappingType.ALL_TO_ALL:
                # All-to-All mapping: Create transitions for every combination
                for sym in symbol:
                    for stack_sym in stack_symbol:
                        self._add_single_transition(source, target, sym, stack_sym, stack_push, by)

            elif mapping_type == MappingType.ONE_TO_ONE:
                # One-to-One mapping: Only valid if both lists are of the same length
                if len(symbol) != len(stack_symbol):
                    raise ValueError("symbol and stack_symbol lists must be of the same length for ONE_TO_ONE mapping")

                for sym, stack_sym in zip(symbol, stack_symbol):
                    self._add_single_transition(source, target, sym, stack_sym, stack_push, by)
        else:
            # Handle cases where a symbol or stack_symbol is a single item
            if not isinstance(symbol, list):
                symbol = [symbol]
            if not isinstance(stack_symbol, list):
                stack_symbol = [stack_symbol]

            for sym in symbol:
                for stack_sym in stack_symbol:
                    self._add_single_transition(source, target, sym, stack_sym, stack_push, by)

    def _add_single_transition(self, source: str, target: str, symbol: str,
                               stack_symbol: str, stack_push: Union[List[str], Tuple[Callable[..., any]], Union[int, dict]]
                               , by=By.NAME) -> None:
        if symbol not in self.alphabet and symbol != "":
            self.alphabet.add(symbol)

        source_state, target_state = self._get_source_and_target(by, source, target)

        self.stack_alphabet.add(stack_symbol)

        if isinstance(stack_push, list):
            self.stack_alphabet.update(stack_push)

            transition = PDATransition(symbol, source_state, target_state,
                                       stack_symbol, stack_push)

        elif isinstance(stack_push[0], Callable):
            stack_push, repeat = stack_push[0], stack_push[1]
            stack_push = stack_push(repeat, symbol, stack_symbol)

            self.stack_alphabet.update(stack_push)

            transition = PDATransition(symbol, source_state, target_state,
                                       stack_symbol, stack_push)
        else:
            raise ValueError("Invalid stack_push argument. Must be an empty list or a list of symbols or a Push object")


        if symbol not in source_state.transitions:
            source_state.transitions[symbol] = []
        source_state.transitions[symbol].append(transition)
        source_state.used_symbols.add(symbol)

    @staticmethod
    def _apply_stack_operation(stack: List[str],
                               stack_symbol: str, stack_push: List[str]) -> Union[List[str], None]:
        if stack_symbol and (not stack or stack[-1] != stack_symbol):
            return None

        new_stack = stack[:-1] if stack_symbol else stack.copy()

        for symbol in reversed(stack_push):
            new_stack.append(symbol)

        return new_stack

    def _get_epsilon_closure(self, state: AutomatonState, stack: List[str]) -> Set[Tuple[AutomatonState, Tuple[str, ...]]]:
        closure = {(state, tuple(stack))}
        stack_states_to_process = [(state, stack)]

        while stack_states_to_process:
            current_state, current_stack = stack_states_to_process.pop()

            if "" in current_state.transitions:
                for transition in current_state.transitions[""]:
                    new_stack = self._apply_stack_operation(
                        current_stack.copy(),
                        transition.stack_symbol,
                        transition.stack_push
                    )

                    if new_stack is not None:
                        new_config = (transition.target, tuple(new_stack))
                        if new_config not in closure:
                            closure.add(new_config)
                            stack_states_to_process.append((transition.target, new_stack))

        return closure

    def process_input(self, simulation_input: str, require_empty_stack=None) -> bool:
        check_empty_stack = (require_empty_stack
                             if require_empty_stack is not None
                             else self.require_empty_stack)

        self.current_states = self._get_epsilon_closure(self.initial_state, self.initial_stack.copy())

        for symbol in simulation_input:
            if symbol not in self.alphabet:
                return False

            next_states = set()

            for current_state, current_stack in self.current_states:
                if symbol in current_state.transitions:
                    for transition in current_state.transitions[symbol]:
                        new_stack = self._apply_stack_operation(
                            list(current_stack),
                            transition.stack_symbol,
                            transition.stack_push
                        )

                        if new_stack is not None:
                            next_states.update(
                                self._get_epsilon_closure(transition.target, new_stack)
                            )

            if not next_states:
                return False

            self.current_states = next_states

        acceptance = any(
            state.is_final and (not check_empty_stack or len(stack) == 1)
            for state, stack in self.current_states
        )

        self.output[simulation_input] = {
            "states": [state.name for state, _ in self.current_states],
            "accepted": acceptance
        }
        return acceptance


class Turing(Automaton):
    def __init__(self, name='Turing Machine', description='', blank_symbol='|'):
        super().__init__(name, description, 'Turing')
        self.tape = []
        self.head_position = 1
        self.blank_symbol = blank_symbol

    def add_transition(self, source: str, target: str, tape_symbol: Union[str, List[str]],
                       tape_write: Union[str, List[str]], move: str, by=By.NAME,
                       mapping_type: MappingType=MappingType.ONE_TO_ONE) -> None:
        if isinstance(tape_symbol, list) and isinstance(tape_write, list):
            if mapping_type == MappingType.ALL_TO_ALL:
                # All-to-All mapping: Create transitions for every combination
                for sym in tape_symbol:
                    for write in tape_write:
                        self._add_single_transition(source, target, sym, write, move, by)
            elif mapping_type == MappingType.ONE_TO_ONE:
                # One-to-One mapping: Only valid if both lists are of the same length
                if len(tape_symbol) != len(tape_write):
                    raise ValueError("tape_symbol and tape_write lists must be of the same length for ONE_TO_ONE mapping")
                for sym, write in zip(tape_symbol, tape_write):
                    self._add_single_transition(source, target, sym, write, move, by)

        else:
            # Handle cases where tape_symbol or tape_write is a single item
            if not isinstance(tape_symbol, list):
                tape_symbol = [tape_symbol]
            if not isinstance(tape_write, list):
                tape_write = [tape_write]

            for sym in tape_symbol:
                for write in tape_write:
                    self._add_single_transition(source, target, sym, write, move, by)

    def _add_single_transition(self, source: str, target: str, tape_symbol: str,
                               tape_write: str, move: str, by=By.NAME) -> None:
        if tape_symbol not in self.stack_alphabet and tape_symbol != "":
            self.stack_alphabet.add(tape_symbol)
        if tape_write not in self.stack_alphabet and tape_write != "":
            self.stack_alphabet.add(tape_write)

        source_state, target_state = self._get_source_and_target(by, source, target)

        if tape_symbol in source_state.transitions:
            raise ValueError(f"Duplicate transition for input '{tape_symbol}'")

        transition = TuringTransition(source_state, target_state, tape_symbol, tape_write, move)

        source_state.transitions[tape_symbol] = transition
        source_state.used_symbols.add(tape_symbol)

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
    ) -> Union[tuple[bool, list[str]], tuple[bool, list[str], int]]:
        self.current_state = self.initial_state
        self.tape = list(self.blank_symbol) + list(simulation_input) + list(self.blank_symbol)
        self.head_position = 1

        iteration = 0
        while True:
            tape_symbol = self.tape[self.head_position]
            transition = self.current_state.transitions.get(tape_symbol)
            if not transition:
                if return_steps:
                    return self.current_state.is_final, self.tape, iteration
                return self.current_state.is_final, self.tape
            if iteration >= max_iterations:
                if return_steps:
                    return False, self.tape, iteration
                return False, self.tape

            self.tape[self.head_position] = transition.tape_write
            self.head_position += 1 if transition.move == 'R' else -1 if transition.move == 'L' else 0

            if self.head_position < 0:
                self.tape.insert(0, self.blank_symbol)
                self.head_position = 0
            elif self.head_position >= len(self.tape):
                self.tape.append(self.blank_symbol)

            self.current_state = transition.target
            iteration += 1


class MultiStackPDA(Automaton):
    def __init__(self, stack_amount=2, name='Multi-Stack PDA', deterministic=True, initial_stacks: List[List[str]]=None, description='', require_empty_stack=False):
        super().__init__(name, description, 'MSPDA')
        if initial_stacks is None:
            self.initial_stacks: List[List[str]] = [['|'] for _ in range(stack_amount)]
        else:
            if len(initial_stacks) != stack_amount:
                raise ValueError("Number of initial stacks does not match stack_amount")
            self.initial_stacks: List[List[str]] = initial_stacks
        self.stacks: List[List[str]] = [stack.copy() for stack in self.initial_stacks]
        self.stack_alphabet: Set[str] = set([symbol for stack in self.initial_stacks for symbol in stack])
        self.deterministic = deterministic
        self.stack_amount = stack_amount
        self.stack_names = [f"stack_{i}" for i in range(stack_amount)]
        if not self.deterministic:
            self.current_state = None
        self.require_empty_stack = require_empty_stack

class MultiTapeTuring(Automaton):
    def __init__(self, name='Multi-Tape Turing Machine', description='', blank_symbol='|'):
        super().__init__(name, description, 'Multi-Tape Turing')
        self.tapes = []
        self.head_positions = [1]
        self.blank_symbol = blank_symbol
