"""Canonical DFA/NFA to Python-compatible regular-expression conversion."""

from automata.automata_classes import DFA, NFA
from automata.errors import (
    AutomataValidationError,
    UnsupportedOperationError,
)
from automata.conversion.regex_algebra import (
    EMPTY,
    EPSILON,
    Literal,
    concat,
    render,
    star,
    union,
)


def _edges_from(state):
    for symbol, transitions in state.transitions.items():
        edges = transitions if isinstance(transitions, list) else [transitions]
        for transition in edges:
            yield symbol, transition


def _validate_automaton(automaton):
    if not isinstance(automaton, (DFA, NFA)):
        raise UnsupportedOperationError(
            "Regex conversion supports only DFA and NFA")
    if automaton.initial_state is None:
        raise AutomataValidationError("Initial state is not configured")
    known = set(automaton.states.values())
    for state in automaton.states.values():
        for symbol, transition in _edges_from(state):
            _validate_symbol(automaton, symbol)
            if getattr(transition, "target", None) not in known:
                raise AutomataValidationError(
                    "Transition targets an unknown state")


def _validate_symbol(automaton, symbol):
    if not isinstance(symbol, str) or len(symbol) > 1:
        raise UnsupportedOperationError(
            "Regex conversion requires one-character string tokens")
    if symbol == "" and not isinstance(automaton, NFA):
        raise UnsupportedOperationError(
            "DFA epsilon transitions are unsupported")


def _node_key(node):
    return node.name


def convert_to_regex(automaton):
    _validate_automaton(automaton)
    final_states = [
        state for state in automaton.states.values() if state.is_final]
    if not final_states:
        return None

    synthetic_start = object()
    synthetic_final = object()
    original_states = tuple(sorted(
        automaton.states.values(), key=_node_key))
    nodes = [synthetic_start, *original_states, synthetic_final]
    edges = {}

    def get(source, target):
        return edges.get((source, target), EMPTY)

    def add(source, target, expression):
        edges[(source, target)] = union(get(source, target), expression)

    add(synthetic_start, automaton.initial_state, EPSILON)
    for final_state in final_states:
        add(final_state, synthetic_final, EPSILON)
    for state in original_states:
        for symbol, transition in _edges_from(state):
            add(state, transition.target,
                EPSILON if symbol == "" else Literal(symbol))

    active = list(nodes)
    for eliminated in original_states:
        remaining = [node for node in active if node is not eliminated]
        loop = star(get(eliminated, eliminated))
        for source in remaining:
            incoming = get(source, eliminated)
            if incoming is EMPTY:
                continue
            for target in remaining:
                outgoing = get(eliminated, target)
                if outgoing is EMPTY:
                    continue
                add(source, target, concat(incoming, loop, outgoing))
        edges = {
            pair: expression for pair, expression in edges.items()
            if eliminated not in pair
        }
        active = remaining

    expression = get(synthetic_start, synthetic_final)
    return None if expression is EMPTY else render(expression)


class AutomatonToRegexConverter:
    """Compatibility wrapper around :func:`convert_to_regex`."""

    def __init__(self, automaton):
        self.automaton = automaton
        self.transition_regex = {}
        self._expression_table = {}
        self._initialized = False

    def _refresh_snapshot(self):
        self.transition_regex = {
            source: {
                target: ("" if expression is EMPTY else render(expression))
                for target, expression in targets.items()}
            for source, targets in self._expression_table.items()}

    def initialize_regex_transitions(self):
        _validate_automaton(self.automaton)
        names = tuple(sorted(self.automaton.states))
        self._expression_table = {
            source: {target: EMPTY for target in names}
            for source in names}
        for state in self.automaton.states.values():
            for symbol, transition in _edges_from(state):
                source = state.name
                target = transition.target.name
                expression = EPSILON if symbol == "" else Literal(symbol)
                self._expression_table[source][target] = union(
                    self._expression_table[source][target], expression)
        self._initialized = True
        self._refresh_snapshot()
        return self.transition_regex

    def _add_transition(self, source, target, symbol):
        if not self._initialized:
            self.initialize_regex_transitions()
        if (source not in self._expression_table or
                target not in self._expression_table):
            raise AutomataValidationError(
                f"Unknown transition endpoint: {source!r} -> {target!r}")
        _validate_symbol(self.automaton, symbol)
        expression = EPSILON if symbol == "" else Literal(symbol)
        self._expression_table[source][target] = union(
            self._expression_table[source][target], expression)
        self._refresh_snapshot()

    def eliminate_state(self, state_name):
        if not self._initialized:
            self.initialize_regex_transitions()
        if state_name not in self._expression_table:
            raise AutomataValidationError(
                f"Unknown state: {state_name!r}")
        remaining = [
            name for name in self._expression_table if name != state_name]
        loop = star(self._expression_table[state_name][state_name])
        for source in remaining:
            incoming = self._expression_table[source][state_name]
            if incoming is EMPTY:
                continue
            for target in remaining:
                outgoing = self._expression_table[state_name][target]
                if outgoing is EMPTY:
                    continue
                self._expression_table[source][target] = union(
                    self._expression_table[source][target],
                    concat(incoming, loop, outgoing))
        self._expression_table.pop(state_name)
        for targets in self._expression_table.values():
            targets.pop(state_name)
        self._refresh_snapshot()
        return None

    def to_regex(self):
        return convert_to_regex(self.automaton)
