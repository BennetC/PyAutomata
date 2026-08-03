"""Language-preserving NFA to DFA subset construction."""

from collections import deque
import json

from automata.automata_classes import DFA, NFA
from automata.errors import (
    AutomataValidationError,
    TransitionValidationError,
    UnsupportedOperationError,
)


def _symbol_key(symbol):
    return type(symbol).__name__, repr(symbol)


def _subset_name(states):
    return json.dumps(
        sorted(state.name for state in states),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _transition_targets(nfa, state, symbol):
    transitions = state.transitions.get(symbol)
    if transitions is None:
        return set()
    if not isinstance(transitions, list):
        transitions = [transitions]
    known_states = set(nfa.states.values())
    targets = set()
    for transition in transitions:
        target = getattr(transition, "target", None)
        if target not in known_states:
            raise TransitionValidationError(
                "NFA transition targets an unknown state")
        targets.add(target)
    return targets


def _epsilon_closure(nfa, states):
    closure = set(states)
    pending = list(states)
    while pending:
        state = pending.pop()
        for target in _transition_targets(nfa, state, ""):
            if target not in closure:
                closure.add(target)
                pending.append(target)
    return frozenset(closure)


def _validate_nfa_structure(nfa):
    known_states = set(nfa.states.values())
    for state in nfa.states.values():
        for transitions in state.transitions.values():
            edges = transitions if isinstance(transitions, list) else [transitions]
            for transition in edges:
                target = getattr(transition, "target", None)
                if target not in known_states:
                    raise TransitionValidationError(
                        "NFA transition targets an unknown state")


def subset_construction(automaton):
    """Return a total reachable DFA equivalent to ``automaton``."""
    if not isinstance(automaton, NFA):
        raise UnsupportedOperationError(
            "subset_construction requires an NFA")
    if automaton.initial_state is None:
        raise AutomataValidationError("Initial state is not configured")
    _validate_nfa_structure(automaton)

    alphabet = tuple(sorted(
        (symbol for symbol in automaton.alphabet if symbol != ""),
        key=_symbol_key))
    start_subset = _epsilon_closure(
        automaton, {automaton.initial_state})
    reachable = {start_subset}
    transition_graph = {}
    queue = deque([start_subset])
    while queue:
        subset = queue.popleft()
        transition_graph[subset] = {}
        for symbol in alphabet:
            moved = set()
            for state in subset:
                moved.update(_transition_targets(
                    automaton, state, symbol))
            target_subset = _epsilon_closure(automaton, moved)
            transition_graph[subset][symbol] = target_subset
            if target_subset not in reachable:
                reachable.add(target_subset)
                queue.append(target_subset)

    ordered_subsets = [start_subset]
    ordered_subsets.extend(sorted(
        (subset for subset in reachable if subset != start_subset),
        key=_subset_name))
    dfa = DFA(name=f"{automaton.name} (DFA)",
              description=automaton.description)
    for subset in ordered_subsets:
        dfa.add_state(
            _subset_name(subset),
            is_final=any(member.is_final for member in subset),
        )
    for subset in ordered_subsets:
        for symbol in alphabet:
            dfa.add_transition(
                _subset_name(subset),
                _subset_name(transition_graph[subset][symbol]),
                symbol)

    return dfa


def create_dfa(automaton):
    """Backward-compatible entry point for NFA subset construction."""
    return subset_construction(automaton)
