import itertools
import re
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from automata.automata_classes import DFA, NFA, Turing
from automata.conversion.convert_from_regex import (
    AutomatonToRegexConverter as LegacyConverter,
)
from automata.conversion.convert_to_regex import (
    AutomatonToRegexConverter,
    convert_to_regex,
)
from automata.conversion.regex_algebra import (
    EMPTY,
    EPSILON,
    Concat,
    Literal,
    UnionExpr,
    concat,
    render,
    star,
    union,
)
from automata.errors import (
    AutomataValidationError,
    UnsupportedOperationError,
)
from automata.state import AutomatonState


class TestRegexConversion(unittest.TestCase):
    @staticmethod
    def _words(alphabet):
        for length in range(5):
            for symbols in itertools.product(alphabet, repeat=length):
                yield "".join(symbols)

    def assert_language_equal(self, automaton, alphabet):
        expression = convert_to_regex(automaton)
        for word in self._words(alphabet):
            with self.subTest(machine=automaton.name, word=word):
                expected = bool(automaton.process_input(word))
                actual = False if expression is None else bool(
                    re.fullmatch(expression, word))
                self.assertEqual(expected, actual)

    @staticmethod
    def _fixtures():
        fixtures = []

        exact = DFA(name="exact")
        exact.add_state("start")
        exact.add_state("accept", is_final=True)
        exact.add_transition("start", "accept", "a")
        fixtures.append((exact, ("a", "b")))

        final_outgoing = DFA(name="final outgoing", allow_partial=True)
        final_outgoing.add_state("start")
        final_outgoing.add_state("accept", is_final=True)
        final_outgoing.add_state("later", is_final=True)
        final_outgoing.add_transition("start", "accept", "a")
        final_outgoing.add_transition("accept", "later", "b")
        fixtures.append((final_outgoing, ("a", "b")))

        multiple = NFA(name="multiple finals")
        multiple.add_state("start")
        multiple.add_state("left", is_final=True)
        multiple.add_state("right", is_final=True)
        multiple.add_transition("start", "left", "a")
        multiple.add_transition("start", "right", "b")
        fixtures.append((multiple, ("a", "b")))

        epsilon = NFA(name="epsilon chain")
        epsilon.add_state("start")
        epsilon.add_state("before")
        epsilon.add_state("after")
        epsilon.add_state("accept", is_final=True)
        epsilon.add_epsilon_transition("start", "before")
        epsilon.add_transition("before", "after", "a")
        epsilon.add_epsilon_transition("after", "accept")
        epsilon.add_transition("accept", "accept", "b")
        fixtures.append((epsilon, ("a", "b")))

        cyclic = NFA(name="epsilon cyclic")
        cyclic.add_state("start", is_final=True)
        cyclic.add_state("loop")
        cyclic.add_epsilon_transition("start", "loop")
        cyclic.add_epsilon_transition("loop", "start")
        cyclic.add_transition("loop", "loop", "a")
        fixtures.append((cyclic, ("a",)))

        branching = NFA(name="branching")
        branching.add_state("start")
        branching.add_state("left")
        branching.add_state("right")
        branching.add_state("accept", is_final=True)
        branching.add_transition("start", "left", "a")
        branching.add_transition("start", "right", "a")
        branching.add_transition("left", "accept", "a")
        branching.add_transition("right", "accept", "b")
        fixtures.append((branching, ("a", "b")))

        parallel_loop = NFA(name="parallel loop precedence")
        parallel_loop.add_state("loop")
        parallel_loop.add_state("accept", is_final=True)
        parallel_loop.add_transition("loop", "loop", "a")
        parallel_loop.add_transition("loop", "loop", "b")
        parallel_loop.add_transition("loop", "accept", "c")
        fixtures.append((parallel_loop, ("a", "b", "c")))

        unreachable = NFA(name="ordinary unreachable")
        unreachable.add_state("start")
        unreachable.add_state("accept", is_final=True)
        unreachable.add_state("unused", is_final=True)
        unreachable.add_transition("start", "accept", "a")
        unreachable.add_transition("unused", "unused", "b")
        fixtures.append((unreachable, ("a", "b")))
        return fixtures

    def test_exhaustive_language_equivalence_through_length_four(self):
        for automaton, alphabet in self._fixtures():
            self.assert_language_equal(automaton, alphabet)

    def test_no_final_states_returns_none(self):
        for automaton in (DFA(), NFA()):
            automaton.add_state("start")
            self.assertIsNone(convert_to_regex(automaton))

    def test_initial_final_and_empty_language(self):
        accepting = DFA(allow_partial=True)
        accepting.add_state("start", is_final=True)
        self.assertEqual("", convert_to_regex(accepting))
        self.assertTrue(re.fullmatch(convert_to_regex(accepting), "") is not None)

        rejecting = DFA(allow_partial=True)
        rejecting.add_state("start")
        self.assertIsNone(convert_to_regex(rejecting))

    def test_metacharacters_are_escaped(self):
        for token in (".", "*", "+", "?", "|", "(", ")", "[", "\\"):
            with self.subTest(token=token):
                dfa = DFA(allow_partial=True)
                dfa.add_state("start")
                dfa.add_state("accept", is_final=True)
                dfa.add_transition("start", "accept", token)
                expression = convert_to_regex(dfa)
                self.assertIsNotNone(re.fullmatch(expression, token))
                self.assertIsNone(re.fullmatch(expression, "x"))

    def test_repeated_and_insertion_permuted_output_is_identical(self):
        def build(reverse=False):
            nfa = NFA(name="stable")
            names = ["start", "left", "right", "accept"]
            for name in (reversed(names) if reverse else names):
                nfa.add_state(name, is_final=name == "accept")
            nfa.set_initial_state("start")
            edges = [
                ("start", "left", "a"),
                ("start", "right", "a"),
                ("left", "accept", "b"),
                ("right", "accept", "a"),
            ]
            for source, target, symbol in (
                    reversed(edges) if reverse else edges):
                nfa.add_transition(source, target, symbol)
            return nfa

        forward = build()
        reverse = build(reverse=True)
        first = convert_to_regex(forward)
        self.assertEqual(first, convert_to_regex(forward))
        self.assertEqual(first, convert_to_regex(reverse))

    def test_synthetic_names_cannot_collide(self):
        nfa = NFA()
        nfa.add_state("__synthetic_start__")
        nfa.add_state("__synthetic_final__", is_final=True)
        nfa.add_transition(
            "__synthetic_start__", "__synthetic_final__", "a")

        self.assertEqual("a", convert_to_regex(nfa))

    def test_source_is_not_mutated_or_simulated(self):
        nfa, _ = self._fixtures()[3]
        states = tuple(nfa.states)
        alphabet = set(nfa.alphabet)
        transitions = {
            name: {symbol: tuple(id(edge) for edge in edges)
                   for symbol, edges in state.transitions.items()}
            for name, state in nfa.states.items()}

        with patch.object(
                nfa, "process_input",
                side_effect=AssertionError("must not simulate")):
            convert_to_regex(nfa)

        self.assertEqual(states, tuple(nfa.states))
        self.assertEqual(alphabet, nfa.alphabet)
        self.assertEqual(transitions, {
            name: {symbol: tuple(id(edge) for edge in edges)
                   for symbol, edges in state.transitions.items()}
            for name, state in nfa.states.items()})

    def test_exact_typed_failures(self):
        with self.assertRaises(UnsupportedOperationError) as wrong_type:
            convert_to_regex(Turing())
        self.assertIs(UnsupportedOperationError, type(wrong_type.exception))
        with self.assertRaises(AutomataValidationError) as missing:
            convert_to_regex(DFA())
        self.assertIs(AutomataValidationError, type(missing.exception))

        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("accept", is_final=True)
        nfa.add_transition("start", "accept", "token")
        with self.assertRaises(UnsupportedOperationError) as multichar:
            convert_to_regex(nfa)
        self.assertIs(UnsupportedOperationError, type(multichar.exception))
        with self.assertRaises(UnsupportedOperationError) as compatibility_multi:
            AutomatonToRegexConverter(nfa).initialize_regex_transitions()
        self.assertIs(
            UnsupportedOperationError, type(compatibility_multi.exception))

        nfa.states["start"].transitions.clear()
        nfa.alphabet.clear()
        nfa.add_transition("start", "accept", 1)
        with self.assertRaises(UnsupportedOperationError) as non_string:
            convert_to_regex(nfa)
        self.assertIs(UnsupportedOperationError, type(non_string.exception))
        with self.assertRaises(UnsupportedOperationError) as compatibility_non_string:
            AutomatonToRegexConverter(nfa).initialize_regex_transitions()
        self.assertIs(
            UnsupportedOperationError,
            type(compatibility_non_string.exception))

    def test_malformed_targets_are_exact_typed_reachable_and_unreachable(self):
        for reachable in (True, False):
            with self.subTest(reachable=reachable):
                nfa = NFA()
                nfa.add_state("start")
                nfa.add_state("accept", is_final=True)
                nfa.add_state("unused")
                source = "start" if reachable else "unused"
                nfa.add_transition(source, "accept", "a")
                nfa.states[source].transitions["a"][0].target = (
                    AutomatonState("foreign", 99))

                with self.assertRaises(AutomataValidationError) as canonical:
                    convert_to_regex(nfa)
                self.assertIs(
                    AutomataValidationError, type(canonical.exception))
                with self.assertRaises(AutomataValidationError) as compatibility:
                    AutomatonToRegexConverter(
                        nfa).initialize_regex_transitions()
                self.assertIs(
                    AutomataValidationError, type(compatibility.exception))

    def test_converter_compatibility_surface(self):
        self.assertIs(LegacyConverter, AutomatonToRegexConverter)
        dfa = DFA(allow_partial=True)
        dfa.add_state("start")
        dfa.add_state("middle")
        dfa.add_state("accept", is_final=True)
        dfa.add_transition("start", "middle", "a")
        dfa.add_transition("middle", "middle", "b")
        dfa.add_transition("middle", "accept", "c")
        canonical = convert_to_regex(dfa)
        converter = AutomatonToRegexConverter(dfa)
        table = converter.initialize_regex_transitions()
        self.assertEqual("a", table["start"]["middle"])

        converter._add_transition("start", "middle", "a")
        self.assertEqual("a", converter.transition_regex["start"]["middle"])
        converter._add_transition("start", "middle", ".")
        combined = converter.transition_regex["start"]["middle"]
        self.assertIsNotNone(re.fullmatch(combined, "a"))
        self.assertIsNotNone(re.fullmatch(combined, "."))
        with self.assertRaises(AutomataValidationError):
            converter._add_transition("missing", "middle", "a")
        with self.assertRaises(UnsupportedOperationError):
            converter._add_transition("start", "middle", "token")

        self.assertIsNone(converter.eliminate_state("middle"))
        eliminated = converter.transition_regex["start"]["accept"]
        for word in ("ac", "abc", "abbbc", ".c", ".bbc"):
            self.assertIsNotNone(re.fullmatch(eliminated, word))
        self.assertNotIn("middle", converter.transition_regex)

        reset = converter.initialize_regex_transitions()
        self.assertIn("middle", reset)
        self.assertEqual("a", reset["start"]["middle"])
        self.assertEqual(reset, converter.initialize_regex_transitions())
        self.assertEqual(canonical, converter.to_regex())
        self.assertEqual(canonical, converter.to_regex())
        with self.assertRaises(AutomataValidationError):
            converter.eliminate_state("missing")

    def test_frozen_algebra_simplification_and_rendering(self):
        literal_a = Literal("a")
        literal_meta = Literal(".")
        self.assertIs(literal_a, union(EMPTY, literal_a))
        self.assertIs(literal_a, concat(EPSILON, literal_a))
        self.assertIs(EPSILON, star(EMPTY))
        self.assertEqual(union(literal_a, literal_meta),
                         union(literal_meta, literal_a, literal_a))
        self.assertEqual("\\.", render(literal_meta))
        self.assertIsInstance(union(literal_a, literal_meta), UnionExpr)
        self.assertIsInstance(concat(literal_a, literal_meta), Concat)
        with self.assertRaises(FrozenInstanceError):
            literal_a.token = "b"


if __name__ == "__main__":
    unittest.main()
