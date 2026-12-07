import itertools
import json
import unittest
from unittest.mock import patch

from automata.automata_classes import DFA, NFA
from automata.conversion.nfa_to_dfa import (
    create_dfa, nfa_to_dfa, subset_construction)
from automata.errors import (
    AutomataValidationError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.state import AutomatonState


class TestNfaToDfa(unittest.TestCase):
    @staticmethod
    def _epsilon_branching_nfa():
        nfa = NFA(name="branching")
        nfa.add_state("start")
        nfa.add_state("left")
        nfa.add_state("right")
        nfa.add_state("after")
        nfa.add_state("accept", is_final=True)
        nfa.add_epsilon_transition("start", "left")
        nfa.add_epsilon_transition("start", "right")
        nfa.add_transition("left", "after", "a")
        nfa.add_epsilon_transition("after", "accept")
        nfa.add_transition("right", "accept", "b")
        nfa.add_transition("accept", "accept", "b")
        return nfa

    @staticmethod
    def _words(alphabet, maximum_length=4):
        for length in range(maximum_length + 1):
            for symbols in itertools.product(alphabet, repeat=length):
                yield "".join(symbols)

    def assert_language_equal(self, nfa, dfa, alphabet):
        for word in self._words(alphabet):
            with self.subTest(word=word):
                self.assertEqual(
                    bool(nfa.process_input(word)),
                    bool(dfa.process_input(word)))

    def assert_token_language_equal(self, nfa, dfa, alphabet):
        for length in range(5):
            for symbols in itertools.product(alphabet, repeat=length):
                word = list(symbols)
                with self.subTest(word=word):
                    self.assertEqual(
                        bool(nfa.process_input(word)),
                        bool(dfa.process_input(word)))

    def test_exhaustive_language_oracle_through_length_four(self):
        fixtures = [("ordinary branching", self._epsilon_branching_nfa())]

        empty_language = NFA(name="empty language")
        empty_language.add_state("start")
        empty_language.add_transition("start", "start", "a")
        fixtures.append(("empty language", empty_language))

        epsilon_only = NFA(name="epsilon only")
        epsilon_only.add_state("start")
        epsilon_only.add_state("accept", is_final=True)
        epsilon_only.add_epsilon_transition("start", "accept")
        fixtures.append(("epsilon-only acceptance", epsilon_only))

        transitive = NFA(name="transitive epsilon")
        transitive.add_state("start")
        transitive.add_state("one")
        transitive.add_state("two")
        transitive.add_state("accept", is_final=True)
        transitive.add_epsilon_transition("start", "one")
        transitive.add_epsilon_transition("one", "two")
        transitive.add_epsilon_transition("two", "accept")
        fixtures.append(("transitive epsilon chain", transitive))

        cyclic = NFA(name="cyclic")
        cyclic.add_state("start")
        cyclic.add_state("loop")
        cyclic.add_state("accept", is_final=True)
        cyclic.add_epsilon_transition("start", "loop")
        cyclic.add_epsilon_transition("loop", "start")
        cyclic.add_transition("loop", "accept", "a")
        cyclic.add_transition("accept", "loop", "b")
        fixtures.append(("cyclic epsilon", cyclic))

        before_after = NFA(name="before after")
        before_after.add_state("start")
        before_after.add_state("before")
        before_after.add_state("after")
        before_after.add_state("accept", is_final=True)
        before_after.add_epsilon_transition("start", "before")
        before_after.add_transition("before", "after", "a")
        before_after.add_epsilon_transition("after", "accept")
        fixtures.append(("epsilon before and after input", before_after))

        multiple_finals = NFA(name="multiple finals")
        multiple_finals.add_state("start")
        multiple_finals.add_state("left", is_final=True)
        multiple_finals.add_state("right", is_final=True)
        multiple_finals.add_transition("start", "left", "a")
        multiple_finals.add_transition("start", "right", "b")
        fixtures.append(("multiple finals and missing moves", multiple_finals))

        complete = NFA(name="complete")
        complete.add_state("start", is_final=True)
        complete.add_transition("start", "start", "a")
        complete.add_transition("start", "start", "b")
        fixtures.append(("complete without dead", complete))

        unreachable = NFA(name="unreachable")
        unreachable.add_state("start")
        unreachable.add_state("accept", is_final=True)
        unreachable.add_state("unused", is_final=True)
        unreachable.add_transition("start", "accept", "a")
        unreachable.add_transition("unused", "unused", "b")
        fixtures.append(("unreachable state", unreachable))

        for label, nfa in fixtures:
          for allow_partial in (False, True):
            with self.subTest(fixture=label, allow_partial=allow_partial):
                dfa = nfa_to_dfa(nfa, allow_partial=allow_partial)
                alphabet = tuple(sorted(nfa.alphabet))
                self.assert_language_equal(nfa, dfa, alphabet)

        multichar = NFA(name="multichar")
        multichar.add_state("start")
        multichar.add_state("middle")
        multichar.add_state("accept", is_final=True)
        multichar.add_transition("start", "middle", "left")
        multichar.add_transition("middle", "accept", "right")
        for allow_partial in (False, True):
            converted = nfa_to_dfa(
                multichar, allow_partial=allow_partial)
            self.assert_token_language_equal(
                multichar, converted, ("left", "right"))

    def test_start_and_post_move_epsilon_closures_are_used(self):
        nfa = self._epsilon_branching_nfa()

        dfa = subset_construction(nfa)

        self.assertEqual(
            '["left","right","start"]', dfa.initial_state.name)
        after_a = dfa.initial_state.transitions["a"].target
        self.assertEqual('["accept","after"]', after_a.name)
        self.assertTrue(after_a.is_final)

    def test_subset_names_are_canonical_json_and_ids_are_sequential(self):
        dfa = subset_construction(self._epsilon_branching_nfa())

        ids = []
        for state in dfa.states.values():
            decoded = json.loads(state.name)
            self.assertEqual(sorted(decoded), decoded)
            ids.append(state.id)
        self.assertEqual(list(range(1, len(ids) + 1)), ids)

    def test_reachable_dfa_is_total_and_dead_state_is_conditional(self):
        partial = subset_construction(self._epsilon_branching_nfa())
        self.assertIn("[]", partial.states)
        for state in partial.states.values():
            self.assertEqual(partial.alphabet, set(state.transitions))
        dead = partial.states["[]"]
        self.assertTrue(all(
            transition.target is dead
            for transition in dead.transitions.values()))

        complete = NFA(name="complete")
        complete.add_state("only", is_final=True)
        complete.add_transition("only", "only", "a")
        complete.add_transition("only", "only", "b")
        converted = subset_construction(complete)
        self.assertNotIn("[]", converted.states)
        self.assertEqual(1, len(converted.states))

    @staticmethod
    def _ordered_fixture(reverse=False):
        nfa = NFA(name="ordered")
        names = ["start", "left", "right", "accept"]
        for name in (reversed(names) if reverse else names):
            nfa.add_state(name, is_final=name == "accept")
        nfa.set_initial_state("start")
        edges = [
            ("start", "left", ""),
            ("start", "right", ""),
            ("left", "accept", "a"),
            ("right", "accept", "b"),
        ]
        for source, target, symbol in (
                reversed(edges) if reverse else edges):
            if symbol == "":
                nfa.add_epsilon_transition(source, target)
            else:
                nfa.add_transition(source, target, symbol)
        return nfa

    @staticmethod
    def _graph_signature(dfa):
        return tuple(
            (state.name, state.id, state.is_final,
             tuple((repr(symbol), transition.target.name)
                   for symbol, transition in state.transitions.items()))
            for state in dfa.states.values())

    def test_graph_and_ids_do_not_depend_on_nfa_insertion_order(self):
        forward = subset_construction(self._ordered_fixture())
        reverse = subset_construction(self._ordered_fixture(reverse=True))

        self.assertEqual(
            self._graph_signature(forward),
            self._graph_signature(reverse))

    def test_ids_use_canonical_names_not_bfs_discovery_order(self):
        nfa = NFA(name="canonical ids")
        nfa.add_state("start")
        nfa.add_state("z")
        nfa.add_state("a")
        nfa.add_transition("start", "z", "a")
        nfa.add_transition("start", "a", "b")
        for state in ("z", "a"):
            nfa.add_transition(state, state, "a")
            nfa.add_transition(state, state, "b")

        dfa = subset_construction(nfa)

        self.assertEqual(1, dfa.states['["start"]'].id)
        self.assertEqual(2, dfa.states['["a"]'].id)
        self.assertEqual(3, dfa.states['["z"]'].id)
        self.assertEqual(
            '["z"]', dfa.states['["start"]'].transitions["a"].target.name)

    def test_conversion_does_not_mutate_source_structure(self):
        nfa = self._epsilon_branching_nfa()
        nfa.description = "preserved description"
        state_order = tuple(nfa.states)
        alphabet = set(nfa.alphabet)
        transition_snapshot = {
            name: {
                symbol: tuple(id(edge) for edge in (
                    edges if isinstance(edges, list) else [edges]))
                for symbol, edges in state.transitions.items()
            }
            for name, state in nfa.states.items()
        }
        used_symbols = {
            name: set(state.used_symbols)
            for name, state in nfa.states.items()}

        source_state_ids = {id(state) for state in nfa.states.values()}
        source_transition_ids = {
            id(edge)
            for state in nfa.states.values()
            for edges in state.transitions.values()
            for edge in (edges if isinstance(edges, list) else [edges])}
        with patch.object(
                nfa, "process_input",
                side_effect=AssertionError("source simulation is forbidden")):
            dfa = subset_construction(nfa)

        self.assertEqual(state_order, tuple(nfa.states))
        self.assertEqual(alphabet, nfa.alphabet)
        self.assertEqual(used_symbols, {
            name: set(state.used_symbols)
            for name, state in nfa.states.items()})
        self.assertEqual(transition_snapshot, {
            name: {
                symbol: tuple(id(edge) for edge in (
                    edges if isinstance(edges, list) else [edges]))
                for symbol, edges in state.transitions.items()
            }
            for name, state in nfa.states.items()
        })
        self.assertEqual("branching (DFA)", dfa.name)
        self.assertEqual("preserved description", dfa.description)
        self.assertTrue(dfa.check_automaton())
        self.assertIsNot(nfa.states, dfa.states)
        self.assertIsNot(nfa.alphabet, dfa.alphabet)
        self.assertTrue(source_state_ids.isdisjoint(
            {id(state) for state in dfa.states.values()}))
        self.assertTrue(source_transition_ids.isdisjoint({
            id(transition)
            for state in dfa.states.values()
            for transition in state.transitions.values()}))
        for source_state in nfa.states.values():
            for target_state in dfa.states.values():
                self.assertIsNot(
                    source_state.transitions, target_state.transitions)

    def test_entry_points_match(self):
        nfa = self._epsilon_branching_nfa()

        self.assertIs(nfa_to_dfa, subset_construction)
        self.assertIs(nfa_to_dfa, create_dfa)
        for allow_partial in (False, True):
            signatures = {
                self._graph_signature(entry(nfa, allow_partial=allow_partial))
                for entry in (nfa_to_dfa, subset_construction, create_dfa)}
            self.assertEqual(1, len(signatures))

    def test_partial_mode_omits_empty_targets_but_retains_alphabet_and_language(self):
        nfa = self._epsilon_branching_nfa()
        total = nfa_to_dfa(nfa)
        partial = nfa_to_dfa(nfa, allow_partial=True)
        self.assertFalse(total.allow_partial)
        self.assertTrue(partial.allow_partial)
        self.assertIn("[]", total.states)
        self.assertNotIn("[]", partial.states)
        self.assertEqual({"a", "b"}, partial.alphabet)
        self.assertTrue(any(
            set(state.transitions) != partial.alphabet
            for state in partial.states.values()))
        self.assert_language_equal(nfa, partial, ("a", "b"))

        unused_symbol = NFA(name="retained alphabet")
        unused_symbol.add_state("start", is_final=True)
        unused_symbol.alphabet.update({"a", "unused"})
        converted = nfa_to_dfa(unused_symbol, allow_partial=True)
        self.assertEqual({"a", "unused"}, converted.alphabet)
        self.assertEqual({}, converted.initial_state.transitions)

    def test_allow_partial_requires_exact_bool_for_all_aliases(self):
        nfa = self._epsilon_branching_nfa()
        for entry in (nfa_to_dfa, subset_construction, create_dfa):
            for invalid in (0, 1, None, "false", [], object()):
                with self.subTest(entry=entry.__name__, invalid=invalid), self.assertRaises(TransitionValidationError):
                    entry(nfa, allow_partial=invalid)

    def test_typed_failures_for_wrong_type_missing_initial_and_bad_target(self):
        with self.assertRaises(UnsupportedOperationError) as wrong_type:
            subset_construction(DFA())
        self.assertIs(UnsupportedOperationError, type(wrong_type.exception))
        with self.assertRaises(AutomataValidationError) as missing_initial:
            subset_construction(NFA())
        self.assertIs(AutomataValidationError, type(missing_initial.exception))

        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("target")
        nfa.add_transition("start", "target", "a")
        nfa.states["start"].transitions["a"][0].target = AutomatonState(
            "foreign", 99)
        with self.assertRaises(TransitionValidationError):
            subset_construction(nfa)

    def test_malformed_target_on_unreachable_state_is_rejected_preflight(self):
        nfa = NFA()
        nfa.add_state("start", is_final=True)
        nfa.add_state("unreachable")
        nfa.add_state("target")
        nfa.add_transition("unreachable", "target", "a")
        nfa.states["unreachable"].transitions["a"][0].target = (
            AutomatonState("foreign", 99))

        with self.assertRaises(TransitionValidationError):
            subset_construction(nfa)


if __name__ == "__main__":
    unittest.main()
