import unittest

from automata.automata_classes import DFA, MEALY
from automata.errors import (
    AutomataError,
    AutomataValidationError,
    DuplicateStateError,
    DuplicateTransitionError,
    InvalidSelectorError,
    InvalidStateError,
    StateNotFoundError,
    TransitionValidationError,
)
from automata.state import By, State


class TestTransitionCoordinates(unittest.TestCase):
    @staticmethod
    def _automaton_with_states(automaton):
        automaton.add_state("start")
        automaton.add_state("target", is_final=True)
        return automaton

    def test_scalar_dfa_preserves_non_default_coordinates(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", "a", x=12, y=-7)

        transition = dfa.states["start"].transitions["a"]
        self.assertEqual((12, -7), (transition.x, transition.y))
        self.assertIs(dfa.states["target"], transition.target)

    def test_scalar_mealy_preserves_coordinates_and_output(self):
        mealy = self._automaton_with_states(MEALY())

        mealy.add_transition(
            "start", "target", "a", output="result", x=-3, y=9)

        transition = mealy.states["start"].transitions["a"]
        self.assertEqual((-3, 9), (transition.x, transition.y))
        self.assertEqual("result", transition.output)

    def test_scalar_coordinates_default_to_zero(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", "a")

        transition = dfa.states["start"].transitions["a"]
        self.assertEqual((0, 0), (transition.x, transition.y))

    def test_list_symbols_keep_shared_coordinates(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", ["a", "b"], x=4, y=6)

        for symbol in ("a", "b"):
            transition = dfa.states["start"].transitions[symbol]
            self.assertEqual((4, 6), (transition.x, transition.y))


class TestStateIdentity(unittest.TestCase):
    def test_public_validation_errors_share_typed_value_error_hierarchy(self):
        for error_type in (
                AutomataValidationError, DuplicateStateError,
                DuplicateTransitionError, InvalidSelectorError,
                InvalidStateError, StateNotFoundError,
                TransitionValidationError):
            self.assertTrue(issubclass(error_type, AutomataError))
            self.assertTrue(issubclass(error_type, ValueError))

    def test_state_name_and_explicit_id_validation(self):
        invalid_id_values = (True, False, 1.5, None, "")
        for name in (None, "", 1):
            with self.subTest(name=name):
                with self.assertRaises(InvalidStateError):
                    State(name, 1)
        for state_id in invalid_id_values:
            with self.subTest(state_id=state_id):
                with self.assertRaises(InvalidStateError):
                    State("valid", state_id)

        self.assertEqual("flaci-id", State("valid", "flaci-id").id)

    def test_duplicate_name_and_id_rejection_is_atomic(self):
        dfa = DFA()
        dfa.add_state("start", 10)
        initial_state = dfa.initial_state
        current_state = dfa.current_state

        with self.assertRaises(DuplicateStateError):
            dfa.add_state("start", 11)
        with self.assertRaises(DuplicateStateError):
            dfa.add_state("other", 10)

        self.assertEqual(["start"], list(dfa.states))
        self.assertIs(initial_state, dfa.initial_state)
        self.assertIs(current_state, dfa.current_state)

    def test_auto_ids_skip_explicit_integer_collisions(self):
        dfa = DFA()
        dfa.add_state("one", 1)
        dfa.add_state("three", 3)
        dfa.add_state("auto")
        dfa.add_state("next")

        self.assertEqual(
            [1, 3, 2, 4], [state.id for state in dfa.states.values()])

    def test_unknown_lookups_and_invalid_selectors_are_typed(self):
        dfa = DFA()
        dfa.add_state("start", "start-id")

        with self.assertRaisesRegex(
                StateNotFoundError, "State not found by name: 'missing'"):
            dfa.set_initial_state("missing")
        with self.assertRaisesRegex(
                StateNotFoundError, "State not found by ID: 'missing-id'"):
            dfa.set_initial_state("missing-id", by=By.ID)
        with self.assertRaisesRegex(
                InvalidSelectorError, "Invalid state selector: 999"):
            dfa.set_initial_state("start", by=999)

        self.assertEqual("start", dfa.initial_state.name)


class TestFiniteTransitionValidation(unittest.TestCase):
    @staticmethod
    def _dfa():
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("target")
        return dfa

    def test_invalid_symbol_batch_is_atomic(self):
        dfa = self._dfa()

        with self.assertRaises(TransitionValidationError):
            dfa.add_transition("start", "target", ["a", []])

        self.assertEqual(set(), dfa.alphabet)
        self.assertEqual(set(), dfa.states["start"].used_symbols)
        self.assertEqual({}, dfa.states["start"].transitions)

    def test_empty_symbols_and_nonfinite_coordinates_are_atomic(self):
        for symbols, x, y in (("", 0, 0), ("a", float("nan"), 0),
                              ("a", 0, float("inf")), ("a", True, 0)):
            with self.subTest(symbols=symbols, x=x, y=y):
                dfa = self._dfa()
                with self.assertRaises(TransitionValidationError):
                    dfa.add_transition("start", "target", symbols, x=x, y=y)
                self.assertEqual(set(), dfa.alphabet)
                self.assertEqual({}, dfa.states["start"].transitions)

    def test_deterministic_duplicate_batch_is_atomic(self):
        dfa = self._dfa()
        dfa.add_transition("start", "target", "a")

        with self.assertRaises(DuplicateTransitionError):
            dfa.add_transition("start", "target", ["b", "a"])

        self.assertEqual({"a"}, dfa.alphabet)
        self.assertEqual({"a"}, dfa.states["start"].used_symbols)
        self.assertEqual(["a"], list(dfa.states["start"].transitions))

    def test_unhashable_mealy_output_is_atomic(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("target")
        original_output_alphabet = set(mealy.stack_alphabet)

        with self.assertRaises(TransitionValidationError):
            mealy.add_transition("start", "target", "a", output=[])

        self.assertEqual(set(), mealy.alphabet)
        self.assertEqual(original_output_alphabet, mealy.stack_alphabet)
        self.assertEqual({}, mealy.states["start"].transitions)


if __name__ == "__main__":
    unittest.main()
