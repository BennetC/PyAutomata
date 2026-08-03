import unittest

from automata.automata_classes import DFA, MEALY
from automata.errors import (
    AutomataError,
    AutomataValidationError,
    DuplicateStateError,
    InvalidSelectorError,
    InvalidStateError,
    StateNotFoundError,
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
                InvalidSelectorError, InvalidStateError, StateNotFoundError):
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


if __name__ == "__main__":
    unittest.main()
