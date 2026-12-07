import unittest

from automata.automata_classes import (
    DFA,
    DPDA,
    MEALY,
    MOORE,
    MultiStackPDA,
    MultiTapeTuring,
    NFA,
    NPDA,
    Turing,
)
from automata.errors import UnsupportedOperationError


class TestDFAValidation(unittest.TestCase):
    @staticmethod
    def _incomplete_dfa(allow_partial=False):
        dfa = DFA(allow_partial=allow_partial)
        dfa.add_state("start")
        dfa.add_state("final", is_final=True)
        dfa.add_transition("start", "final", "a")
        return dfa

    def test_partial_dfa_allows_missing_transitions(self):
        dfa = self._incomplete_dfa(allow_partial=True)

        self.assertTrue(dfa.check_automaton())

    def test_strict_dfa_reports_missing_state_and_symbol(self):
        dfa = self._incomplete_dfa()

        with self.assertRaisesRegex(
                ValueError, r"Automaton is incomplete:\nState final: a"):
            dfa.check_automaton()

    def test_complete_strict_dfa_validates(self):
        dfa = self._incomplete_dfa()
        dfa.add_transition("final", "final", "a")

        self.assertTrue(dfa.check_automaton())

    def test_partial_dfa_rejects_undefined_runtime_transition(self):
        dfa = self._incomplete_dfa(allow_partial=True)

        result = dfa.process_input("aa")

        self.assertFalse(result.accepted)
        self.assertEqual("missing_transition", result.halt_reason)
        self.assertEqual("final", result.final_states[0])

    def test_repeated_input_starts_from_configured_initial_state(self):
        dfa = DFA()
        dfa.add_state("unused")
        dfa.add_state("start")
        dfa.add_state("final", is_final=True)
        dfa.set_initial_state("start")
        dfa.add_transition("start", "final", "a")

        first = dfa.process_input("a")
        second = dfa.process_input("a")

        self.assertTrue(first.accepted)
        self.assertTrue(second.accepted)
        self.assertIsNot(first, second)

    def test_invalid_input_does_not_poison_next_run(self):
        dfa = self._incomplete_dfa(allow_partial=True)

        rejected = dfa.process_input("ab")
        accepted = dfa.process_input("a")

        self.assertFalse(rejected.accepted)
        self.assertTrue(accepted.accepted)

    def test_token_iterables_preserve_multicharacter_symbols(self):
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)
        dfa.add_transition("start", "accept", "token")

        generated_count = 0

        def tokens():
            nonlocal generated_count
            generated_count += 1
            yield "token"

        for simulation_input in (["token"], ("token",), tokens()):
            with self.subTest(input_type=type(simulation_input).__name__):
                result = dfa.process_input(simulation_input)
                self.assertTrue(result.accepted)
                self.assertEqual("accept", result.final_states[0])
                self.assertIn(("token",), dfa.output)
        self.assertEqual(1, generated_count)

        self.assertFalse(dfa.process_input("token").accepted)

    def test_auto_complete_adds_collision_safe_trap_and_missing_edges(self):
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)
        dfa.add_state("__trap__")
        dfa.add_transition("start", "accept", "a", x=7, y=8)
        original_transition = dfa.states["start"].transitions["a"]

        completed = dfa.auto_complete()

        self.assertIs(dfa, completed)
        self.assertIn("__trap__1", dfa.states)
        trap = dfa.states["__trap__1"]
        self.assertFalse(trap.is_final)
        self.assertIs(original_transition,
                      dfa.states["start"].transitions["a"])
        self.assertEqual((7, 8),
                         (original_transition.x, original_transition.y))
        for state in dfa.states.values():
            self.assertEqual({"a"}, state.used_symbols)
            self.assertIn("a", state.transitions)
        self.assertIs(trap, trap.transitions["a"].target)
        self.assertTrue(dfa.check_automaton())
        self.assertTrue(dfa.process_input("a").accepted)

    def test_auto_complete_is_idempotent(self):
        dfa = self._incomplete_dfa()

        dfa.auto_complete()
        states = tuple(dfa.states)
        transitions = {
            name: dict(state.transitions) for name, state in dfa.states.items()
        }
        dfa.auto_complete()

        self.assertEqual(states, tuple(dfa.states))
        for name, expected in transitions.items():
            self.assertEqual(expected, dfa.states[name].transitions)

    def test_complete_and_empty_alphabet_dfas_gain_no_trap(self):
        complete = self._incomplete_dfa()
        complete.add_transition("final", "final", "a")
        empty_alphabet = DFA()
        empty_alphabet.add_state("start")

        self.assertIs(complete, complete.auto_complete())
        self.assertIs(empty_alphabet, empty_alphabet.auto_complete())
        self.assertEqual(["start", "final"], list(complete.states))
        self.assertEqual(["start"], list(empty_alphabet.states))

    def test_strict_and_partial_validation_survive_completion(self):
        strict = self._incomplete_dfa()
        partial = self._incomplete_dfa(allow_partial=True)

        with self.assertRaises(ValueError):
            strict.check_automaton()
        self.assertTrue(partial.check_automaton())

        strict.auto_complete()
        partial.auto_complete()

        self.assertTrue(strict.check_automaton())
        self.assertTrue(partial.check_automaton())
        self.assertFalse(strict.allow_partial)
        self.assertTrue(partial.allow_partial)

    def test_auto_complete_rejects_unsupported_machine_types(self):
        for machine in (
                NFA(), MOORE(), MEALY(), DPDA(), NPDA(), Turing(),
                MultiStackPDA(), MultiTapeTuring()):
            with self.subTest(machine=machine.type):
                with self.assertRaises(UnsupportedOperationError):
                    machine.auto_complete()
                self.assertEqual({}, machine.states)


if __name__ == "__main__":
    unittest.main()
