import unittest

from automata.automata_classes import DFA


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
        self.assertEqual("missing_transition", result.reason)
        self.assertEqual("final", result.state)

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
                self.assertEqual("accept", result.state)
                self.assertIn(("token",), dfa.output)
        self.assertEqual(1, generated_count)

        self.assertFalse(dfa.process_input("token").accepted)


if __name__ == "__main__":
    unittest.main()
