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

        self.assertFalse(dfa.process_input("aa"))


if __name__ == "__main__":
    unittest.main()
