import unittest

from automata.automata_classes import DPDA


class TestDPDAStackIsolation(unittest.TestCase):
    @staticmethod
    def _single_symbol_dpda(initial_stack=None):
        dpda = DPDA(initial_stack=initial_stack)
        dpda.add_state("start")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "accept", "a", "|", [])
        return dpda

    def test_repeated_acceptance_does_not_consume_initial_stack(self):
        dpda = self._single_symbol_dpda()

        self.assertTrue(dpda.process_input("a"))
        self.assertTrue(dpda.process_input("a"))
        self.assertEqual(["|"], dpda.initial_stack)

    def test_working_stack_isolated_from_current_configuration(self):
        caller_stack = ["|"]
        dpda = self._single_symbol_dpda(caller_stack)

        self.assertIsNot(dpda.stack, dpda.initial_stack)
        self.assertTrue(dpda.process_input("a"))
        self.assertEqual(["|"], caller_stack)
        dpda.initial_stack = ["|", "X"]
        dpda.add_transition("start", "accept", "a", "X", [])

        self.assertTrue(dpda.process_input("a"))
        self.assertEqual(["|", "X"], dpda.initial_stack)
        self.assertEqual(["|"], caller_stack)
        self.assertIsNot(dpda.stack, dpda.initial_stack)

    def test_rejecting_run_cannot_affect_later_success(self):
        dpda = self._single_symbol_dpda()

        self.assertFalse(dpda.process_input("ab"))
        self.assertTrue(dpda.process_input("a"))
        self.assertEqual(["|"], dpda.initial_stack)


if __name__ == "__main__":
    unittest.main()
