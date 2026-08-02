import unittest

from automata.automata_classes import Turing


class TestTuringResultContract(unittest.TestCase):
    @staticmethod
    def _machine(initial_final=False):
        machine = Turing()
        machine.add_state("start", is_final=initial_final)
        return machine

    def test_initial_accept_and_reject_report_zero_steps(self):
        accepting = self._machine(initial_final=True)
        rejecting = self._machine()

        accepted, accepted_tape, accepted_steps = accepting.process_input(
            "", max_iterations=0, return_steps=True)
        rejected, rejected_tape, rejected_steps = rejecting.process_input(
            "", max_iterations=0, return_steps=True)

        self.assertEqual((True, ["|", "|"], 0),
                         (accepted, accepted_tape, accepted_steps))
        self.assertEqual((False, ["|", "|"], 0),
                         (rejected, rejected_tape, rejected_steps))

    def test_rejection_after_transition_reports_executed_count(self):
        machine = self._machine()
        machine.add_state("dead")
        machine.add_transition("start", "dead", "a", "x", "R")

        accepted, tape, steps = machine.process_input("a", return_steps=True)

        self.assertFalse(accepted)
        self.assertEqual(["|", "x", "|"], tape)
        self.assertEqual(1, steps)

    def test_zero_iteration_limit_executes_no_available_transition(self):
        machine = self._machine()
        machine.add_state("next")
        machine.add_transition("start", "next", "a", "x", "N")
        machine.add_transition("next", "next", "x", "y", "N")

        without_steps = machine.process_input("a", max_iterations=0)
        with_steps = machine.process_input(
            "a", max_iterations=0, return_steps=True)

        self.assertEqual(2, len(without_steps))
        self.assertEqual((False, ["|", "a", "|"], 0), with_steps)

    def test_one_iteration_limit_executes_exactly_one_transition(self):
        machine = self._machine()
        machine.add_state("next")
        machine.add_transition("start", "next", "a", "x", "N")
        machine.add_transition("next", "next", "x", "y", "N")

        result = machine.process_input(
            "a", max_iterations=1, return_steps=True)

        self.assertEqual((False, ["|", "x", "|"], 1), result)

    def test_normal_result_supports_exact_two_value_unpacking(self):
        machine = self._machine()

        accepted, tape = machine.process_input("")

        self.assertFalse(accepted)
        self.assertEqual(["|", "|"], tape)


if __name__ == "__main__":
    unittest.main()
