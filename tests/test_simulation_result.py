import unittest
from dataclasses import FrozenInstanceError

from automata.automata_classes import DFA
from automata.simulation import AcceptanceMode, SimulationResult


class TestSimulationResult(unittest.TestCase):
    def test_schema_is_frozen_slotted_and_boolean(self):
        result = SimulationResult(
            accepted=True,
            state="done",
            states=["b", "a"],
            output=[["nested"]],
            stacks=[["|"]],
            tapes=[["a"]],
            head_positions=[1],
            steps=2,
        )

        self.assertTrue(result)
        self.assertFalse(hasattr(result, "__dict__"))
        self.assertEqual(("b", "a"), result.states)
        self.assertEqual((("nested",),), result.output)
        self.assertEqual((("|",),), result.stacks)
        self.assertEqual("halted", result.reason)
        with self.assertRaises(FrozenInstanceError):
            result.accepted = False

    def test_acceptance_mode_values_are_stable(self):
        self.assertEqual("final_state", AcceptanceMode.FINAL_STATE.value)
        self.assertEqual("empty_stack", AcceptanceMode.EMPTY_STACK.value)
        self.assertEqual(
            "final_state_and_empty_stack",
            AcceptanceMode.FINAL_STATE_AND_EMPTY_STACK.value)

    def test_each_run_publishes_the_exact_fresh_result(self):
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)
        dfa.add_transition("start", "accept", "a")

        first = dfa.process_input("a")
        first_mirror = dfa.simulation_result
        second = dfa.process_input("a")

        self.assertIsInstance(first, SimulationResult)
        self.assertIsNot(first, second)
        self.assertIs(second, dfa.last_result)
        self.assertIsInstance(dfa.simulation_result, dict)
        self.assertIsNot(first_mirror, dfa.simulation_result)
        self.assertIsNot(second, dfa.simulation_result)
        self.assertEqual(second.accepted, dfa.simulation_result["accepted"])
        self.assertEqual(second.state, dfa.simulation_result["state"])
        self.assertEqual(second.output, dfa.simulation_result["output"])
        self.assertEqual(second.reason, dfa.simulation_result["reason"])
        self.assertTrue(second)
        self.assertEqual("accept", second.state)
        self.assertEqual(1, second.steps)
        self.assertEqual("halted", second.reason)


if __name__ == "__main__":
    unittest.main()
