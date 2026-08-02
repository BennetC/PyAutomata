import unittest

from automata.automata_classes import MEALY, MOORE


class TestTransducerSimulationIsolation(unittest.TestCase):
    def test_repeated_moore_input_starts_from_initial_state(self):
        moore = MOORE()
        moore.add_state("start", output="before")
        moore.add_state("target", output="after")
        moore.add_transition("start", "target", "a")

        expected = ("target", "after")
        self.assertEqual(expected, moore.process_input("a"))
        self.assertEqual(expected, moore.process_input("a"))

    def test_repeated_mealy_input_starts_from_initial_state(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("target")
        mealy.add_transition("start", "target", "a", output="result")

        self.assertEqual("target", mealy.process_input("a"))
        first_record = mealy.output["a"]
        self.assertEqual("target", mealy.process_input("a"))
        self.assertIsNot(first_record, mealy.output["a"])
        self.assertEqual(
            {"output": ["result"], "state": "target"}, first_record)
        self.assertEqual(first_record, mealy.output["a"])

    def test_successful_mealy_preserves_ordered_output_history(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("middle")
        mealy.add_state("target")
        mealy.add_transition("start", "middle", "a", output="first")
        mealy.add_transition("middle", "target", "b", output="second")

        self.assertEqual("target", mealy.process_input("ab"))
        self.assertEqual(
            {"output": ["first", "second"], "state": "target"},
            mealy.output["ab"])

    def test_missing_partial_mealy_transition_rejects_cleanly(self):
        mealy = MEALY(allow_partial=True)
        mealy.add_state("start")
        mealy.add_state("target")
        mealy.add_transition("start", "target", "a", output="result")
        mealy.add_transition("target", "target", "b", output="other")

        self.assertFalse(mealy.process_input("b"))
        self.assertIs(mealy.initial_state, mealy.current_state)
        self.assertEqual([], mealy.output["b"]["output"])
        self.assertEqual("target", mealy.process_input("a"))


if __name__ == "__main__":
    unittest.main()
