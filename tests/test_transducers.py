import unittest

from automata.automata_classes import MEALY, MOORE


class TestTransducerSimulationIsolation(unittest.TestCase):
    def test_repeated_moore_input_starts_from_initial_state(self):
        moore = MOORE()
        moore.add_state("start", output="before")
        moore.add_state("target", output="after")
        moore.add_transition("start", "target", "a")

        first = moore.process_input("a")
        second = moore.process_input("a")

        self.assertTrue(first.accepted)
        self.assertEqual("target", first.final_states[0])
        self.assertEqual(("before", "after"), first.output)
        self.assertEqual(first, second)
        self.assertIsNot(first, second)

    def test_repeated_mealy_input_starts_from_initial_state(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("target")
        mealy.add_transition("start", "target", "a", output="result")

        first = mealy.process_input("a")
        self.assertEqual("target", first.final_states[0])
        first_record = mealy.output["a"]
        second = mealy.process_input("a")
        self.assertEqual("target", second.final_states[0])
        self.assertEqual(("result",), second.output)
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

        result = mealy.process_input("ab")
        self.assertTrue(result.accepted)
        self.assertEqual("target", result.final_states[0])
        self.assertEqual(("first", "second"), result.output)
        self.assertEqual(
            {"output": ["first", "second"], "state": "target"},
            mealy.output["ab"])

    def test_missing_partial_mealy_transition_rejects_cleanly(self):
        mealy = MEALY(allow_partial=True)
        mealy.add_state("start")
        mealy.add_state("target")
        mealy.add_transition("start", "target", "a", output="result")
        mealy.add_transition("target", "target", "b", output="other")

        rejected = mealy.process_input("b")
        self.assertFalse(rejected.accepted)
        self.assertIs(mealy.initial_state, mealy.current_state)
        self.assertEqual([], mealy.output["b"]["output"])
        self.assertEqual(("target",), mealy.process_input("a").final_states)

    def test_moore_trace_includes_initial_and_all_falsy_outputs(self):
        moore = MOORE()
        moore.add_state("initial", output="start")
        moore.add_state("none", output=None)
        moore.add_state("zero", output=0)
        moore.add_state("false", output=False)
        moore.add_state("empty", output="")
        moore.add_transition("initial", "none", "a")
        moore.add_transition("none", "zero", "b")
        moore.add_transition("zero", "false", "c")
        moore.add_transition("false", "empty", "d")

        result = moore.process_input("abcd")

        self.assertTrue(result.accepted)
        self.assertEqual(("start", None, 0, False, ""), result.output)

    def test_mealy_records_one_output_per_executed_transition(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("middle")
        mealy.add_state("target")
        mealy.add_transition("start", "middle", "a", output=0)
        mealy.add_transition("middle", "target", "b", output="")

        result = mealy.process_input("ab")

        self.assertTrue(result.accepted)
        self.assertEqual((0, ""), result.output)

    def test_transducers_accept_multicharacter_token_iterables(self):
        for machine in (MOORE(), MEALY()):
            with self.subTest(machine=machine.type):
                if machine.type == "MOORE":
                    machine.add_state("start", output="before")
                    machine.add_state("target", output="after")
                    expected_output = ("before", "after")
                else:
                    machine.add_state("start")
                    machine.add_state("target")
                    expected_output = ("emitted",)
                machine.add_transition(
                    "start", "target", "token", output="emitted")

                result = machine.process_input(iter(["token"]))

                self.assertTrue(result.accepted)
                self.assertEqual("target", result.final_states[0])
                self.assertEqual(expected_output, result.output)
                self.assertIn(("token",), machine.output)


if __name__ == "__main__":
    unittest.main()
