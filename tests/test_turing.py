import unittest

from automata.automata_classes import Turing
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    StateNotFoundError,
    TransitionValidationError,
)
from automata.simulation import SimulationResult
from automata.transition import MappingType


class TestTuringResultContract(unittest.TestCase):
    @staticmethod
    def _machine(initial_final=False, blank_symbol="|"):
        machine = Turing(blank_symbol=blank_symbol)
        machine.add_state("start", is_final=initial_final)
        return machine

    def test_initial_final_halts_before_lookup_and_zero_budget(self):
        machine = self._machine(initial_final=True)
        machine.add_state("other")
        machine.add_transition("start", "other", "|", "x", "N")

        result = machine.process_input("", max_iterations=0)

        self.assertTrue(result)
        self.assertEqual("start", result.final_states[0])
        self.assertEqual((("|", "|"),), result.tapes)
        self.assertEqual((1,), result.head_positions)
        self.assertEqual(0, result.steps)
        self.assertEqual("halted", result.halt_reason)

    def test_nonfinal_missing_transition_rejects_at_zero_steps(self):
        result = self._machine().process_input("", max_iterations=0)

        self.assertFalse(result)
        self.assertEqual("missing_transition", result.halt_reason)
        self.assertEqual(0, result.steps)

    def test_zero_and_one_iteration_limits_are_exact(self):
        machine = self._machine()
        machine.add_state("next")
        machine.add_transition("start", "next", "a", "x", "N")
        machine.add_transition("next", "next", "x", "y", "N")

        zero = machine.process_input("a", max_iterations=0)
        one = machine.process_input("a", max_iterations=1)

        self.assertEqual("max_iterations", zero.halt_reason)
        self.assertEqual((("|", "a", "|"),), zero.tapes)
        self.assertEqual(0, zero.steps)
        self.assertEqual("max_iterations", one.halt_reason)
        self.assertEqual((("|", "x", "|"),), one.tapes)
        self.assertEqual(1, one.steps)

    def test_final_target_accepts_after_exactly_one_transition(self):
        machine = self._machine()
        machine.add_state("accept", is_final=True)
        machine.add_state("should_not_run")
        machine.add_transition("start", "accept", "a", "x", "R")
        machine.add_transition(
            "accept", "should_not_run", "|", "changed", "N")

        result = machine.process_input("a", max_iterations=1)

        self.assertTrue(result)
        self.assertEqual(1, result.steps)
        self.assertEqual("halted", result.halt_reason)
        self.assertEqual((("|", "x", "|"),), result.tapes)
        self.assertEqual((2,), result.head_positions)
        self.assertEqual("accept", result.final_states[0])

    def test_tape_grows_on_both_sides(self):
        machine = self._machine()
        machine.add_state("left")
        machine.add_state("far_left")
        machine.add_state("right")
        machine.add_state("accept", is_final=True)
        machine.add_transition("start", "left", "a", "a", "L")
        machine.add_transition("left", "far_left", "|", "L", "L")
        machine.add_transition("far_left", "right", "|", "X", "R")
        machine.add_transition("right", "right", "X", "X", "R")
        machine.add_transition("right", "right", "L", "L", "R")
        machine.add_transition("right", "right", "a", "a", "R")
        machine.add_transition("right", "accept", "|", "R", "R")

        result = machine.process_input("a")

        self.assertTrue(result)
        self.assertEqual((("X", "L", "a", "R", "|"),), result.tapes)
        self.assertEqual((4,), result.head_positions)

    def test_multicharacter_blank_is_one_cell_and_tokens_normalize(self):
        machine = self._machine(blank_symbol="BLANK")
        machine.add_state("accept", is_final=True)
        machine.add_transition("start", "accept", "token", "written", "N")

        result = machine.process_input(["token"])

        self.assertTrue(result)
        self.assertEqual((("BLANK", "written", "BLANK"),), result.tapes)

        empty = self._machine(blank_symbol="BLANK").process_input("")
        self.assertEqual((("BLANK", "BLANK"),), empty.tapes)

    def test_string_characters_and_multicharacter_token_iterables_match(self):
        characters = self._machine()
        characters.add_state("middle")
        characters.add_state("accept", is_final=True)
        characters.add_transition("start", "middle", "a", "a", "R")
        characters.add_transition("middle", "accept", "b", "b", "N")
        self.assertTrue(characters.process_input("ab"))

        for token_input in (
                ["left", "right"],
                ("left", "right"),
                (token for token in ("left", "right"))):
            with self.subTest(token_input=token_input):
                tokens = self._machine()
                tokens.add_state("middle")
                tokens.add_state("accept", is_final=True)
                tokens.add_transition(
                    "start", "middle", "left", "left", "R")
                tokens.add_transition(
                    "middle", "accept", "right", "right", "N")
                result = tokens.process_input(token_input)
                self.assertTrue(result)
                self.assertEqual(
                    (("|", "left", "right", "|"),), result.tapes)

    def test_fresh_immutable_results_and_return_steps_shape_is_unchanged(self):
        machine = self._machine()

        first = machine.process_input("", return_steps=False)
        second = machine.process_input("", return_steps=True)

        self.assertIsInstance(first, SimulationResult)
        self.assertIsInstance(second, SimulationResult)
        self.assertIsNot(first, second)
        self.assertIs(second, machine.last_result)
        self.assertEqual(first, second)
        with self.assertRaises(TypeError):
            second.tapes[0][0] = "changed"

    def test_blank_read_write_move_and_limit_validation(self):
        for blank in (None, "", []):
            with self.subTest(blank=blank):
                with self.assertRaises(TransitionValidationError):
                    Turing(blank_symbol=blank)

        machine = self._machine()
        machine.add_state("target")
        for move in ("", "X", "l"):
            with self.subTest(move=move):
                with self.assertRaises(TransitionValidationError):
                    machine.add_transition(
                        "start", "target", "a", "b", move)
        for token_args in (
                (None, "b"), ("", "b"), ([], "b"),
                ("a", None), ("a", ""), ("a", [])):
            with self.subTest(token_args=token_args):
                with self.assertRaises(TransitionValidationError):
                    machine.add_transition(
                        "start", "target", *token_args, "N")
        for limit in (-1, True, 1.5, "1"):
            with self.subTest(limit=limit):
                with self.assertRaises(TransitionValidationError):
                    machine.process_input("", max_iterations=limit)

    def test_batch_validation_duplicates_and_coordinates_are_atomic(self):
        machine = self._machine()
        machine.add_state("target")
        machine.add_transition(
            "start", "target", "a", "x", "N",
            x=4, y=-2)
        start = machine.states["start"]
        existing = start.transitions["a"]

        invalid_calls = (
            (StateNotFoundError, lambda: machine.add_transition(
                "missing", "target", "b", "y", "N")),
            (StateNotFoundError, lambda: machine.add_transition(
                "start", "missing", "b", "y", "N")),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", "b", "y", "X")),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", ["b", "c"], ["y"], "N")),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", ["b", ""], ["y", "z"], "N")),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", "b", "y", "N",
                mapping_type="invalid")),
            (DuplicateTransitionError, lambda: machine.add_transition(
                "start", "target", "a", "z", "N")),
        )
        coordinate_calls = tuple(
            (TransitionValidationError, lambda value=value, axis=axis:
             machine.add_transition(
                 "start", "target", "b", "y", "N",
                 **{axis: value}))
            for axis in ("x", "y")
            for value in (True, float("nan"), float("inf"), float("-inf")))
        for error_type, call in invalid_calls + coordinate_calls:
            with self.subTest(error_type=error_type, call=call):
                transitions_before = dict(start.transitions)
                used_before = set(start.used_symbols)
                alphabet_before = set(machine.stack_alphabet)
                with self.assertRaises(error_type):
                    call()
                self.assertEqual(transitions_before, start.transitions)
                self.assertEqual(used_before, start.used_symbols)
                self.assertEqual(alphabet_before, machine.stack_alphabet)
                self.assertIs(existing, start.transitions["a"])
                self.assertEqual(
                    ("x", 4, -2),
                    (existing.tape_write, existing.x, existing.y))
                self.assertNotIn("z", machine.stack_alphabet)

    def test_all_to_all_duplicate_reads_is_atomic(self):
        machine = self._machine()
        machine.add_state("target")

        with self.assertRaises(DuplicateTransitionError):
            machine.add_transition(
                "start", "target", ["a"], ["x", "y"], "N",
                mapping_type=MappingType.ALL_TO_ALL)

        self.assertEqual({}, machine.states["start"].transitions)

    def test_loop_helpers_preserve_symbols_and_moves(self):
        machine = self._machine()
        machine.loop("start", "a", "N")
        machine.loop_left("start", "b")
        machine.loop_right("start", "c")

        self.assertEqual("N", machine.states["start"].transitions["a"].move)
        self.assertEqual("L", machine.states["start"].transitions["b"].move)
        self.assertEqual("R", machine.states["start"].transitions["c"].move)
        self.assertEqual("b", machine.states["start"].transitions["b"].tape_write)

    def test_failed_runtime_validation_resets_and_preserves_publication(self):
        machine = self._machine()
        prior = machine.process_input("")
        prior_output = dict(machine.output)
        machine.tape = ["changed"]
        machine.head_position = 0

        for input_value, keyword, error_type in (
                ([[]], {}, InputValidationError),
                ([""], {}, InputValidationError),
                ([None], {}, InputValidationError),
                ("", {"max_iterations": False}, TransitionValidationError),
        ):
            with self.subTest(input_value=input_value, keyword=keyword):
                with self.assertRaises(error_type):
                    machine.process_input(input_value, **keyword)
                self.assertIs(prior, machine.last_result)
                self.assertIs(machine.initial_state, machine.current_state)
                self.assertEqual(["|", "|"], machine.tape)
                self.assertEqual(1, machine.head_position)
                self.assertEqual(prior_output, machine.output)


if __name__ == "__main__":
    unittest.main()
