import unittest

from automata.automata_classes import MultiTapeTuring, Turing
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    InvalidSelectorError,
    StateNotFoundError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.simulation import SimulationResult
from automata.state import By


class TestMultiTapeTuring(unittest.TestCase):
    @staticmethod
    def _machine(tape_amount=2, blank_symbol="|"):
        machine = MultiTapeTuring(
            blank_symbol=blank_symbol, tape_amount=tape_amount)
        machine.add_state("start")
        return machine

    def test_constructor_and_base_dispatch_contract(self):
        machine = self._machine()

        self.assertEqual("add_transition", machine.add_transition.__name__)
        self.assertEqual([["|", "|"], ["|", "|"]], machine.tapes)
        self.assertEqual([1, 1], machine.head_positions)
        for invalid in (0, -1, True, 1.5, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TransitionValidationError):
                    MultiTapeTuring(tape_amount=invalid)
        for blank in (None, "", []):
            with self.subTest(blank=blank):
                with self.assertRaises(TransitionValidationError):
                    MultiTapeTuring(blank_symbol=blank)

    def test_states_retain_final_semantics(self):
        machine = self._machine()
        machine.add_state("accept", is_final=True)

        self.assertTrue(machine.states["accept"].is_final)

    def test_transition_vectors_are_immutable_and_caller_isolated(self):
        machine = self._machine()
        machine.add_state("accept", is_final=True)
        reads = ["a", "|"]
        writes = ["x", "A"]
        moves = ["R", "N"]
        machine.add_transition(
            "start", "accept", reads, writes, moves, x=3, y=-2)
        reads[0] = "changed"
        writes[0] = "changed"
        moves[0] = "L"
        transition = machine.states["start"].transitions[("a", "|")]

        self.assertEqual(("a", "|"), transition.tape_symbols)
        self.assertEqual(("x", "A"), transition.tape_writes)
        self.assertEqual(("R", "N"), transition.moves)
        self.assertEqual((3, -2), (transition.x, transition.y))
        with self.assertRaises(TypeError):
            transition.tape_writes[0] = "changed"

    def test_generator_vectors_are_materialized_once(self):
        class OneShot:
            def __init__(self, values):
                self.values = values
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                if self.iterations > 1:
                    raise AssertionError("vector consumed twice")
                return iter(self.values)

        machine = self._machine()
        machine.add_state("accept", is_final=True)
        reads = OneShot(["a", "|"])
        writes = OneShot(["x", "A"])
        moves = OneShot(["N", "N"])

        machine.add_transition("start", "accept", reads, writes, moves)

        self.assertEqual((1, 1, 1), (
            reads.iterations, writes.iterations, moves.iterations))
        self.assertTrue(machine.process_input("a"))

    def test_bare_strings_and_wrong_vector_lengths_are_rejected(self):
        machine = self._machine()
        machine.add_state("target")
        invalid_vectors = (
            ("a|", ["x", "y"], ["N", "N"]),
            (["a", "|"], "xy", ["N", "N"]),
            (["a", "|"], ["x", "y"], "NN"),
            (["a"], ["x", "y"], ["N", "N"]),
            (["a", "|"], ["x"], ["N", "N"]),
            (["a", "|"], ["x", "y"], ["N"]),
        )
        for vectors in invalid_vectors:
            with self.subTest(vectors=vectors):
                with self.assertRaises(TransitionValidationError):
                    machine.add_transition("start", "target", *vectors)
                self.assertEqual({}, machine.states["start"].transitions)

    def test_transition_validation_is_atomic(self):
        machine = self._machine()
        machine.add_state("target")
        start = machine.states["start"]
        alphabet = set(machine.stack_alphabet)
        invalid_calls = (
            (StateNotFoundError, lambda: machine.add_transition(
                "missing", "target", ["a", "|"], ["x", "y"], ["N", "N"])),
            (StateNotFoundError, lambda: machine.add_transition(
                "start", "missing", ["a", "|"], ["x", "y"], ["N", "N"])),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", [None, "|"], ["x", "y"], ["N", "N"])),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", [["a"], "|"], ["x", "y"], ["N", "N"])),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", ["a", "|"], ["", "y"], ["N", "N"])),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", ["a", "|"], ["x", "y"], ["X", "N"])),
            (TransitionValidationError, lambda: machine.add_transition(
                "start", "target", ["a", "|"], ["x", "y"], [[], "N"])),
        )
        coordinate_calls = tuple(
            (TransitionValidationError, lambda value=value, axis=axis:
             machine.add_transition(
                 "start", "target", ["a", "|"], ["x", "y"],
                 ["N", "N"], **{axis: value}))
            for axis in ("x", "y")
            for value in (True, float("nan"), float("inf"), float("-inf")))
        for error, call in invalid_calls + coordinate_calls:
            with self.subTest(error=error, call=call):
                with self.assertRaises(error):
                    call()
                self.assertEqual({}, start.transitions)
                self.assertEqual(set(), start.used_symbols)
                self.assertEqual(alphabet, machine.stack_alphabet)

    def test_duplicate_read_vector_is_typed_and_atomic(self):
        machine = self._machine()
        machine.add_state("target")
        machine.add_transition(
            "start", "target", ["a", "|"], ["x", "A"], ["N", "N"],
            x=1, y=2)
        existing = machine.states["start"].transitions[("a", "|")]
        alphabet = set(machine.stack_alphabet)

        with self.assertRaises(DuplicateTransitionError):
            machine.add_transition(
                "start", "target", ("a", "|"), ("z", "B"), ("L", "R"))

        self.assertIs(existing, machine.states["start"].transitions[("a", "|")])
        self.assertEqual(("x", "A"), existing.tape_writes)
        self.assertEqual((1, 2), (existing.x, existing.y))
        self.assertEqual(alphabet, machine.stack_alphabet)
        self.assertNotIn("z", machine.stack_alphabet)

    def test_input_only_populates_tape_zero_and_transition_is_simultaneous(self):
        machine = self._machine()
        machine.add_state("accept", is_final=True)
        machine.add_transition(
            "start", "accept", ["a", "|"], ["x", "A"], ["R", "N"])

        result = machine.process_input("a")

        self.assertTrue(result)
        self.assertEqual((("|", "x", "|"), ("|", "A")), result.tapes)
        self.assertEqual((2, 1), result.head_positions)
        self.assertEqual(1, result.steps)

    def test_tapes_grow_left_and_right_independently(self):
        machine = self._machine()
        machine.add_state("one")
        machine.add_state("two")
        machine.add_state("accept", is_final=True)
        machine.add_transition(
            "start", "one", ["a", "|"], ["a", "|"], ["L", "L"])
        machine.add_transition(
            "one", "two", ["|", "|"], ["L0", "L1"], ["L", "R"])
        machine.add_transition(
            "two", "accept", ["|", "|"], ["XL", "XR"], ["N", "R"])

        result = machine.process_input("a")

        self.assertTrue(result)
        self.assertEqual(
            (("XL", "L0", "a", "|"), ("L1", "XR", "|")),
            result.tapes)
        self.assertEqual((0, 2), result.head_positions)
        self.assertEqual(3, result.steps)

    def test_positive_budget_stops_before_second_synchronous_transition(self):
        machine = self._machine()
        machine.add_state("middle")
        machine.add_state("later")
        machine.add_transition(
            "start", "middle", ["a", "|"], ["x", "A"], ["R", "N"])
        machine.add_transition(
            "middle", "later", ["|", "A"], ["y", "B"], ["N", "R"])

        result = machine.process_input("a", max_iterations=1)

        self.assertFalse(result)
        self.assertEqual("max_iterations", result.halt_reason)
        self.assertEqual(1, result.steps)
        self.assertEqual((("|", "x", "|"), ("|", "A")), result.tapes)
        self.assertEqual((2, 1), result.head_positions)

    def test_id_selector_success_and_invalid_selector_atomicity(self):
        machine = MultiTapeTuring()
        machine.add_state("start", state_id=10)
        machine.add_state("accept", state_id=20, is_final=True)
        machine.add_transition(
            10, 20, ["a", "|"], ["x", "A"], ["N", "N"],
            by=By.ID)

        self.assertTrue(machine.process_input("a"))
        start = machine.states["start"]
        transitions = dict(start.transitions)
        used_symbols = set(start.used_symbols)
        alphabet = set(machine.stack_alphabet)
        with self.assertRaises(InvalidSelectorError):
            machine.add_transition(
                "start", "accept", ["b", "|"], ["y", "B"],
                ["N", "N"], by="invalid")
        self.assertEqual(transitions, start.transitions)
        self.assertEqual(used_symbols, start.used_symbols)
        self.assertEqual(alphabet, machine.stack_alphabet)

    def test_final_missing_budget_precedence(self):
        initial_final = self._machine()
        initial_final.states["start"].is_final = True
        initial_final.add_state("other")
        initial_final.add_transition(
            "start", "other", ["|", "|"], ["x", "y"], ["N", "N"])
        result = initial_final.process_input("", max_iterations=0)
        self.assertTrue(result)
        self.assertEqual("halted", result.halt_reason)
        self.assertEqual(0, result.steps)

        missing = self._machine().process_input("", max_iterations=0)
        self.assertEqual("missing_transition", missing.halt_reason)

        available = self._machine()
        available.add_state("next")
        available.add_transition(
            "start", "next", ["|", "|"], ["x", "y"], ["N", "N"])
        limited = available.process_input("", max_iterations=0)
        self.assertEqual("max_iterations", limited.halt_reason)
        self.assertEqual(0, limited.steps)

    def test_reached_final_ignores_outgoing_at_exhausted_budget(self):
        machine = self._machine()
        machine.add_state("accept", is_final=True)
        machine.add_state("bad")
        machine.add_transition(
            "start", "accept", ["a", "|"], ["x", "A"], ["N", "N"])
        machine.add_transition(
            "accept", "bad", ["x", "A"], ["bad", "bad"], ["N", "N"])

        result = machine.process_input("a", max_iterations=1)

        self.assertTrue(result)
        self.assertEqual("accept", result.final_states[0])
        self.assertEqual("halted", result.halt_reason)
        self.assertEqual((("|", "x", "|"), ("|", "A")), result.tapes)
        self.assertEqual(1, result.steps)

    def test_max_iterations_validation(self):
        machine = self._machine()
        for invalid in (-1, True, 1.5, "1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TransitionValidationError):
                    machine.process_input("", max_iterations=invalid)

    def test_token_normalization_and_multicharacter_blank(self):
        for token_input in (
                ["token"], ("token",),
                (token for token in ["token"])):
            with self.subTest(token_input=token_input):
                machine = self._machine(blank_symbol="BLANK")
                machine.add_state("accept", is_final=True)
                machine.add_transition(
                    "start", "accept", ["token", "BLANK"],
                    ["written", "aux"], ["N", "N"])
                result = machine.process_input(token_input)
                self.assertTrue(result)
                self.assertEqual(
                    (("BLANK", "written", "BLANK"),
                     ("BLANK", "aux")), result.tapes)

        empty = self._machine(blank_symbol="BLANK").process_input("")
        self.assertEqual(
            (("BLANK", "BLANK"), ("BLANK", "BLANK")), empty.tapes)

    def test_string_input_tokenizes_characters(self):
        machine = self._machine()
        machine.add_state("middle")
        machine.add_state("accept", is_final=True)
        machine.add_transition(
            "start", "middle", ["a", "|"], ["a", "|"], ["R", "N"])
        machine.add_transition(
            "middle", "accept", ["b", "|"], ["b", "|"], ["N", "N"])

        self.assertTrue(machine.process_input("ab"))

    def test_results_are_fresh_immutable_and_return_steps_is_ignored(self):
        machine = self._machine()
        first = machine.process_input("", return_steps=False)
        second = machine.process_input("", return_steps=True)

        self.assertIsInstance(first, SimulationResult)
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertIs(second, machine.last_result)
        self.assertEqual(second.tapes, machine.simulation_result["tapes"])
        self.assertEqual(
            second.head_positions, machine.simulation_result["head_positions"])
        with self.assertRaises(TypeError):
            second.tapes[0][0] = "changed"

    def test_failed_runtime_validation_resets_and_preserves_publication(self):
        machine = self._machine()
        prior = machine.process_input("")
        prior_output = dict(machine.output)
        prior_mirror = dict(machine.simulation_result)
        machine.tapes = [["changed"], ["changed"]]
        machine.head_positions = [0, 0]

        for value, kwargs, error in (
                ([[]], {}, InputValidationError),
                ([""], {}, InputValidationError),
                ([None], {}, InputValidationError),
                ("", {"max_iterations": False}, TransitionValidationError)):
            with self.subTest(value=value, kwargs=kwargs):
                with self.assertRaises(error):
                    machine.process_input(value, **kwargs)
                self.assertIs(prior, machine.last_result)
                self.assertEqual(prior_output, machine.output)
                self.assertEqual(prior_mirror, machine.simulation_result)
                self.assertIs(machine.initial_state, machine.current_state)
                self.assertEqual([["|", "|"], ["|", "|"]], machine.tapes)
                self.assertEqual([1, 1], machine.head_positions)

    def test_one_tape_parity_with_single_tape_machine(self):
        single = Turing()
        single.add_state("start")
        single.add_state("accept", is_final=True)
        single.add_transition("start", "accept", "a", "x", "R")
        multi = self._machine(tape_amount=1)
        multi.add_state("accept", is_final=True)
        multi.add_transition("start", "accept", ["a"], ["x"], ["R"])

        single_result = single.process_input("a")
        multi_result = multi.process_input("a")

        self.assertEqual(single_result.accepted, multi_result.accepted)
        self.assertEqual(single_result.final_states[0], multi_result.final_states[0])
        self.assertEqual(single_result.tapes, multi_result.tapes)
        self.assertEqual(single_result.head_positions, multi_result.head_positions)
        self.assertEqual(single_result.steps, multi_result.steps)
        self.assertEqual(single_result.halt_reason, multi_result.halt_reason)

    def test_auto_complete_remains_unsupported(self):
        machine = self._machine()

        with self.assertRaises(UnsupportedOperationError):
            machine.auto_complete()


if __name__ == "__main__":
    unittest.main()
