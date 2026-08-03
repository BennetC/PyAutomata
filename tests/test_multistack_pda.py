import unittest
from collections.abc import Mapping
from types import MappingProxyType

from automata.automata_classes import MultiStackPDA
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.simulation import AcceptanceMode, SimulationResult


class TestDeterministicMultiStackPDA(unittest.TestCase):
    @staticmethod
    def _machine(**kwargs):
        machine = MultiStackPDA(**kwargs)
        machine.add_state("start")
        machine.add_state("accept", is_final=True)
        return machine

    def test_constructor_validates_count_and_deep_copies_stacks(self):
        caller = [["A"], ["B"]]
        machine = MultiStackPDA(
            2, initial_stacks=caller, bottom_markers=["A", "B"])
        caller[0].append("changed")

        self.assertEqual([["A"], ["B"]], machine.initial_stacks)
        self.assertEqual(["A", "B"], machine.bottom_markers)
        self.assertEqual({"A", "B"}, machine.stack_alphabet)
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TransitionValidationError):
                    MultiStackPDA(invalid)
        with self.assertRaises(TransitionValidationError):
            MultiStackPDA(2, initial_stacks=[["|"]])

    def test_public_dispatch_and_final_state_semantics_are_preserved(self):
        machine = self._machine()

        self.assertEqual("add_transition", machine.add_transition.__name__)
        self.assertTrue(machine.states["accept"].is_final)

    def test_operations_are_simultaneous_top_first_and_unspecified_unchanged(self):
        machine = self._machine()
        push = ["X", "Y"]
        machine.add_transition(
            "start", "accept", "a",
            {"stack_0": ("|", push), 1: (None, ["Z"])},
            x=3, y=-4)
        push.append("changed")

        result = machine.process_input("a")
        transition = machine.states["start"].transitions["a"][0]

        self.assertTrue(result)
        self.assertEqual((("Y", "X"), ("|", "Z")), result.stacks)
        self.assertEqual((3, -4), (transition.x, transition.y))
        self.assertEqual(("X", "Y"), transition.stack_operations[0][1])
        with self.assertRaises(TypeError):
            transition.stack_operations[0] = (None, ())
        with self.assertRaises(TypeError):
            transition.stack_operations[0][1][0] = "changed"
        self.assertNotIn("changed", machine.stack_alphabet)

    def test_unspecified_stack_remains_unchanged(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "a", {0: ("|", [])})

        result = machine.process_input("a")

        self.assertEqual(((), ("|",)), result.stacks)

    def test_all_acceptance_modes_and_legacy_mapping(self):
        machine = MultiStackPDA(2, initial_stacks=[[], []])
        machine.add_state("start")

        self.assertFalse(machine.process_input(""))
        self.assertTrue(machine.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))
        self.assertFalse(machine.process_input(
            "", acceptance_mode=AcceptanceMode.FINAL_STATE_AND_EMPTY_STACK))

        legacy = MultiStackPDA(require_empty_stack=True)
        legacy.add_state("final", is_final=True)
        self.assertTrue(legacy.process_input(""))
        self.assertTrue(legacy.process_input("", require_empty_stack=False))

        explicit = MultiStackPDA(
            acceptance_mode=AcceptanceMode.EMPTY_STACK)
        explicit.add_state("start")
        self.assertTrue(explicit.process_input("", require_empty_stack=False))

    def test_all_stacks_must_be_logically_empty(self):
        machine = MultiStackPDA(
            2, initial_stacks=[["A"], ["B", "X"]],
            bottom_markers=["A", "B"],
            acceptance_mode=AcceptanceMode.EMPTY_STACK)
        machine.add_state("start")

        self.assertFalse(machine.process_input(""))

        singleton = MultiStackPDA(
            2, initial_stacks=[["A"], ["X"]],
            bottom_markers=["A", "B"],
            acceptance_mode=AcceptanceMode.EMPTY_STACK)
        singleton.add_state("start")
        self.assertFalse(singleton.process_input(""))

    def test_mapping_variants_tuple_pushes_and_canonical_order(self):
        class OperationMapping(Mapping):
            def __init__(self, data):
                self.data = data

            def __getitem__(self, key):
                return self.data[key]

            def __iter__(self):
                return iter(self.data)

            def __len__(self):
                return len(self.data)

        for operations in (
                MappingProxyType({"stack_1": (None, ("B",)), 0: (None, ("A",))}),
                OperationMapping({"stack_1": (None, ("B",)), 0: (None, ("A",))})):
            with self.subTest(operations=operations):
                machine = self._machine()
                machine.add_transition("start", "accept", "a", operations)
                transition = machine.states["start"].transitions["a"][0]
                self.assertEqual([0, 1], list(transition.stack_operations))
                self.assertEqual(("A",), transition.stack_operations[0][1])
                self.assertTrue(machine.process_input("a"))

    def test_disjoint_guard_vectors_allow_same_consuming_symbol(self):
        machine = self._machine()
        machine.add_state("other")
        machine.add_transition(
            "start", "accept", "a", {0: ("|", [])})
        machine.add_transition(
            "start", "other", "a", {0: ("X", [])})

        self.assertTrue(machine.process_input("a"))
        self.assertEqual(2, len(machine.states["start"].transitions["a"]))

    def test_wildcard_and_overlapping_vectors_conflict_atomically(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "a", {0: ("|", [])})
        before = list(machine.states["start"].transitions["a"])

        with self.assertRaises(DuplicateTransitionError):
            machine.add_transition(
                "start", "accept", "a", {1: ("|", [])})

        self.assertEqual(before, machine.states["start"].transitions["a"])

    def test_epsilon_conflicts_are_symmetric_and_disjoint_vectors_coexist(self):
        for epsilon_first in (True, False):
            with self.subTest(epsilon_first=epsilon_first):
                machine = self._machine()
                first = "" if epsilon_first else "a"
                second = "a" if epsilon_first else ""
                machine.add_transition(
                    "start", "accept", first, {0: ("|", [])})
                with self.assertRaises(DuplicateTransitionError):
                    machine.add_transition(
                        "start", "accept", second, {1: ("|", [])})

        disjoint = self._machine()
        disjoint.add_transition(
            "start", "accept", "", {0: ("X", [])})
        disjoint.add_transition(
            "start", "accept", "a", {0: ("|", [])})
        self.assertTrue(disjoint.process_input("a"))

        epsilon_overlap = self._machine()
        epsilon_overlap.add_transition(
            "start", "accept", "", {0: ("|", [])})
        with self.assertRaises(DuplicateTransitionError):
            epsilon_overlap.add_transition(
                "start", "accept", "", {1: ("|", [])})

    def test_multidimensional_guard_overlap_matrix(self):
        machine = self._machine()
        machine.add_state("other")
        machine.add_transition(
            "start", "accept", "a", {0: ("|", []), 1: ("X", [])})
        machine.add_transition(
            "start", "other", "a", {0: ("X", []), 1: ("|", [])})
        with self.assertRaises(DuplicateTransitionError):
            machine.add_transition(
                "start", "other", "a", {0: ("|", [])})

    def test_epsilon_chain_precedes_runtime_alphabet_validation(self):
        machine = self._machine()
        machine.add_state("middle")
        machine.add_state("after")
        machine.add_transition(
            "start", "middle", "", {0: ("|", ["X"])})
        machine.add_transition(
            "middle", "after", "", {1: ("|", ["Y"])})

        result = machine.process_input(["invalid"])

        self.assertFalse(result)
        self.assertEqual("invalid_symbol", result.reason)
        self.assertEqual("after", result.state)
        self.assertEqual((("X",), ("Y",)), result.stacks)
        self.assertEqual(2, result.steps)

    def test_explicit_missing_transition_result(self):
        machine = self._machine()
        machine.add_transition(
            "accept", "accept", "a", {0: ("|", [])})
        machine.alphabet.add("a")

        result = machine.process_input("a")

        self.assertFalse(result)
        self.assertEqual("missing_transition", result.reason)
        self.assertEqual(0, result.steps)

    def test_exact_epsilon_configuration_cycle_is_reported(self):
        machine = self._machine()
        machine.add_transition("start", "start", "", {}, x=1, y=2)

        result = machine.process_input("")

        self.assertFalse(result)
        self.assertEqual("epsilon_cycle", result.reason)
        self.assertEqual(1, result.steps)

    def test_normalized_tokens_invalid_symbols_and_fresh_results(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "token", {0: ("|", [])})

        first = machine.process_input(["token"])
        second = machine.process_input((token for token in ["token"]))
        invalid = machine.process_input("token")

        self.assertIsInstance(first, SimulationResult)
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertIsNot(first, second)
        self.assertEqual("invalid_symbol", invalid.reason)
        self.assertIs(invalid, machine.last_result)
        self.assertIsInstance(invalid.stacks, tuple)

    def test_invalid_runtime_input_resets_without_publication(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "a", {0: ("|", [])})
        prior = machine.process_input("a")
        prior_output = dict(machine.output)

        for invalid in ([""], [[]]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(InputValidationError):
                    machine.process_input(invalid)
                self.assertIs(prior, machine.last_result)
                self.assertIs(machine.initial_state, machine.current_state)
                self.assertEqual(machine.initial_stacks, machine.stacks)
                self.assertEqual(prior_output, machine.output)

    def test_public_initial_and_marker_mutations_validate_at_run_boundary(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "a", {0: ("|", [])})
        machine.add_transition(
            "start", "accept", "b", {0: ("X", [])})
        prior = machine.process_input("a")

        machine.initial_stacks[0] = ["X"]
        valid = machine.process_input("b")
        self.assertTrue(valid)
        self.assertEqual(((), ("|",)), valid.stacks)
        repeated = machine.process_input("b")
        self.assertTrue(repeated)
        self.assertIsNot(valid, repeated)
        valid = repeated

        published_output = dict(machine.output)
        published_mirror = dict(machine.simulation_result)
        invalid_mutations = (
            lambda: setattr(machine, "initial_stacks", [["|"]]),
            lambda: setattr(machine, "initial_stacks", [[None], ["|"]]),
            lambda: setattr(machine, "initial_stacks", [1, ["|"]]),
            lambda: setattr(machine, "bottom_markers", ["|"]),
            lambda: setattr(machine, "bottom_markers", ["", "|"]),
        )
        for mutate in invalid_mutations:
            with self.subTest(mutate=mutate):
                machine.initial_stacks = [["X"], ["|"]]
                machine.bottom_markers = ["|", "|"]
                mutate()
                with self.assertRaises(TransitionValidationError):
                    machine.process_input("b")
                self.assertIs(valid, machine.last_result)
                self.assertIs(machine.initial_state, machine.current_state)
                self.assertEqual([["X"], ["|"]], machine.stacks)
                self.assertEqual(published_output, machine.output)
                self.assertEqual(published_mirror, machine.simulation_result)

        self.assertIsNot(prior, valid)

    def test_nested_result_immutability_and_exact_publication(self):
        machine = self._machine()
        machine.add_transition(
            "start", "accept", "a", {0: ("|", ["X"])})

        result = machine.process_input("a")

        self.assertIs(result, machine.last_result)
        self.assertEqual(result.stacks, machine.simulation_result["stacks"])
        self.assertEqual(result.state, machine.simulation_result["state"])
        self.assertEqual(result.accepted, machine.simulation_result["accepted"])
        with self.assertRaises(TypeError):
            result.stacks[0][0] = "changed"

    def test_transition_validation_is_typed_and_atomic(self):
        machine = self._machine()
        start = machine.states["start"]
        before_alphabet = set(machine.stack_alphabet)

        invalid_operations = (
            {2: (None, [])},
            {0: (None, []), "stack_0": (None, [])},
            {True: (None, [])},
            {0: (None, [""])},
            {0: ("A",)},
        )
        for operations in invalid_operations:
            with self.subTest(operations=operations):
                with self.assertRaises(TransitionValidationError):
                    machine.add_transition(
                        "start", "accept", "a", operations)
                self.assertEqual({}, start.transitions)
                self.assertEqual(set(), start.used_symbols)
                self.assertEqual(before_alphabet, machine.stack_alphabet)
        with self.assertRaises(TransitionValidationError):
            machine.add_transition(
                "start", "accept", "a", {}, x=float("nan"))
        for symbol in (None, []):
            with self.subTest(symbol=symbol):
                with self.assertRaises(TransitionValidationError):
                    machine.add_transition(
                        "start", "accept", symbol, {})
                self.assertEqual({}, start.transitions)
                self.assertEqual(before_alphabet, machine.stack_alphabet)

    def test_nondeterministic_mode_is_explicitly_deferred(self):
        machine = MultiStackPDA(deterministic=False)
        machine.add_state("start")

        with self.assertRaises(UnsupportedOperationError):
            machine.add_transition("start", "start", "", {})
        with self.assertRaises(UnsupportedOperationError):
            machine.process_input("")

    def test_deterministic_flag_must_be_exact_bool(self):
        for invalid in (0, 1, None, "true", [], object()):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TransitionValidationError):
                    MultiStackPDA(deterministic=invalid)


if __name__ == "__main__":
    unittest.main()
