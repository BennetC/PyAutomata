import unittest

from automata.automata_classes import NPDA
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    TransitionValidationError,
)
from automata.simulation import AcceptanceMode, SimulationResult
from automata.transition import MappingType, Push


class TestNPDA(unittest.TestCase):
    @staticmethod
    def _branching_npda():
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("dead")
        npda.add_state("accept", is_final=True)
        npda.add_transition("start", "dead", "a", "|", [])
        npda.add_transition("start", "accept", "a", "|", [])
        return npda

    def test_genuine_branch_accepts_and_returns_fresh_immutable_result(self):
        npda = self._branching_npda()

        first = npda.process_input("a")
        second = npda.process_input("a")

        self.assertIsInstance(first, SimulationResult)
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertIsNot(first, second)
        self.assertIs(second, npda.last_result)
        self.assertEqual(("accept",), second.final_states)
        self.assertEqual(((),), second.stacks)
        self.assertEqual(1, second.steps)

    def test_acceptance_is_checked_only_after_input_is_consumed(self):
        npda = NPDA()
        npda.add_state("accept", is_final=True)
        npda.add_state("done", is_final=True)
        npda.add_transition("accept", "done", "a", "|", [])

        result = npda.process_input("a")

        self.assertTrue(result)
        self.assertEqual(("done",), result.final_states)
        self.assertEqual(1, result.steps)

    def test_acceptance_modes_and_legacy_override(self):
        npda = NPDA(initial_stack=[])
        npda.add_state("start")

        self.assertFalse(npda.process_input(""))
        self.assertTrue(npda.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))
        self.assertFalse(npda.process_input(
            "", acceptance_mode=AcceptanceMode.BOTH))

        legacy = NPDA(require_empty_stack=True)
        legacy.add_state("final", is_final=True)
        self.assertTrue(legacy.process_input(""))
        self.assertTrue(legacy.process_input("", require_empty_stack=False))

        explicit = NPDA(
            acceptance_mode=AcceptanceMode.EMPTY_STACK,
            require_empty_stack=False)
        explicit.add_state("start")
        self.assertTrue(explicit.process_input("", require_empty_stack=False))

    def test_all_modes_on_marker_only_final_and_nonfinal_states(self):
        for is_final, expected in (
                (False, {AcceptanceMode.FINAL_STATE: False,
                         AcceptanceMode.EMPTY_STACK: True,
                         AcceptanceMode.BOTH: False}),
                (True, {AcceptanceMode.FINAL_STATE: True,
                        AcceptanceMode.EMPTY_STACK: True,
                        AcceptanceMode.BOTH: True})):
            machine = NPDA(initial_stack=["Z"], bottom_marker="Z")
            machine.add_state("start", is_final=is_final)
            for mode, accepted in expected.items():
                with self.subTest(is_final=is_final, mode=mode):
                    self.assertEqual(accepted, bool(machine.process_input("", acceptance_mode=mode)))

    def test_marker_only_and_empty_are_logically_empty(self):
        marker = NPDA(acceptance_mode=AcceptanceMode.EMPTY_STACK)
        marker.add_state("start")
        empty = NPDA(initial_stack=[], acceptance_mode=AcceptanceMode.EMPTY_STACK)
        empty.add_state("start")
        other = NPDA(initial_stack=["X", "Y"], bottom_marker="|")
        other.add_state("start")

        self.assertTrue(marker.process_input(""))
        self.assertTrue(empty.process_input(""))
        self.assertFalse(other.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))

    def test_push_is_top_first_and_no_pop_guards_work(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("middle")
        npda.add_state("accept", is_final=True)
        push = ["A", "B"]
        npda.add_transition("start", "middle", "a", None, push)
        push.append("mutated")
        npda.add_transition("middle", "accept", "b", "A", [])

        result = npda.process_input("ab")

        self.assertTrue(result)
        self.assertEqual((("|", "B"),), result.stacks)
        self.assertNotIn("mutated", npda.stack_alphabet)

    def test_initial_stack_is_materialized_and_caller_isolated(self):
        caller = ["|"]
        npda = NPDA(initial_stack=caller)
        caller.append("changed")
        npda.add_state("accept", is_final=True)

        self.assertEqual(["|"], npda.initial_stack)
        self.assertEqual((("|",),), npda.process_input("").stacks)

        generated = NPDA(initial_stack=(token for token in ["|"]))
        self.assertEqual(["|"], generated.initial_stack)

    def test_exact_duplicate_is_typed_and_atomic_but_branches_are_allowed(self):
        npda = self._branching_npda()
        start = npda.states["start"]
        before = list(start.transitions["a"])

        with self.assertRaises(DuplicateTransitionError):
            npda.add_transition("start", "dead", "a", "|", [])

        self.assertEqual(before, start.transitions["a"])
        self.assertEqual(2, len(start.transitions["a"]))

    def test_batch_and_stack_validation_are_atomic(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("end")

        with self.assertRaises(TransitionValidationError):
            npda.add_transition(
                "start", "end", ["a", "b"], ["|"], [],
                mapping_type=MappingType.ONE_TO_ONE)
        with self.assertRaises(TransitionValidationError):
            npda.add_transition("start", "end", "a", "|", [""])
        with self.assertRaises(TransitionValidationError):
            NPDA(initial_stack=[None])
        with self.assertRaises(TransitionValidationError):
            NPDA(bottom_marker="")

        self.assertEqual({}, npda.states["start"].transitions)
        self.assertEqual(set(), npda.alphabet)

    def test_multicharacter_token_iterables_are_normalized(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("accept", is_final=True)
        npda.add_transition("start", "accept", "token", "|", [])

        self.assertTrue(npda.process_input(["token"]))
        self.assertEqual("invalid_symbol", npda.process_input("token").halt_reason)
        self.assertNotIn("", npda.alphabet)

    def test_invalid_input_preserves_last_result_and_resets_configuration(self):
        npda = self._branching_npda()
        prior = npda.process_input("a")

        for invalid in ([""], [[]]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(InputValidationError):
                    npda.process_input(invalid)
                self.assertIs(prior, npda.last_result)
                self.assertIs(npda.initial_state, npda.current_state)
                self.assertEqual(npda.initial_stack, npda.stack)

    def test_finite_exact_epsilon_cycle_exhausts(self):
        npda = NPDA()
        npda.add_state("a")
        npda.add_state("b")
        npda.add_transition("a", "b", "", None, [])
        npda.add_transition("b", "a", "", None, [])

        result = npda.process_input("")

        self.assertFalse(result)
        self.assertEqual("exhausted", result.halt_reason)
        self.assertEqual(1, result.steps)
        self.assertEqual(("b",), result.final_states)
        self.assertEqual((("|",),), result.stacks)

    def test_stack_growing_epsilon_machine_hits_explicit_bound(self):
        npda = NPDA(max_configurations=4)
        npda.add_state("loop")
        npda.add_transition("loop", "loop", "", None, ["X"])

        result = npda.process_input("")

        self.assertFalse(result)
        self.assertEqual("configuration_limit", result.halt_reason)
        self.assertEqual(3, result.steps)

    def test_configuration_limit_must_be_positive_non_bool(self):
        for invalid in (0, -1, True, 1.5, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TransitionValidationError):
                    NPDA(max_configurations=invalid)

        npda = NPDA()
        npda.add_state("start", is_final=True)
        with self.assertRaises(TransitionValidationError):
            npda.process_input("", max_configurations=False)

    def test_limit_one_accepts_initial_but_rejects_required_successor(self):
        accepted = NPDA(max_configurations=1)
        accepted.add_state("start", is_final=True)
        initial_result = accepted.process_input("")

        self.assertTrue(initial_result)
        self.assertEqual(0, initial_result.steps)
        self.assertEqual(("start",), initial_result.final_states)

        limited = NPDA(max_configurations=1)
        limited.add_state("start")
        limited.add_state("accept", is_final=True)
        limited.add_transition("start", "accept", "", None, [])
        limited_result = limited.process_input("")

        self.assertFalse(limited_result)
        self.assertEqual("configuration_limit", limited_result.halt_reason)
        self.assertEqual(0, limited_result.steps)
        self.assertEqual(("start",), limited_result.final_states)

    def test_saturated_branch_does_not_hide_admitted_acceptance(self):
        npda = NPDA(max_configurations=2)
        npda.add_state("start")
        npda.add_state("accept", is_final=True)
        npda.add_state("overflow")
        npda.add_transition("start", "accept", "", None, [])
        npda.add_transition("start", "overflow", "", None, [])

        result = npda.process_input("")

        self.assertTrue(result)
        self.assertEqual(1, result.steps)
        self.assertEqual(("accept",), result.final_states)

    def test_acceptance_occurs_on_dequeue_in_shortest_bfs_order(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("depth_one", is_final=True)
        npda.add_state("middle")
        npda.add_state("depth_two", is_final=True)
        npda.add_transition("start", "middle", "", None, [])
        npda.add_transition("start", "depth_one", "", None, [])
        npda.add_transition("middle", "depth_two", "", None, [])

        result = npda.process_input("")

        self.assertTrue(result)
        self.assertEqual(1, result.steps)
        self.assertEqual(("depth_one",), result.final_states)

    def test_invalid_per_call_options_preserve_result_and_reset(self):
        npda = self._branching_npda()
        prior = npda.process_input("a")
        prior_output = dict(npda.output)

        for keyword in (
                {"acceptance_mode": "invalid"},
                {"max_configurations": 0}):
            with self.subTest(keyword=keyword):
                with self.assertRaises(TransitionValidationError):
                    npda.process_input("a", **keyword)
                self.assertIs(prior, npda.last_result)
                self.assertIs(npda.initial_state, npda.current_state)
                self.assertEqual(npda.initial_stack, npda.stack)
                self.assertEqual(
                    {(npda.initial_state, tuple(npda.initial_stack))},
                    npda.current_states)
                self.assertEqual(prior_output, npda.output)

    def test_exhausted_rejection_uses_maximum_bfs_depth(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("one")
        npda.add_state("two")
        npda.add_transition("start", "one", "", None, [])
        npda.add_transition("one", "two", "", None, [])

        result = npda.process_input("")

        self.assertFalse(result)
        self.assertEqual(2, result.steps)
        self.assertEqual(("two",), result.final_states)

    def test_callable_push_failures_are_typed_and_atomic(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("target")
        start = npda.states["start"]
        alphabet = set(npda.alphabet)
        stack_alphabet = set(npda.stack_alphabet)

        def explode(repeat, symbol, guard):
            raise RuntimeError("boom")

        def reserved(repeat, symbol, guard):
            return [""]

        def unhashable(repeat, symbol, guard):
            return [[]]

        def non_iterable(repeat, symbol, guard):
            return 42

        for callback in (explode, reserved, unhashable, non_iterable):
            with self.subTest(callback=callback.__name__):
                with self.assertRaises(TransitionValidationError):
                    npda.add_transition(
                        "start", "target", "a", "|", (callback, 1))
                self.assertEqual({}, start.transitions)
                self.assertEqual(set(), start.used_symbols)
                self.assertEqual(alphabet, npda.alphabet)
                self.assertEqual(stack_alphabet, npda.stack_alphabet)

    def test_crafted_private_push_callbacks_revalidate_repeat_atomically(self):
        npda = NPDA()
        npda.add_state("start")
        npda.add_state("target")
        start = npda.states["start"]
        push = Push()
        stack_alphabet = set(npda.stack_alphabet)

        for callback in (
                push._reversed, push._sequential,
                push._stack_symbol, push._symbol):
            for invalid in (True, -1, {}, "2", 1.5, None):
                with self.subTest(
                        callback=callback.__name__, invalid=invalid):
                    with self.assertRaises(TransitionValidationError):
                        npda.add_transition(
                            "start", "target", "a", "|",
                            (callback, invalid))
                    self.assertEqual({}, start.transitions)
                    self.assertEqual(set(), start.used_symbols)
                    self.assertEqual(set(), npda.alphabet)
                    self.assertEqual(stack_alphabet, npda.stack_alphabet)

        npda.add_transition(
            "start", "target", "a", "|", (push._symbol, 0))
        self.assertEqual([], start.transitions["a"][0].stack_push)

    def test_invalid_mapping_modes_are_typed_and_atomic(self):
        class MappingSpoof:
            @property
            def __class__(self):
                return MappingType

            def __eq__(self, other):
                return other is MappingType.ONE_TO_ONE

        npda = NPDA(); npda.add_state("start"); npda.add_state("target")
        start = npda.states["start"]
        for invalid in (None, "all_to_all", 1, MappingSpoof()):
            with self.subTest(invalid=invalid), self.assertRaises(TransitionValidationError):
                npda.add_transition(
                    "start", "target", "a", "|", [], mapping_type=invalid)
            self.assertEqual({}, start.transitions)
            self.assertEqual(set(), start.used_symbols)
            self.assertEqual(set(), npda.alphabet)
            self.assertEqual({"|"}, npda.stack_alphabet)


if __name__ == "__main__":
    unittest.main()
