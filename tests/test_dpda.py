import unittest

from automata.automata_classes import DPDA
from automata.errors import (
    DuplicateTransitionError,
    InputValidationError,
    TransitionValidationError,
)
from automata.simulation import AcceptanceMode, SimulationResult
from automata.transition import MappingType, Push


class TestDPDA(unittest.TestCase):
    @staticmethod
    def _single_symbol_dpda(initial_stack=None):
        dpda = DPDA(initial_stack=initial_stack)
        dpda.add_state("start")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "accept", "a", "|", [])
        return dpda

    def test_push_repeat_builders_validate_eagerly_and_preserve_behavior(self):
        builders = (
            ("reversed", ["Z", "a", "Z", "a"]),
            ("sequential", ["a", "Z", "a", "Z"]),
            ("stack_symbol", ["Z", "Z"]),
            ("symbol", ["a", "a"]),
        )
        for builder_name, expected in builders:
            with self.subTest(builder=builder_name):
                push = Push()
                callback, repeat = getattr(push, builder_name)(2)
                self.assertEqual(expected, callback(repeat, "a", "Z"))
                zero_callback, zero = getattr(push, builder_name)(0)
                self.assertEqual([], zero_callback(zero, "a", "Z"))
                for invalid in (-1, True, 1.5, "2", None):
                    with self.subTest(
                            builder=builder_name, invalid=invalid):
                        with self.assertRaises(TransitionValidationError):
                            getattr(push, builder_name)(invalid)

    def test_push_factories_are_stateless_class_instance_atomic_and_fresh(self):
        class ForgedNegativeInt(int):
            def __lt__(self, other):
                return False

        expected = {
            "reversed": ["guard-token", "input-token"] * 2,
            "sequential": ["input-token", "guard-token"] * 2,
            "stack_symbol": ["guard-token"] * 2,
            "symbol": ["input-token"] * 2,
        }
        instance = Push()
        for name, values in expected.items():
            class_descriptor = getattr(Push, name)(2)
            instance_descriptor = getattr(instance, name)(2)
            for descriptor in (class_descriptor, instance_descriptor):
                callback, repeat = descriptor
                first = callback(repeat, "input-token", "guard-token")
                second = callback(repeat, "input-token", "guard-token")
                self.assertEqual(values, first)
                self.assertEqual(values, second)
                self.assertIsNot(first, second)
                first.append("mutation")
                self.assertEqual(values, second)
            zero_callback, zero = getattr(Push, name)(0)
            self.assertEqual([], zero_callback(zero, "input-token", "guard-token"))
            for invalid in (-1, True, False, 1.5, "2", None, {},
                            {"x": 1}, ForgedNegativeInt(-3)):
                with self.subTest(factory=name, invalid=invalid), self.assertRaises(TransitionValidationError):
                    getattr(Push, name)(invalid)

        self.assertEqual([], Push.stack_symbol()[0](1, "token", None))
        self.assertEqual(["token"], Push.symbol()[0](1, "token", None))
        self.assertEqual(["token"], Push.sequential()[0](1, "token", None))
        self.assertEqual(["token"], Push.reversed()[0](1, "token", None))

    def test_invalid_mapping_modes_are_typed_and_atomic(self):
        class MappingSpoof:
            @property
            def __class__(self):
                return MappingType

            def __eq__(self, other):
                return other is MappingType.ALL_TO_ALL

        dpda = DPDA(); dpda.add_state("start"); dpda.add_state("target")
        start = dpda.states["start"]
        for invalid in (None, "one_to_one", 1, MappingSpoof()):
            with self.subTest(invalid=invalid), self.assertRaises(TransitionValidationError):
                dpda.add_transition(
                    "start", "target", "a", "|", [], mapping_type=invalid)
            self.assertEqual({}, start.transitions)
            self.assertEqual(set(), start.used_symbols)
            self.assertEqual(set(), dpda.alphabet)
            self.assertEqual({"|"}, dpda.stack_alphabet)

    def test_callable_push_failures_are_typed_and_atomic(self):
        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("target")
        start = dpda.states["start"]
        alphabet = set(dpda.alphabet)
        stack_alphabet = set(dpda.stack_alphabet)

        def explode(repeat, symbol, guard):
            raise RuntimeError("boom")

        def reserved(repeat, symbol, guard):
            return [None]

        def unhashable(repeat, symbol, guard):
            return [[]]

        def non_iterable(repeat, symbol, guard):
            return 42

        for callback in (explode, reserved, unhashable, non_iterable):
            with self.subTest(callback=callback.__name__):
                with self.assertRaises(TransitionValidationError):
                    dpda.add_transition(
                        "start", "target", "a", "|", (callback, 1))
                self.assertEqual({}, start.transitions)
                self.assertEqual(set(), start.used_symbols)
                self.assertEqual(alphabet, dpda.alphabet)
                self.assertEqual(stack_alphabet, dpda.stack_alphabet)

    def test_crafted_private_push_callbacks_revalidate_repeat_atomically(self):
        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("target")
        start = dpda.states["start"]
        push = Push()
        stack_alphabet = set(dpda.stack_alphabet)

        for callback in (
                push._reversed, push._sequential,
                push._stack_symbol, push._symbol):
            for invalid in (True, -1, {}, "2", 1.5, None):
                with self.subTest(
                        callback=callback.__name__, invalid=invalid):
                    with self.assertRaises(TransitionValidationError):
                        dpda.add_transition(
                            "start", "target", "a", "|",
                            (callback, invalid))
                    self.assertEqual({}, start.transitions)
                    self.assertEqual(set(), start.used_symbols)
                    self.assertEqual(set(), dpda.alphabet)
                    self.assertEqual(stack_alphabet, dpda.stack_alphabet)

        dpda.add_transition(
            "start", "target", "a", "|", (push._symbol, 0))
        self.assertEqual([], start.transitions[("a", "|")].stack_push)

    def test_repeated_runs_return_fresh_immutable_results(self):
        dpda = self._single_symbol_dpda()

        first = dpda.process_input("a")
        second = dpda.process_input("a")

        self.assertIsInstance(first, SimulationResult)
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertIsNot(first, second)
        self.assertIs(second, dpda.last_result)
        self.assertEqual(((),), second.stacks)
        self.assertEqual(1, second.steps)
        self.assertEqual("halted", second.halt_reason)
        self.assertEqual(["|"], dpda.initial_stack)

    def test_working_stack_isolated_from_current_configuration(self):
        caller_stack = ["|"]
        dpda = DPDA(initial_stack=caller_stack)
        dpda.add_state("start")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "accept", "a", None, [])

        self.assertTrue(dpda.process_input("a"))
        self.assertEqual(["|"], caller_stack)
        caller_stack.append("X")

        result = dpda.process_input("a")

        self.assertTrue(result)
        self.assertEqual((("|",),), result.stacks)
        self.assertEqual(["|"], dpda.initial_stack)
        self.assertEqual(["|", "X"], caller_stack)
        self.assertIsNot(dpda.stack, dpda.initial_stack)

    def test_acceptance_modes_and_legacy_mapping(self):
        dpda = DPDA(initial_stack=["Z"])
        dpda.add_state("start")

        self.assertFalse(dpda.process_input(
            "", acceptance_mode=AcceptanceMode.FINAL_STATE))
        self.assertTrue(dpda.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))
        self.assertFalse(dpda.process_input(
            "", acceptance_mode=AcceptanceMode.BOTH))
        self.assertFalse(dpda.process_input("", require_empty_stack=False))
        self.assertFalse(dpda.process_input("", require_empty_stack=True))

        explicit = DPDA(
            initial_stack=["Z"], require_empty_stack=True,
            acceptance_mode=AcceptanceMode.EMPTY_STACK)
        explicit.add_state("start")
        self.assertTrue(explicit.process_input("", require_empty_stack=True))

    def test_all_modes_on_marker_only_final_and_nonfinal_states(self):
        for is_final, expected in (
                (False, {AcceptanceMode.FINAL_STATE: False,
                         AcceptanceMode.EMPTY_STACK: True,
                         AcceptanceMode.BOTH: False}),
                (True, {AcceptanceMode.FINAL_STATE: True,
                        AcceptanceMode.EMPTY_STACK: True,
                        AcceptanceMode.BOTH: True})):
            machine = DPDA(initial_stack=["Z"], bottom_marker="Z")
            machine.add_state("start", is_final=is_final)
            for mode, accepted in expected.items():
                with self.subTest(is_final=is_final, mode=mode):
                    self.assertEqual(accepted, bool(machine.process_input("", acceptance_mode=mode)))

    def test_only_empty_or_marker_only_stack_is_logically_empty(self):
        without_marker = DPDA(initial_stack=["A", "B"])
        without_marker.add_state("start")
        with_marker = DPDA(initial_stack=["A", "B"], bottom_marker="B")
        with_marker.add_state("start")

        self.assertFalse(without_marker.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))
        self.assertFalse(with_marker.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))

        marker_only = DPDA(initial_stack=["B"], bottom_marker="B")
        marker_only.add_state("start")
        self.assertTrue(marker_only.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))

        arbitrary_singleton = DPDA(initial_stack=["B"])
        arbitrary_singleton.add_state("start")
        arbitrary_singleton.add_state("target")
        arbitrary_singleton.add_transition(
            "start", "target", "a", "B", ["A"])
        self.assertFalse(arbitrary_singleton.process_input(
            "a", acceptance_mode=AcceptanceMode.EMPTY_STACK))

        truly_empty = DPDA(initial_stack=[])
        truly_empty.add_state("start")
        self.assertTrue(truly_empty.process_input(
            "", acceptance_mode=AcceptanceMode.EMPTY_STACK))

    def test_push_lists_are_top_first_and_no_pop_guards_are_supported(self):
        dpda = DPDA(initial_stack=["Z"])
        dpda.add_state("start")
        dpda.add_state("middle")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "middle", "a", "Z", ["A", "B"])
        dpda.add_transition("middle", "accept", "b", "A", [])

        result = dpda.process_input("ab")

        self.assertTrue(result)
        self.assertEqual((("B",),), result.stacks)

        no_pop = DPDA(initial_stack=["Z"])
        no_pop.add_state("start")
        no_pop.add_state("accept", is_final=True)
        no_pop.add_transition("start", "accept", "a", "", ["A"])
        self.assertEqual(
            (("Z", "A"),), no_pop.process_input("a").stacks)

    def test_epsilon_cycle_rejects_with_stable_reason(self):
        dpda = DPDA()
        dpda.add_state("loop", is_final=True)
        dpda.add_transition("loop", "loop", "", None, [])

        result = dpda.process_input("")

        self.assertFalse(result)
        self.assertEqual("epsilon_cycle", result.halt_reason)
        self.assertEqual("loop", result.final_states[0])
        self.assertEqual((("|",),), result.stacks)
        self.assertEqual(1, result.steps)

    def test_epsilon_determinism_is_symmetric(self):
        for epsilon_first in (True, False):
            with self.subTest(epsilon_first=epsilon_first):
                dpda = DPDA()
                dpda.add_state("start")
                dpda.add_state("target")
                first = "" if epsilon_first else "a"
                second = "a" if epsilon_first else ""
                dpda.add_transition("start", "target", first, "|", ["|"])

                with self.assertRaises(DuplicateTransitionError):
                    dpda.add_transition(
                        "start", "target", second, "|", ["|"])

                self.assertEqual(1, len(dpda.states["start"].transitions))
                self.assertEqual({"a"} if not epsilon_first else set(),
                                 dpda.alphabet)

    def test_disjoint_epsilon_and_consuming_guards_coexist_both_orders(self):
        for epsilon_first in (True, False):
            with self.subTest(epsilon_first=epsilon_first):
                dpda = DPDA(initial_stack=["Z"])
                dpda.add_state("start")
                dpda.add_state("epsilon")
                dpda.add_state("accept", is_final=True)
                epsilon_args = ("start", "epsilon", "", "X", ["X"])
                consuming_args = ("start", "accept", "a", "Z", [])
                first = epsilon_args if epsilon_first else consuming_args
                second = consuming_args if epsilon_first else epsilon_args
                dpda.add_transition(*first)
                dpda.add_transition(*second)

                result = dpda.process_input("a")

                self.assertTrue(result)
                self.assertEqual("accept", result.final_states[0])
                self.assertEqual(2, len(dpda.states["start"].transitions))

    def test_each_consuming_symbol_has_at_most_one_transition(self):
        dpda = DPDA(initial_stack=["Z"])
        dpda.add_state("start")
        dpda.add_state("target")
        dpda.add_transition("start", "target", "a", "Z", ["Z"])

        with self.assertRaises(DuplicateTransitionError):
            dpda.add_transition("start", "target", "a", None, [])

    def test_same_consuming_symbol_allows_disjoint_concrete_guards(self):
        dpda = DPDA(initial_stack=["Z"])
        dpda.add_state("start")
        dpda.add_state("left", is_final=True)
        dpda.add_state("right", is_final=True)
        dpda.add_transition("start", "left", "a", "Z", [])
        dpda.add_transition("start", "right", "a", "X", [])

        result = dpda.process_input("a")

        self.assertTrue(result)
        self.assertEqual("left", result.final_states[0])

    def test_reserved_stack_tokens_are_rejected_atomically(self):
        for initial_stack in ([None], [""]):
            with self.subTest(initial_stack=initial_stack):
                with self.assertRaises(TransitionValidationError):
                    DPDA(initial_stack=initial_stack)
        for marker in (None, ""):
            if marker is None:
                continue
            with self.subTest(marker=marker):
                with self.assertRaises(TransitionValidationError):
                    DPDA(initial_stack=["Z"], bottom_marker=marker)

        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("target")
        original_stack_alphabet = set(dpda.stack_alphabet)
        for push in ([None], [""]):
            with self.subTest(push=push):
                with self.assertRaises(TransitionValidationError):
                    dpda.add_transition("start", "target", "a", "|", push)
                self.assertEqual(set(), dpda.alphabet)
                self.assertEqual(original_stack_alphabet, dpda.stack_alphabet)
                self.assertEqual({}, dpda.states["start"].transitions)

    def test_transition_batch_validation_is_atomic(self):
        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("target")
        original_stack_alphabet = set(dpda.stack_alphabet)

        with self.assertRaises(TransitionValidationError):
            dpda.add_transition(
                "start", "target", ["a", []], ["|", "|"], ["X"],
                mapping_type=MappingType.ONE_TO_ONE)

        self.assertEqual(set(), dpda.alphabet)
        self.assertEqual(original_stack_alphabet, dpda.stack_alphabet)
        self.assertEqual({}, dpda.states["start"].transitions)

    def test_normalized_multicharacter_tokens_and_reject_then_success(self):
        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "accept", "token", "|", [])

        rejected = dpda.process_input(["missing"])
        accepted = dpda.process_input(token for token in ["token"])

        self.assertFalse(rejected)
        self.assertEqual("invalid_symbol", rejected.halt_reason)
        self.assertTrue(accepted)
        self.assertIn(("token",), dpda.output)

    def test_invalid_runtime_tokens_preserve_result_and_reset_configuration(self):
        dpda = self._single_symbol_dpda()
        prior = dpda.process_input("a")

        for invalid_input in ([""], [[]]):
            with self.subTest(invalid_input=invalid_input):
                with self.assertRaises(InputValidationError):
                    dpda.process_input(invalid_input)
                self.assertIs(prior, dpda.last_result)
                self.assertIs(dpda.initial_state, dpda.current_state)
                self.assertEqual(dpda.initial_stack, dpda.stack)


if __name__ == "__main__":
    unittest.main()
