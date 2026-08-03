import unittest
from dataclasses import FrozenInstanceError

from automata.automata_classes import (
    DFA,
    DPDA,
    MEALY,
    MOORE,
    NFA,
    NPDA,
    MultiStackPDA,
    MultiTapeTuring,
    Turing,
)
from automata.errors import (
    AutomataError,
    InputValidationError,
    TransitionValidationError,
)
from automata.simulation import AcceptanceMode, SimulationResult


class TestSimulationResult(unittest.TestCase):
    @staticmethod
    def _variant_machines():
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)
        dfa.add_transition("start", "accept", "a")

        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("epsilon")
        nfa.add_state("accept", is_final=True)
        nfa.add_epsilon_transition("start", "epsilon")
        nfa.add_transition("start", "accept", "a")

        moore = MOORE()
        moore.add_state("start", output="initial")
        moore.add_state("accept", output="done")
        moore.add_transition("start", "accept", "a")

        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("accept")
        mealy.add_transition("start", "accept", "a", output="done")

        dpda = DPDA()
        dpda.add_state("start")
        dpda.add_state("accept", is_final=True)
        dpda.add_transition("start", "accept", "a", "|", [])

        npda = NPDA()
        npda.add_state("start")
        npda.add_state("accept", is_final=True)
        npda.add_transition("start", "accept", "a", "|", [])

        turing = Turing()
        turing.add_state("start")
        turing.add_state("accept", is_final=True)
        turing.add_transition("start", "accept", "a", "x", "N")

        multistack = MultiStackPDA()
        multistack.add_state("start")
        multistack.add_state("accept", is_final=True)
        multistack.add_transition(
            "start", "accept", "a", {0: ("|", [])})

        nondeterministic_multistack = MultiStackPDA(deterministic=False)
        nondeterministic_multistack.add_state("start")
        nondeterministic_multistack.add_state("accept", is_final=True)
        nondeterministic_multistack.add_transition(
            "start", "accept", "a", {0: ("|", [])})

        multitape = MultiTapeTuring()
        multitape.add_state("start")
        multitape.add_state("accept", is_final=True)
        multitape.add_transition(
            "start", "accept", ["a", "|"], ["x", "A"], ["N", "N"])

        return (
            ("dfa", dfa, False),
            ("nfa", nfa, True),
            ("moore", moore, False),
            ("mealy", mealy, False),
            ("dpda", dpda, False),
            ("npda", npda, True),
            ("turing", turing, False),
            ("multistack", multistack, False),
            ("nondeterministic_multistack",
             nondeterministic_multistack, True),
            ("multitape", multitape, False),
        )
    def test_input_validation_error_is_public_and_value_error_compatible(self):
        self.assertTrue(issubclass(InputValidationError, AutomataError))
        self.assertTrue(issubclass(InputValidationError, ValueError))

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

    def test_failed_input_validation_resets_state_without_overwriting_result(self):
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)
        dfa.add_transition("start", "accept", "a")
        prior_result = dfa.process_input("a")
        prior_mirror = dfa.simulation_result
        prior_output = dict(dfa.output)

        for invalid_input in (42, [["a"]], [""]):
            with self.subTest(invalid_input=invalid_input):
                with self.assertRaises(InputValidationError):
                    dfa.process_input(invalid_input)
                self.assertIs(dfa.initial_state, dfa.current_state)
                self.assertIs(prior_result, dfa.last_result)
                self.assertIs(prior_mirror, dfa.simulation_result)
                self.assertEqual(prior_output, dfa.output)

    def test_ten_variant_fresh_equal_result_and_mirror_matrix(self):
        for name, machine, nondeterministic in self._variant_machines():
            with self.subTest(name=name):
                first = machine.process_input("a")
                first_mirror = machine.simulation_result
                second = machine.process_input("a")

                self.assertIsInstance(first, SimulationResult)
                self.assertEqual(first, second)
                self.assertIsNot(first, second)
                self.assertIs(second, machine.last_result)
                self.assertEqual(first.accepted, bool(first))
                self.assertEqual(second.accepted, bool(second))
                for field in (
                        second.states, second.output, second.stacks,
                        second.tapes, second.head_positions):
                    self.assertIsInstance(field, tuple)
                if nondeterministic:
                    self.assertIsNone(second.state)
                    self.assertTrue(second.states)
                    self.assertEqual(
                        tuple(sorted(second.states)), second.states)
                else:
                    self.assertIsInstance(second.state, str)
                self.assertIsInstance(machine.simulation_result, dict)
                self.assertIsNot(first_mirror, machine.simulation_result)
                self.assertIsNot(second, machine.simulation_result)
                for field_name in (
                        "accepted", "state", "states", "output", "stacks",
                        "tapes", "head_positions", "steps", "reason"):
                    self.assertEqual(
                        getattr(second, field_name),
                        machine.simulation_result[field_name])

    def test_ten_variant_invalid_input_preserves_publication_and_resets(self):
        for name, machine, _ in self._variant_machines():
            prior = machine.process_input("a")
            prior_mirror = machine.simulation_result
            prior_output = dict(machine.output)
            for invalid in (42, [[]], [""]):
                with self.subTest(name=name, invalid=invalid):
                    with self.assertRaises(InputValidationError):
                        machine.process_input(invalid)
                    self.assertIs(prior, machine.last_result)
                    self.assertIs(prior_mirror, machine.simulation_result)
                    self.assertEqual(prior_output, machine.output)
                    self.assertIs(machine.initial_state, machine.current_state)
                    if isinstance(machine, NFA):
                        self.assertEqual(
                            machine._epsilon_closure(machine.initial_state),
                            machine.current_states)
                    if isinstance(machine, (DPDA, NPDA)):
                        self.assertEqual(["|"], machine.stack)
                    if isinstance(machine, NPDA):
                        self.assertEqual(
                            {(machine.initial_state,
                              tuple(machine.initial_stack))},
                            machine.current_states)
                    if isinstance(machine, MultiStackPDA):
                        self.assertEqual([["|"], ["|"]], machine.stacks)
                    if isinstance(machine, Turing):
                        self.assertEqual(["|", "|"], machine.tape)
                        self.assertEqual(1, machine.head_position)
                    if isinstance(machine, MultiTapeTuring):
                        self.assertEqual(
                            [["|", "|"], ["|", "|"]], machine.tapes)
                        self.assertEqual([1, 1], machine.head_positions)

    def test_dpda_npda_public_initial_stack_replacement_and_restore(self):
        for machine_type in (DPDA, NPDA):
            with self.subTest(machine_type=machine_type.__name__):
                machine = machine_type()
                machine.add_state("start", is_final=True)
                first = machine.process_input("")

                machine.initial_stack = ("A",)
                tuple_result = machine.process_input("")
                self.assertEqual(["A"], machine.initial_stack)
                self.assertEqual((("A",),), tuple_result.stacks)

                machine.initial_stack = (token for token in ["B"])
                generator_result = machine.process_input("")
                self.assertEqual(["B"], machine.initial_stack)
                self.assertEqual((("B",),), generator_result.stacks)
                self.assertIsNot(first, generator_result)

                prior_mirror = machine.simulation_result
                prior_output = dict(machine.output)
                for invalid in (42, [None], [""], [[]]):
                    machine.initial_stack = invalid
                    with self.subTest(invalid=invalid):
                        with self.assertRaises(TransitionValidationError):
                            machine.process_input("")
                        self.assertEqual(["B"], machine.initial_stack)
                        self.assertEqual(["B"], machine.stack)
                        self.assertIs(machine.initial_state, machine.current_state)
                        if isinstance(machine, NPDA):
                            self.assertEqual(
                                {(machine.initial_state, ("B",))},
                                machine.current_states)
                        self.assertIs(generator_result, machine.last_result)
                        self.assertIs(prior_mirror, machine.simulation_result)
                        self.assertEqual(prior_output, machine.output)


if __name__ == "__main__":
    unittest.main()
