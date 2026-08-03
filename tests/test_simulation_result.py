from dataclasses import FrozenInstanceError, fields
import unittest

from automata.automata_classes import (
    DFA, DPDA, MEALY, MOORE, NFA, NPDA, MultiStackPDA,
    MultiTapeTuring, Turing,
)
from automata.errors import (
    AutomataError, AutomataValidationError, InputValidationError, StateNotFoundError,
    TransitionValidationError,
)
from automata.simulation import AcceptanceMode, SimulationResult


FIELD_NAMES = (
    "accepted", "halt_reason", "final_states", "input_tokens", "consumed",
    "output", "steps", "stacks", "tapes", "head_positions",
)


class TestSimulationResult(unittest.TestCase):
    @staticmethod
    def _ten_variants():
        machines = [
            DFA(allow_partial=True), NFA(), MOORE(allow_partial=True),
            MEALY(allow_partial=True), DPDA(), NPDA(), Turing(),
            MultiStackPDA(), MultiStackPDA(deterministic=False),
            MultiTapeTuring(),
        ]
        for machine in machines:
            if machine.type == "MOORE":
                machine.add_state("start", output="ready")
            else:
                machine.add_state("start", is_final=True)
        return machines

    def test_input_validation_error_is_public_and_value_error_compatible(self):
        self.assertTrue(issubclass(InputValidationError, AutomataError))
        self.assertTrue(issubclass(InputValidationError, AutomataValidationError))
        self.assertTrue(issubclass(InputValidationError, ValueError))

    def test_schema_is_frozen_slotted_and_boolean(self):
        self.assertEqual(FIELD_NAMES, tuple(field.name for field in fields(SimulationResult)))
        result = SimulationResult(
            True, "halted", ["accept"], ["token"], 1, ["out"], 2,
            [["Z"]], [["a"]], [0])
        self.assertTrue(result)
        self.assertEqual(("accept",), result.final_states)
        self.assertEqual(("token",), result.input_tokens)
        self.assertEqual(("out",), result.output)
        self.assertEqual((("Z",),), result.stacks)
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            result.accepted = False
        self.assertFalse(hasattr(result, "__dict__"))
        normalized = SimulationResult(
            False, final_states=["z", "a", "z"])
        self.assertEqual(("a", "z"), normalized.final_states)
        for kwargs in (
            {"accepted": 1}, {"halt_reason": ""},
            {"final_states": [1]}, {"input_tokens": [["bad"]]},
            {"input_tokens": [""]}, {"input_tokens": ["a"], "consumed": 2},
            {"consumed": True}, {"steps": True}, {"head_positions": [True]},
        ):
            arguments = {"accepted": False, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(TransitionValidationError):
                SimulationResult(**arguments)

    def test_each_run_publishes_the_exact_fresh_result(self):
        machine = DFA(allow_partial=True)
        machine.add_state("start"); machine.add_state("accept", is_final=True)
        machine.add_transition("start", "accept", "a")
        first = machine.process_input("a"); first_mirror = machine.simulation_result
        second = machine.process_input("a")
        self.assertEqual(first, second); self.assertIsNot(first, second)
        self.assertIs(second, machine.last_result)
        self.assertIsNot(first_mirror, machine.simulation_result)
        self.assertEqual(FIELD_NAMES, tuple(machine.simulation_result))
        self.assertEqual(
            {name: getattr(second, name) for name in FIELD_NAMES},
            machine.simulation_result)
        self.assertEqual(("a",), second.input_tokens)
        self.assertEqual(1, second.consumed)
        self.assertEqual((), second.output); self.assertIsNone(second.stacks)
        self.assertIsNone(second.tapes); self.assertIsNone(second.head_positions)

    def test_failed_input_validation_resets_state_without_overwriting_result(self):
        machines = []
        dfa = DFA(allow_partial=True); dfa.add_state("start", is_final=True); machines.append(dfa)
        nfa = NFA(); nfa.add_state("start", is_final=True); machines.append(nfa)
        dpda = DPDA(); dpda.add_state("start", is_final=True); machines.append(dpda)
        npda = NPDA(); npda.add_state("start", is_final=True); machines.append(npda)
        turing = Turing(); turing.add_state("start", is_final=True); machines.append(turing)
        multi = MultiStackPDA(); multi.add_state("start", is_final=True); machines.append(multi)
        multitape = MultiTapeTuring(); multitape.add_state("start", is_final=True); machines.append(multitape)
        for machine in machines:
            with self.subTest(machine=machine.type):
                prior = machine.process_input("")
                mirror = machine.simulation_result
                with self.assertRaises(InputValidationError):
                    machine.process_input(1)
                self.assertIs(prior, machine.last_result)
                self.assertIs(mirror, machine.simulation_result)
                self.assertIs(machine.initial_state, machine.current_state)

    def test_ten_variant_invalid_input_preserves_publication_and_resets(self):
        for machine in self._ten_variants():
            prior = machine.process_input("")
            mirror = machine.simulation_result
            prior_output = dict(machine.output)
            for invalid in (42, [[]], [""]):
              with self.subTest(machine=machine.type, deterministic=getattr(machine, "deterministic", None), invalid=invalid):
                with self.assertRaises(InputValidationError):
                    machine.process_input(invalid)
                self.assertIs(prior, machine.last_result)
                self.assertIs(mirror, machine.simulation_result)
                self.assertEqual(prior_output, machine.output)
                self.assertIs(machine.initial_state, machine.current_state)
                if isinstance(machine, NFA):
                    self.assertEqual(machine._epsilon_closure(machine.initial_state), machine.current_states)
                if isinstance(machine, (DPDA, NPDA)):
                    self.assertEqual(machine.initial_stack, machine.stack)
                if isinstance(machine, NPDA):
                    self.assertEqual({(machine.initial_state, tuple(machine.initial_stack))}, machine.current_states)
                if isinstance(machine, MultiStackPDA):
                    self.assertEqual(machine.initial_stacks, machine.stacks)
                if isinstance(machine, Turing):
                    self.assertEqual(["|", "|"], machine.tape)
                    self.assertEqual(1, machine.head_position)
                if isinstance(machine, MultiTapeTuring):
                    self.assertEqual([["|", "|"], ["|", "|"]], machine.tapes)
                    self.assertEqual([1, 1], machine.head_positions)

    def test_semantic_exits_publish_fresh_results_and_precise_consumed(self):
        dfa = DFA(allow_partial=True); dfa.add_state("s"); dfa.add_state("m")
        dfa.add_transition("s", "m", "a")
        missing = dfa.process_input("aa")
        self.assertEqual(("a", "a"), missing.input_tokens)
        self.assertEqual(1, missing.consumed)
        self.assertEqual("missing_transition", missing.halt_reason)
        unknown = dfa.process_input("x")
        self.assertEqual(0, unknown.consumed)
        self.assertEqual("invalid_symbol", unknown.halt_reason)
        self.assertIs(unknown, dfa.last_result); self.assertIsNot(missing, unknown)

    def test_transducer_output_applicability_and_lengths(self):
        moore = MOORE(allow_partial=True); moore.add_state("s", output="S")
        mealy = MEALY(allow_partial=True); mealy.add_state("s")
        self.assertEqual(("S",), moore.process_input("").output)
        self.assertEqual((), mealy.process_input("").output)
        self.assertIsNone(DFA(allow_partial=True).last_result)

    def test_nondeterministic_pda_diagnostics_are_correlated(self):
        machine = NPDA()
        machine.add_state("start"); machine.add_state("left"); machine.add_state("right")
        machine.add_transition("start", "left", "", None, ["L"])
        machine.add_transition("start", "right", "", None, ["R"])
        result = machine.process_input("")
        self.assertEqual(("right",), result.final_states)
        self.assertEqual((("|", "R"),), result.stacks)
        self.assertEqual(0, result.consumed)

    def test_nondeterministic_multistack_diagnostics_are_correlated(self):
        machine = MultiStackPDA(deterministic=False)
        machine.add_state("start"); machine.add_state("left"); machine.add_state("right")
        machine.add_transition("start", "left", "", {0: (None, ["L"])})
        machine.add_transition("start", "right", "", {0: (None, ["R"])})
        result = machine.process_input("")
        self.assertEqual(("right",), result.final_states)
        self.assertEqual(("|", "R"), result.stacks[0])

    def test_adversarial_nondeterministic_rejection_selection_order(self):
        npda = NPDA()
        for name in ("start", "epsilon", "shallow", "middle", "deep"):
            npda.add_state(name)
        npda.add_transition("start", "epsilon", "", None, ["E"])
        npda.add_transition("start", "shallow", "a", None, ["S"])
        npda.add_transition("start", "middle", "a", None, ["M"])
        npda.add_transition("middle", "deep", "", None, ["D"])
        result = npda.process_input("a")
        self.assertEqual(("deep",), result.final_states)
        self.assertEqual(1, result.consumed)
        self.assertEqual(2, result.steps)
        self.assertEqual("D", result.stacks[0][-1])

        multi = MultiStackPDA(deterministic=False)
        for name in ("start", "epsilon", "shallow", "middle", "deep"):
            multi.add_state(name)
        multi.add_transition("start", "epsilon", "", {0: (None, ["E"])})
        multi.add_transition("start", "shallow", "a", {0: (None, ["S"])})
        multi.add_transition("start", "middle", "a", {0: (None, ["M"])})
        multi.add_transition("middle", "deep", "", {0: (None, ["D"])})
        result = multi.process_input("a")
        self.assertEqual(("deep",), result.final_states)
        self.assertEqual(1, result.consumed)
        self.assertEqual(2, result.steps)
        self.assertEqual("D", result.stacks[0][-1])

    def test_tape_results_use_applicable_only_fields(self):
        machine = Turing(); machine.add_state("halt", is_final=True)
        result = machine.process_input(["token"])
        self.assertEqual(1, result.consumed); self.assertEqual((), result.output)
        self.assertIsNone(result.stacks)
        self.assertIsNotNone(result.tapes); self.assertIsNotNone(result.head_positions)

    def test_consumed_semantics_across_nondeterminism_epsilon_and_limits(self):
        nfa = NFA(); nfa.add_state("start"); nfa.add_state("middle")
        nfa.add_transition("start", "middle", "a")
        nfa_result = nfa.process_input("aa")
        self.assertEqual(("a", "a"), nfa_result.input_tokens)
        self.assertEqual(1, nfa_result.consumed)
        self.assertEqual("missing_transition", nfa_result.halt_reason)

        dpda = DPDA(); dpda.add_state("start"); dpda.add_state("after")
        dpda.add_transition("start", "after", "", "|", ["|"])
        dpda_result = dpda.process_input("x")
        self.assertEqual(0, dpda_result.consumed)
        self.assertEqual(1, dpda_result.steps)

        npda = NPDA(max_configurations=1)
        npda.add_state("start"); npda.add_state("accept", is_final=True)
        npda.add_transition("start", "accept", "a", "|", [])
        npda_result = npda.process_input("a")
        self.assertEqual("configuration_limit", npda_result.halt_reason)
        self.assertEqual(0, npda_result.consumed)

        multistack = MultiStackPDA(
            deterministic=False, max_configurations=1)
        multistack.add_state("start"); multistack.add_state("accept", is_final=True)
        multistack.add_transition("start", "accept", "a", {})
        multistack_result = multistack.process_input("a")
        self.assertEqual("configuration_limit", multistack_result.halt_reason)
        self.assertEqual(0, multistack_result.consumed)

        multitape = MultiTapeTuring(); multitape.add_state("halt", is_final=True)
        self.assertEqual(1, multitape.process_input("a").consumed)

    def test_acceptance_mode_values_are_stable(self):
        self.assertEqual(
            {"FINAL_STATE": AcceptanceMode.FINAL_STATE,
             "EMPTY_STACK": AcceptanceMode.EMPTY_STACK,
             "BOTH": AcceptanceMode.BOTH},
            AcceptanceMode.__members__)
        self.assertEqual(
            [AcceptanceMode.FINAL_STATE, AcceptanceMode.EMPTY_STACK,
             AcceptanceMode.BOTH], list(AcceptanceMode))
        self.assertEqual(
            ["final_state", "empty_stack", "both"],
            [mode.value for mode in AcceptanceMode])
        self.assertIs(
            AcceptanceMode.BOTH,
            AcceptanceMode("final_state_and_empty_stack"))
        self.assertNotIn("FINAL_STATE_AND_EMPTY_STACK", AcceptanceMode.__members__)

    def test_acceptance_mode_rejects_non_string_equality_spoofs_typedly(self):
        class LegacyEqualitySpoof:
            def __eq__(self, other):
                return other == "final_state_and_empty_stack"

        spoof = LegacyEqualitySpoof()
        with self.assertRaises(ValueError):
            AcceptanceMode(spoof)
        for machine_type in (DPDA, NPDA, MultiStackPDA):
            with self.subTest(machine=machine_type.__name__, phase="constructor"), self.assertRaises(TransitionValidationError):
                machine_type(acceptance_mode=spoof)

            machine = machine_type()
            machine.add_state("start", is_final=True)
            prior = machine.process_input("")
            prior_mirror = machine.simulation_result
            with self.subTest(machine=machine_type.__name__, phase="process"), self.assertRaises(TransitionValidationError):
                machine.process_input("", acceptance_mode=spoof)
            self.assertIs(prior, machine.last_result)
            self.assertIs(prior_mirror, machine.simulation_result)
            self.assertIs(machine.initial_state, machine.current_state)

    def test_ten_variant_fresh_equal_result_and_mirror_matrix(self):
        for machine in self._ten_variants():
            with self.subTest(machine=machine.type, deterministic=machine.deterministic):
                first = machine.process_input(""); first_mirror = machine.simulation_result
                second = machine.process_input("")
                self.assertEqual(first, second); self.assertIsNot(first, second)
                self.assertIs(second, machine.last_result)
                self.assertIsNot(first_mirror, machine.simulation_result)
                self.assertEqual(
                    {name: getattr(second, name) for name in FIELD_NAMES},
                    machine.simulation_result)
                self.assertEqual(second.accepted, bool(second))
                self.assertIsInstance(second.final_states, tuple)
                self.assertIsInstance(second.input_tokens, tuple)
                self.assertIsInstance(second.output, tuple)
                self.assertIsInstance(second.consumed, int)
                self.assertIsInstance(second.steps, int)
                self.assertEqual(tuple(sorted(set(second.final_states))), second.final_states)
                self.assertEqual((), second.output if machine.type not in {"MOORE", "MEALY"} else ())
                if isinstance(machine, (DPDA, NPDA, MultiStackPDA)):
                    self.assertIsInstance(second.stacks, tuple)
                else:
                    self.assertIsNone(second.stacks)
                if isinstance(machine, (Turing, MultiTapeTuring)):
                    self.assertIsInstance(second.tapes, tuple)
                    self.assertIsInstance(second.head_positions, tuple)
                else:
                    self.assertIsNone(second.tapes)
                    self.assertIsNone(second.head_positions)

    def test_ten_empty_variants_raise_typed_precondition_without_publication(self):
        empty = [
            DFA(), NFA(), MOORE(), MEALY(), DPDA(), NPDA(), Turing(),
            MultiStackPDA(), MultiStackPDA(deterministic=False),
            MultiTapeTuring(),
        ]
        for machine in empty:
            prior = SimulationResult(False, halt_reason="prior")
            prior_mirror = {"prior": True}
            prior_output = {"prior": {"accepted": False}}
            machine.last_result = prior
            machine.simulation_result = prior_mirror
            machine.output = dict(prior_output)
            machine.current_state = object()
            if isinstance(machine, NFA): machine.current_states = {object()}
            if isinstance(machine, (DPDA, NPDA)): machine.stack = ["corrupt"]
            if isinstance(machine, NPDA): machine.current_states = {(object(), ("corrupt",))}
            if isinstance(machine, MultiStackPDA): machine.stacks = [["corrupt"], ["corrupt"]]
            if isinstance(machine, Turing): machine.tape, machine.head_position = ["corrupt"], 0
            if isinstance(machine, MultiTapeTuring):
                machine.tapes, machine.head_positions = [["corrupt"], ["corrupt"]], [0, 0]
            with self.subTest(machine=machine.type), self.assertRaises(StateNotFoundError):
                machine.process_input("")
            self.assertIsNone(machine.current_state)
            self.assertIs(prior, machine.last_result)
            self.assertIs(prior_mirror, machine.simulation_result)
            self.assertEqual(prior_output, machine.output)
            if isinstance(machine, (NFA, NPDA)): self.assertEqual(set(), machine.current_states)
            if isinstance(machine, (DPDA, NPDA)): self.assertEqual(["|"], machine.stack)
            if isinstance(machine, MultiStackPDA): self.assertEqual([["|"], ["|"]], machine.stacks)
            if isinstance(machine, Turing):
                self.assertEqual(["|", "|"], machine.tape); self.assertEqual(1, machine.head_position)
            if isinstance(machine, MultiTapeTuring):
                self.assertEqual([["|", "|"], ["|", "|"]], machine.tapes)
                self.assertEqual([1, 1], machine.head_positions)

    def test_dpda_npda_public_initial_stack_replacement_and_restore(self):
        for cls in (DPDA, NPDA):
            with self.subTest(machine=cls.__name__):
                machine = cls(); machine.add_state("start", is_final=True)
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
                prior_mirror, prior_output = machine.simulation_result, dict(machine.output)
                for invalid in (42, [None], [""], [[]]):
                    machine.initial_stack = invalid
                    with self.subTest(machine=cls.__name__, invalid=invalid), self.assertRaises(TransitionValidationError):
                        machine.process_input("")
                    self.assertEqual(["B"], machine.initial_stack)
                    self.assertEqual(["B"], machine.stack)
                    self.assertIs(machine.initial_state, machine.current_state)
                    if isinstance(machine, NPDA):
                        self.assertEqual({(machine.initial_state, ("B",))}, machine.current_states)
                    self.assertIs(generator_result, machine.last_result)
                    self.assertIs(prior_mirror, machine.simulation_result)
                    self.assertEqual(prior_output, machine.output)

    def test_exact_boolean_public_flags_are_typed_and_atomic(self):
        invalids = (0, 1, None, "false", [], object())
        for machine_type in (DFA, MOORE, MEALY):
            for invalid in invalids:
                with self.subTest(flag="allow_partial", machine=machine_type.__name__, invalid=invalid), self.assertRaises(TransitionValidationError):
                    machine_type(allow_partial=invalid)
        for invalid in (0, 1, None, "true", [], object()):
            machine = DFA()
            with self.subTest(flag="is_final", invalid=invalid), self.assertRaises(TransitionValidationError):
                machine.add_state("state", is_final=invalid)
            self.assertEqual({}, machine.states); self.assertIsNone(machine.initial_state)
        for machine_type in (DPDA, NPDA, MultiStackPDA):
            for invalid in invalids:
                with self.subTest(flag="require_empty_stack", machine=machine_type.__name__, invalid=invalid), self.assertRaises(TransitionValidationError):
                    machine_type(require_empty_stack=invalid)
        for invalid in invalids:
            with self.subTest(flag="deterministic", invalid=invalid), self.assertRaises(TransitionValidationError):
                MultiStackPDA(deterministic=invalid)

    def test_invalid_per_call_empty_stack_flags_reset_and_preserve(self):
        for machine in (DPDA(), NPDA(), MultiStackPDA()):
            machine.add_state("start", is_final=True)
            prior = machine.process_input(""); mirror = machine.simulation_result
            prior_output = dict(machine.output)
            for invalid in (0, 1, "false", [], object()):
                with self.subTest(machine=machine.type, invalid=invalid), self.assertRaises(TransitionValidationError):
                    machine.process_input("", require_empty_stack=invalid)
                self.assertIs(machine.initial_state, machine.current_state)
                self.assertIs(prior, machine.last_result)
                self.assertIs(mirror, machine.simulation_result)
                self.assertEqual(prior_output, machine.output)
                if isinstance(machine, (DPDA, NPDA)): self.assertEqual(machine.initial_stack, machine.stack)
                else: self.assertEqual(machine.initial_stacks, machine.stacks)

    def test_moore_output_hashability_is_typed_and_atomic(self):
        for output in ([], {}, set()):
            machine = MOORE()
            with self.subTest(output=output), self.assertRaises(TransitionValidationError):
                machine.add_state("bad", output=output)
            self.assertEqual({}, machine.states)
            self.assertEqual({"|"}, machine.stack_alphabet)

    def test_simulation_result_defensive_scalar_fields(self):
        for kwargs in (
            {"accepted": 0}, {"accepted": 1},
            {"accepted": False, "halt_reason": None},
            {"accepted": False, "halt_reason": []},
            {"accepted": False, "consumed": None}, {"accepted": False, "consumed": True},
            {"accepted": False, "consumed": 1.5}, {"accepted": False, "consumed": "1"},
            {"accepted": False, "consumed": -1}, {"accepted": False, "steps": True},
            {"accepted": False, "steps": 1.5}, {"accepted": False, "steps": "1"},
            {"accepted": False, "steps": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TransitionValidationError):
                SimulationResult(**kwargs)

    def test_simulation_result_container_field_validation_matrix(self):
        for field_name in ("final_states", "input_tokens", "output", "stacks", "tapes", "head_positions"):
            for invalid in (None, "scalar", 1, 1.5, object()):
                if field_name in {"stacks", "tapes", "head_positions"} and invalid is None:
                    continue
                kwargs = {"accepted": False, field_name: invalid}
                with self.subTest(field=field_name, invalid=invalid), self.assertRaises(TransitionValidationError):
                    SimulationResult(**kwargs)
        for invalid_state in (1, None, [], object(), ""):
            with self.subTest(invalid_state=invalid_state), self.assertRaises(TransitionValidationError):
                SimulationResult(False, final_states=[invalid_state])
        for invalid_token in ([], {}, set(), ""):
            with self.subTest(invalid_token=invalid_token), self.assertRaises(TransitionValidationError):
                SimulationResult(False, input_tokens=[invalid_token])
        for field_name in ("stacks", "tapes"):
            for invalid_inner in (None, 42, 1.5, "bare", object(), True):
                kwargs = {field_name: [invalid_inner]}
                if field_name == "tapes": kwargs["head_positions"] = [0]
                with self.subTest(field=field_name, invalid_inner=invalid_inner), self.assertRaises(TransitionValidationError):
                    SimulationResult(False, **kwargs)
        for invalid_position in (1.5, "1", None, False, -1, object()):
            with self.subTest(invalid_position=invalid_position), self.assertRaises(TransitionValidationError):
                SimulationResult(False, tapes=[["a"]], head_positions=[invalid_position])
        for kwargs in (
            {"accepted": False, "tapes": [["a"]]},
            {"accepted": False, "head_positions": [0]},
            {"accepted": False, "tapes": [["a"]], "head_positions": []},
            {"accepted": False, "tapes": [["a"]], "head_positions": [1]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TransitionValidationError):
                SimulationResult(**kwargs)

    def test_simulation_result_materializes_generators_once(self):
        class OneShot:
            def __init__(self, values): self.values, self.iterations = values, 0
            def __iter__(self):
                self.iterations += 1
                if self.iterations > 1: raise AssertionError("consumed twice")
                return iter(self.values)
        states = OneShot(["a"])
        tokens = OneShot(["i"])
        output = OneShot([["nested"]])
        stack_inner, stacks = OneShot(["|"]), None
        stacks = OneShot([stack_inner])
        tape_inner, tapes = OneShot(["a"]), None
        tapes = OneShot([tape_inner])
        heads = OneShot([0])
        result = SimulationResult(
            True, final_states=states, input_tokens=tokens, consumed=1,
            output=output, stacks=stacks, tapes=tapes, head_positions=heads)
        self.assertEqual(("a",), result.final_states)
        self.assertEqual(("i",), result.input_tokens)
        self.assertEqual((("nested",),), result.output)
        self.assertEqual((("|",),), result.stacks)
        self.assertEqual((("a",),), result.tapes)
        self.assertEqual((0,), result.head_positions)
        self.assertEqual((1,) * 8, tuple(item.iterations for item in (
            states, tokens, output, stacks, stack_inner, tapes, tape_inner, heads)))

    def test_simulation_result_output_mapping_and_set_compatibility(self):
        mapping = SimulationResult(False, output={"b": 2, "a": 1})
        unordered = SimulationResult(False, output={"b", "a"})
        self.assertEqual((("b", 2), ("a", 1)), mapping.output)
        self.assertEqual(("a", "b"), unordered.output)

    def test_simulation_result_structural_mappings_are_typed(self):
        for field_name in ("final_states", "input_tokens", "stacks", "tapes", "head_positions"):
            with self.subTest(field=field_name), self.assertRaises(TransitionValidationError):
                SimulationResult(False, **{field_name: {"bad": "shape"}})

    def test_strict_incomplete_error_is_typed_and_message_stable(self):
        machine = DFA()
        machine.add_state("start")
        machine.add_state("final", is_final=True)
        machine.add_transition("start", "start", "a")
        with self.assertRaisesRegex(
                AutomataValidationError,
                r"Automaton is incomplete:\nState final: a"):
            machine.check_automaton()
        with self.assertRaises(ValueError):
            machine.check_automaton()


if __name__ == "__main__":
    unittest.main()
