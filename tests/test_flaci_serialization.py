import copy
from collections.abc import Mapping
from contextlib import redirect_stdout
import io
import json
from numbers import Real
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import Mock, patch

from automata.automata_classes import (
    DFA, DPDA, MEALY, MOORE, NFA, NPDA, MultiStackPDA,
    MultiTapeTuring, Turing,
)
from automata.errors import FlaciValidationError
import automata.serialize as serialize_package
import automata.serialize.serialize_flaci as flaci_module
from automata.serialize import (
    automaton_from_flaci, export_to_flaci, flaci_template,
    load_from_flaci, to_flaci_dict,
)
from automata.state import By
from automata.transition import MappingType
from automata.simulation import AcceptanceMode


def machines():
    result = []
    dfa = DFA("dfa", "desc", True)
    dfa.add_state("s", "id-s"); dfa.add_state("f", 2, True)
    dfa.add_transition("s", "f", "a", x=1, y=2)
    result.append(dfa)
    nfa = NFA("nfa", "desc")
    nfa.add_state("s", 1); nfa.add_state("f", "f", True)
    nfa.add_transition("s", "f", "a", x=3, y=4)
    nfa.add_epsilon_transition("s", "f", x=5, y=6)
    result.append(nfa)
    moore = MOORE("moore", "desc", True)
    moore.add_state("s", 1, output="zero"); moore.add_state("t", 2, output="one")
    moore.add_transition("s", "t", "a", x=7, y=8)
    result.append(moore)
    mealy = MEALY("mealy", "desc", True)
    mealy.add_state("s", 1); mealy.add_state("t", 2)
    mealy.add_transition("s", "t", "a", "out", 9, 10)
    result.append(mealy)
    dpda = DPDA("dpda", "desc", initial_stack=["Z"], bottom_marker="Z")
    dpda.add_state("s", 1); dpda.add_state("f", 2, True)
    dpda.add_transition("s", "f", "a", "Z", ["Z"], x=11, y=12)
    result.append(dpda)
    npda = NPDA("npda", "desc", initial_stack=["Z"], bottom_marker="Z",
                max_configurations=50)
    npda.add_state("s", 1); npda.add_state("f", 2, True)
    npda.add_transition("s", "f", "a", "Z", ["Z"], x=13, y=14)
    result.append(npda)
    tm = Turing("tm", "desc", blank_symbol="_")
    tm.add_state("s", 1); tm.add_state("f", 2, True)
    tm.add_transition("s", "f", "a", "b", "R", x=15, y=16)
    result.append(tm)
    for machine in result:
        for index, state in enumerate(machine.states.values()):
            state.x, state.y, state.radius = index + .25, index + .5, 20 + index
    return result


class TestFlaciSerialization(unittest.TestCase):
    def assert_invalid(self, payload):
        try:
            automaton_from_flaci(payload)
        except Exception as error:
            self.assertIs(type(error), FlaciValidationError)
        else:
            self.fail("Expected exact FlaciValidationError")

    def test_all_seven_machines_round_trip_with_fidelity(self):
        for original in machines():
            with self.subTest(machine=original.type):
                payload = to_flaci_dict(original)
                loaded = automaton_from_flaci(payload)
                self.assertEqual(payload, to_flaci_dict(loaded))
                self.assertEqual(list(original.states), list(loaded.states))
                self.assertEqual([s.id for s in original.states.values()],
                                 [s.id for s in loaded.states.values()])

    def test_representative_behavior_survives(self):
        for machine in machines():
            loaded = automaton_from_flaci(to_flaci_dict(machine))
            if machine.type in {"DFA", "NFA", "DPDA", "NPDA"}:
                self.assertEqual(machine.process_input("a").accepted,
                                 loaded.process_input("a").accepted)
            elif machine.type in {"MOORE", "MEALY"}:
                self.assertEqual(machine.process_input("a").output,
                                 loaded.process_input("a").output)
            else:
                left = machine.process_input("a", max_iterations=4)
                right = loaded.process_input("a", max_iterations=4)
                self.assertEqual((left.accepted, left.tapes),
                                 (right.accepted, right.tapes))

    def test_pure_fresh_repeatable_and_alias(self):
        machine = machines()[0]
        output = io.StringIO()
        with patch.object(Path, "write_text") as write, redirect_stdout(output):
            first = to_flaci_dict(machine); second = to_flaci_dict(machine)
        write.assert_not_called(); self.assertEqual("", output.getvalue())
        self.assertEqual(first, second); self.assertIsNot(first, second)
        first["automaton"]["States"].clear()
        self.assertEqual(2, len(to_flaci_dict(machine)["automaton"]["States"]))
        self.assertEqual(flaci_template(machine), to_flaci_dict(machine))

    def test_explicit_path_utf8_and_bom_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "named.json"
            machine = machines()[0]; machine.name = "Grüße"
            self.assertEqual(path.resolve(), export_to_flaci(machine, path))
            self.assertEqual("Grüße", load_from_flaci(path).name)
            bom = Path(directory) / "bom.json"
            bom.write_text(json.dumps(to_flaci_dict(machine)), encoding="utf-8-sig")
            self.assertEqual("Grüße", load_from_flaci(bom).name)
            self.assertEqual({"named.json", "bom.json"},
                             {item.name for item in Path(directory).iterdir()})

    def test_injection_text_is_inert_data(self):
        marker = "__import__('pathlib').Path('OWNED').write_text('x')"
        machine = machines()[0]; machine.name = marker; machine.description = marker
        loaded = automaton_from_flaci(to_flaci_dict(machine))
        self.assertEqual(marker, loaded.name); self.assertFalse(Path("OWNED").exists())

    def test_unsupported_types_raise_exact_error(self):
        for machine in (MultiStackPDA(), MultiTapeTuring()):
            try:
                to_flaci_dict(machine)
            except Exception as error:
                self.assertIs(type(error), FlaciValidationError)
            else:
                self.fail("Expected exact FlaciValidationError")

    def test_malformed_schema_matrix_is_wrapped(self):
        base = to_flaci_dict(machines()[0])
        mutations = []
        for value in (None, [], "bad"):
            mutations.append(value)
        def changed(fn):
            value = copy.deepcopy(base); fn(value); return value
        mutations += [
            changed(lambda d: d.pop("type")),
            changed(lambda d: d.__setitem__("type", "BAD")),
            changed(lambda d: d.__setitem__("allowPartial", 1)),
            changed(lambda d: d["automaton"].__setitem__("Alphabet", "a")),
            changed(lambda d: d["automaton"].__setitem__("States", [])),
            changed(lambda d: d["automaton"]["States"][0].__setitem__("ID", True)),
            changed(lambda d: d["automaton"]["States"][1].__setitem__("ID", "id-s")),
            changed(lambda d: d["automaton"]["States"][1].__setitem__("Start", True)),
            changed(lambda d: d["automaton"]["States"][0].__setitem__("Final", 0)),
            changed(lambda d: d["automaton"]["States"][0].__setitem__("x", float("nan"))),
            changed(lambda d: d["automaton"]["States"][0]["Transitions"][0].__setitem__("Source", 99)),
            changed(lambda d: d["automaton"]["States"][0]["Transitions"][0].__setitem__("Target", 99)),
            changed(lambda d: d["automaton"]["States"][0]["Transitions"][0].__setitem__("Labels", [[]])),
        ]
        for payload in mutations:
            with self.subTest(payload=payload): self.assert_invalid(payload)

    def test_machine_specific_configuration_validation_and_legacy_defaults(self):
        for machine in machines()[4:]:
            payload = to_flaci_dict(machine)
            body = payload["automaton"]
            for field in ("InitialStack", "BottomMarker", "AcceptanceMode",
                          "MaxConfigurations", "BlankSymbol"):
                body.pop(field, None)
            if machine.type in {"DPDA", "NPDA"}:
                body["StackAlphabet"].append("|")
            elif machine.type == "Turing":
                body["StackAlphabet"].append("|")
            loaded = automaton_from_flaci(payload)
            if loaded.type in {"DPDA", "NPDA"}:
                self.assertEqual(["|"], loaded.initial_stack)
                self.assertFalse(loaded._acceptance_mode_explicit)
                self.assertEqual(
                    AcceptanceMode.FINAL_STATE,
                    loaded._resolve_acceptance_mode(
                        None, loaded.require_empty_stack))
                loaded.require_empty_stack = True
                self.assertEqual(
                    AcceptanceMode.BOTH,
                    loaded._resolve_acceptance_mode(
                        None, loaded.require_empty_stack))
            else:
                self.assertEqual("|", loaded.blank_symbol)

    def test_json_io_and_constructor_errors_are_wrapped(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"; bad.write_text("{", encoding="utf-8")
            for path in (bad, Path(directory) / "missing"):
                try: load_from_flaci(path)
                except Exception as error: self.assertIs(type(error), FlaciValidationError)
                else: self.fail("Expected exact FlaciValidationError")

    def test_complete_required_shapes_identity_flags_and_geometry_matrix(self):
        base = to_flaci_dict(machines()[0])
        cases = []
        def mutate(fn):
            value = copy.deepcopy(base); fn(value); cases.append(value)
        for field in ("name", "description", "type", "automaton"):
            mutate(lambda d, f=field: d.pop(f))
        for field in ("Alphabet", "StackAlphabet", "States"):
            mutate(lambda d, f=field: d["automaton"].pop(f))
        for field, value in (("name", 1), ("description", []), ("automaton", [])):
            mutate(lambda d, f=field, v=value: d.__setitem__(f, v))
        for field, value in (("Alphabet", {}), ("StackAlphabet", "|"), ("States", {})):
            mutate(lambda d, f=field, v=value: d["automaton"].__setitem__(f, v))
        mutate(lambda d: d["automaton"]["States"][0].pop("Transitions"))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Transitions", {}))
        mutate(lambda d: [s.__setitem__("Start", False) for s in d["automaton"]["States"]])
        mutate(lambda d: d["automaton"]["States"][1].__setitem__("Start", True))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Start", 1))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Name", ""))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Name", 1))
        mutate(lambda d: d["automaton"]["States"][1].__setitem__("Name", "s"))
        for bad_id in (True, "", 1.5, None):
            mutate(lambda d, v=bad_id: d["automaton"]["States"][0].__setitem__("ID", v))
        mutate(lambda d: d["automaton"]["States"][1].__setitem__("ID", "id-s"))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Final", 1))
        for field in ("x", "y"):
            for bad in (True, float("nan"), float("inf"), "0"):
                mutate(lambda d, f=field, v=bad: d["automaton"]["States"][0].__setitem__(f, v))
                mutate(lambda d, f=field, v=bad: d["automaton"]["States"][0]["Transitions"][0].__setitem__(f, v))
        mutate(lambda d: d["automaton"]["States"][0].__setitem__("Radius", -1))
        for payload in cases: self.assert_invalid(payload)

    def test_label_schema_cross_fields_duplicates_and_alias_conflicts(self):
        cases = []
        def add(machine, fn):
            payload = to_flaci_dict(machine); fn(payload); cases.append(payload)
        for machine in machines()[:6]:
            add(machine, lambda d: d["automaton"].__setitem__("Alphabet", []))
        add(machines()[2], lambda d: d["automaton"].__setitem__("StackAlphabet", []))
        add(machines()[3], lambda d: d["automaton"].__setitem__("StackAlphabet", ["|"]))
        for machine in machines()[4:6]:
            add(machine, lambda d: d["automaton"].__setitem__("StackAlphabet", []))
            add(machine, lambda d: d["automaton"]["States"][0]["Transitions"][0]["Labels"][0][2].append(""))
            add(machine, lambda d: d["automaton"]["States"][0]["Transitions"][0]["Labels"][0].__setitem__(0, "BAD"))
        add(machines()[6], lambda d: d["automaton"].__setitem__("StackAlphabet", ["_"]))
        add(machines()[6], lambda d: d["automaton"].__setitem__("BlankSymbol", "BAD"))
        for machine in machines():
            payload = to_flaci_dict(machine)
            edge = payload["automaton"]["States"][0]["Transitions"][0]
            edge["Labels"].append(copy.deepcopy(edge["Labels"][0])); cases.append(payload)
        conflict = to_flaci_dict(machines()[0]); conflict["automaton"]["allowPartial"] = False; cases.append(conflict)
        deterministic = to_flaci_dict(machines()[0])
        second_edge = copy.deepcopy(deterministic["automaton"]["States"][0]["Transitions"][0])
        second_edge["x"] += 100
        deterministic["automaton"]["States"][0]["Transitions"].append(second_edge)
        cases.append(deterministic)
        extension_conflict = to_flaci_dict(machines()[5])
        extension_conflict["InitialStack"] = []
        cases.append(extension_conflict)
        same = to_flaci_dict(machines()[0]); same["automaton"]["allowPartial"] = True
        self.assertEqual("DFA", automaton_from_flaci(same).type)
        for payload in cases: self.assert_invalid(payload)

    def test_every_machine_label_container_arity_scalar_and_tm_move(self):
        for machine in machines():
            base = to_flaci_dict(machine)
            edge = base["automaton"]["States"][0]["Transitions"][0]
            bad_values = [None, "label", [], [None]]
            if machine.type in {"MEALY", "DPDA", "NPDA", "Turing"}:
                bad_values += [["one"], ["a", "b", "c", "d"]]
            for bad in bad_values:
                payload = copy.deepcopy(base); payload["automaton"]["States"][0]["Transitions"][0]["Labels"] = bad
                self.assert_invalid(payload)
        tm = to_flaci_dict(machines()[6])
        tm["automaton"]["States"][0]["Transitions"][0]["Labels"][0][2] = "X"
        self.assert_invalid(tm)

    def test_all_extension_values_and_nondefault_fidelity(self):
        for mode in AcceptanceMode:
            for initial, marker in (([], None), (["Z", "A"], "Z")):
                machine = NPDA("p", "d", initial_stack=initial,
                               bottom_marker=marker, acceptance_mode=mode,
                               max_configurations=17)
                machine.stack_alphabet.update({"Z", "A"})
                machine.add_state("s", 1)
                loaded = automaton_from_flaci(to_flaci_dict(machine))
                self.assertEqual(initial, loaded.initial_stack)
                self.assertEqual(marker, loaded.bottom_marker)
                self.assertEqual(mode, loaded.acceptance_mode)
                self.assertEqual(17, loaded.max_configurations)
        invalid = []
        base = to_flaci_dict(machines()[5])
        for field, values in {
            "InitialStack": [None, "Z", [""], [1], ["BAD"]],
            "BottomMarker": [1, "", "BAD"],
            "AcceptanceMode": [None, 1, "bad"],
            "MaxConfigurations": [True, 0, -1, 1.5],
        }.items():
            for value in values:
                payload = copy.deepcopy(base); payload["automaton"][field] = value; invalid.append(payload)
        tm = to_flaci_dict(machines()[6])
        for value in (None, "", 1, "BAD"):
            payload = copy.deepcopy(tm); payload["automaton"]["BlankSymbol"] = value; invalid.append(payload)
        for payload in invalid: self.assert_invalid(payload)

    def test_legacy_acceptance_mode_loads_and_reexports_canonically(self):
        machine = NPDA(acceptance_mode=AcceptanceMode.BOTH)
        machine.add_state("s", is_final=True)
        payload = to_flaci_dict(machine)
        self.assertEqual("both", payload["automaton"]["AcceptanceMode"])
        payload["automaton"]["AcceptanceMode"] = "final_state_and_empty_stack"
        loaded = automaton_from_flaci(payload)
        self.assertIs(AcceptanceMode.BOTH, loaded.acceptance_mode)
        self.assertEqual(
            "both", to_flaci_dict(loaded)["automaton"]["AcceptanceMode"])

    def test_prevalidation_precedes_constructor_and_constructor_is_wrapped(self):
        invalid = to_flaci_dict(machines()[0]); invalid["automaton"]["States"] = []
        constructor = Mock(side_effect=AssertionError("must not be called"))
        with patch.dict(flaci_module._CLASSES, {"DFA": constructor}):
            self.assert_invalid(invalid); constructor.assert_not_called()
        valid = to_flaci_dict(machines()[0])
        constructor = Mock(side_effect=TypeError("constructor defect"))
        with patch.dict(flaci_module._CLASSES, {"DFA": constructor}):
            try: automaton_from_flaci(valid)
            except Exception as error: self.assertIs(type(error), FlaciValidationError)
            else: self.fail("Expected exact FlaciValidationError")
        invalid_push = to_flaci_dict(machines()[5])
        invalid_push["automaton"]["States"][0]["Transitions"][0]["Labels"][0][2] = [""]
        constructor = Mock(side_effect=AssertionError("must not be called"))
        with patch.dict(flaci_module._CLASSES, {"NPDA": constructor}):
            self.assert_invalid(invalid_push)
            constructor.assert_not_called()

    def test_coordinate_api_backward_compatibility_and_fixture_reload(self):
        nfa = NFA(); nfa.add_state("s", 1); nfa.add_state("t", 2)
        nfa.add_epsilon_transition(1, 2, By.ID, 4, 5)
        self.assertEqual((4, 5), tuple((nfa.states["s"].transitions[""][0].x,
                                       nfa.states["s"].transitions[""][0].y)))
        for cls in (DPDA, NPDA):
            pda = cls(); pda.add_state("s", 1); pda.add_state("t", 2)
            pda.add_transition(1, 2, "a", "|", ["|"], By.ID,
                               MappingType.ONE_TO_ONE, 6, 7)
            transition = next(iter(pda.states["s"].transitions.values()))
            if isinstance(transition, list): transition = transition[0]
            self.assertEqual((6, 7), (transition.x, transition.y))
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "fixture.json"; second = Path(directory) / "canonical.json"
            first.write_text(json.dumps(to_flaci_dict(machines()[1])), encoding="utf-8")
            export_to_flaci(load_from_flaci(first), second)
            self.assertEqual(json.loads(first.read_text()), json.loads(second.read_text()))

    def test_tracked_real_fixtures_load_and_canonicalize(self):
        repository = Path(__file__).resolve().parents[1]
        fixtures = (
            ("PalindromeNKA.json", "NPDA", 3, 2913),
            ("Automaton_BinaryAdditionNew(3).json", "Turing", 31, 106),
        )
        for filename, machine_type, state_count, transition_count in fixtures:
            with self.subTest(fixture=filename):
                fixture = repository / "custom_automata" / filename
                loaded = load_from_flaci(fixture)
                actual_transitions = sum(
                    len(value) if isinstance(value, list) else 1
                    for state in loaded.states.values()
                    for value in state.transitions.values())
                self.assertEqual(machine_type, loaded.type)
                self.assertEqual(state_count, len(loaded.states))
                self.assertEqual(transition_count, actual_transitions)
                canonical = to_flaci_dict(loaded)
                self.assertEqual(
                    canonical,
                    to_flaci_dict(automaton_from_flaci(canonical)))

    def test_load_accepts_fresh_mapping_variants_without_io_or_mutation(self):
        class CustomMapping(Mapping):
            def __init__(self, data):
                self.data = data
            def __getitem__(self, key):
                return self.data[key]
            def __iter__(self):
                return iter(self.data)
            def __len__(self):
                return len(self.data)

        payload = to_flaci_dict(machines()[0])
        snapshot = copy.deepcopy(payload)
        variants = (
            payload, MappingProxyType(payload), CustomMapping(payload))
        with patch.object(Path, "read_text",
                          side_effect=AssertionError("mapping load must not read")):
            for source in variants:
                with self.subTest(source_type=type(source).__name__):
                    loaded = load_from_flaci(source)
                    self.assertEqual("DFA", loaded.type)
                    self.assertTrue(loaded.process_input("a"))
        self.assertEqual(snapshot, payload)

    def test_load_pathlike_variants_bom_and_strings_are_paths_only(self):
        class TextPath:
            def __init__(self, path): self.path = path
            def __fspath__(self): return str(self.path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = to_flaci_dict(machines()[0])
            plain = root / "plain.json"
            bom = root / "bom.json"
            plain.write_text(json.dumps(payload), encoding="utf-8")
            bom.write_text(json.dumps(payload), encoding="utf-8-sig")
            for source in (str(plain), TextPath(plain), str(bom), TextPath(bom)):
                with self.subTest(source=source):
                    self.assertEqual("DFA", load_from_flaci(source).type)
            inline = json.dumps(payload)
            with self.assertRaises(FlaciValidationError) as raised:
                load_from_flaci(inline)
            self.assertIsInstance(raised.exception.__cause__, OSError)
            self.assertEqual({plain, bom}, set(root.iterdir()))

    def test_load_rejects_broken_mapping_pathlike_bytes_and_scalars_exactly(self):
        class BrokenMapping(Mapping):
            def __getitem__(self, key): raise RuntimeError("broken mapping")
            def __iter__(self): raise RuntimeError("broken mapping")
            def __len__(self): return 1
        class BrokenPath:
            def __fspath__(self): raise RuntimeError("broken path")
        class BytesPath:
            def __fspath__(self): return b"document.json"

        for source, cause in (
                (BrokenMapping(), RuntimeError), (BrokenPath(), RuntimeError),
                (BytesPath(), TypeError), (b"document.json", None),
                (bytearray(b"document.json"), None), (1, None),
                (1.5, None), (None, None), ([], None)):
            with self.subTest(source_type=type(source).__name__):
                with self.assertRaises(FlaciValidationError) as raised:
                    load_from_flaci(source)
                self.assertIs(type(raised.exception), FlaciValidationError)
                if cause is not None:
                    self.assertIs(type(raised.exception.__cause__), cause)

        class InterruptingMapping(Mapping):
            def __getitem__(self, key): raise KeyboardInterrupt()
            def __iter__(self): raise KeyboardInterrupt()
            def __len__(self): return 1
        class ExitingPath:
            def __fspath__(self): raise SystemExit(7)
        with self.assertRaises(KeyboardInterrupt):
            load_from_flaci(InterruptingMapping())
        with self.assertRaises(SystemExit) as raised:
            load_from_flaci(ExitingPath())
        self.assertEqual(7, raised.exception.code)

    def test_load_bad_file_json_schema_and_construction_are_typed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.json"
            malformed = root / "malformed.json"
            schema = root / "schema.json"
            malformed.write_text("{not-json", encoding="utf-8")
            schema.write_text("{}", encoding="utf-8")
            for source in (missing, malformed, schema):
                with self.subTest(source=source), self.assertRaises(FlaciValidationError):
                    load_from_flaci(source)

        payload = to_flaci_dict(machines()[0])
        constructor = Mock(side_effect=RuntimeError("constructor failure"))
        with patch.dict(flaci_module._CLASSES, {"DFA": constructor}):
            with self.assertRaises(FlaciValidationError) as raised:
                load_from_flaci(payload)
        self.assertIs(type(raised.exception.__cause__), RuntimeError)

    def test_export_missing_parent_is_exact_failure_without_alternate_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "missing-parent" / "explicit.json"
            before = {path.relative_to(root) for path in root.rglob("*")}
            cwd_before = {path.name for path in Path.cwd().iterdir()}
            try:
                export_to_flaci(machines()[0], destination)
            except Exception as error:
                self.assertIs(type(error), FlaciValidationError)
            else:
                self.fail("Expected exact FlaciValidationError")
            self.assertFalse(destination.exists())
            self.assertEqual(before, {path.relative_to(root) for path in root.rglob("*")})
            self.assertEqual(cwd_before, {path.name for path in Path.cwd().iterdir()})

    def test_injection_in_all_data_positions_and_package_surface(self):
        text = "__import__('os').system('echo unsafe')"
        machine = MEALY(text, text, True); machine.add_state(text, "id"); machine.add_state("t", 2)
        machine.add_transition(text, "t", text, text)
        loaded = automaton_from_flaci(to_flaci_dict(machine))
        self.assertEqual((text, text, text), (loaded.name, loaded.description,
                                             next(iter(loaded.alphabet))))
        for name in ("flaci_to_" + "python_template", "flaci_to_" + "python",
                     "automaton_" + "python", "create_" + "file"):
            self.assertFalse(hasattr(serialize_package, name))

    def test_remaining_complete_malformed_field_matrix(self):
        dfa = to_flaci_dict(machines()[0])
        cases = []
        def changed(base, fn):
            payload = copy.deepcopy(base); fn(payload); cases.append(payload)
        for field in ("Alphabet", "StackAlphabet"):
            changed(dfa, lambda d, f=field: d["automaton"].__setitem__(f, [1]))
            changed(dfa, lambda d, f=field: d["automaton"].__setitem__(f, ["a", "a"]))
        changed(dfa, lambda d: d["automaton"]["States"].__setitem__(0, "state"))
        for key in ("ID", "Name", "Final", "Start", "Transitions"):
            changed(dfa, lambda d, k=key: d["automaton"]["States"][0].pop(k))
        changed(dfa, lambda d: d["automaton"]["States"][0]["Transitions"].__setitem__(0, "edge"))
        for key in ("Source", "Target", "Labels"):
            changed(dfa, lambda d, k=key: d["automaton"]["States"][0]["Transitions"][0].pop(k))
        for machine in machines()[2:4]:
            changed(to_flaci_dict(machine),
                    lambda d: d["automaton"]["States"][0].__setitem__("Final", True))
        for bad in (True, "30", float("nan"), float("inf"),
                    float("-inf"), -1):
            changed(dfa, lambda d, v=bad: d["automaton"]["States"][0].__setitem__("Radius", v))
        huge = 10 ** 400
        for target, field in (("state", "x"), ("state", "y"),
                              ("state", "Radius"), ("edge", "x"),
                              ("edge", "y")):
            if target == "state":
                changed(dfa, lambda d, f=field: d["automaton"]["States"][0].__setitem__(f, huge))
            else:
                changed(dfa, lambda d, f=field: d["automaton"]["States"][0]["Transitions"][0].__setitem__(f, huge))
        mealy = to_flaci_dict(machines()[3])
        for index, bad in ((0, 1), (1, 1), (0, None), (1, [])):
            changed(mealy, lambda d, i=index, v=bad:
                    d["automaton"]["States"][0]["Transitions"][0]["Labels"][0].__setitem__(i, v))
        for machine in machines()[4:6]:
            pda = to_flaci_dict(machine)
            for index, bad in ((0, 1), (1, 1), (2, [1]), (2, [""])):
                changed(pda, lambda d, i=index, v=bad:
                        d["automaton"]["States"][0]["Transitions"][0]["Labels"][0].__setitem__(i, v))
        tm = to_flaci_dict(machines()[6])
        for index, bad in ((0, 1), (1, 1), (2, 1), (2, "X")):
            changed(tm, lambda d, i=index, v=bad:
                    d["automaton"]["States"][0]["Transitions"][0]["Labels"][0].__setitem__(i, v))
        ghost = to_flaci_dict(machines()[6])
        ghost["automaton"]["Alphabet"].append("ghost")
        cases.append(ghost)
        for payload in cases:
            self.assert_invalid(payload)

    def test_adversarial_real_isfinite_failure_is_exact_and_chained(self):
        class AdversarialReal:
            def __float__(self):
                raise RuntimeError("adversarial float conversion")

        Real.register(AdversarialReal)
        payload = to_flaci_dict(machines()[0])
        payload["automaton"]["States"][0]["x"] = AdversarialReal()
        try:
            automaton_from_flaci(payload)
        except Exception as error:
            self.assertIs(type(error), FlaciValidationError)
            self.assertIs(type(error.__cause__), RuntimeError)
            self.assertEqual("adversarial float conversion", str(error.__cause__))
        else:
            self.fail("Expected exact FlaciValidationError")


if __name__ == "__main__":
    unittest.main()
