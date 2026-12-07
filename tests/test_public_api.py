import contextlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import automata
from automata import *  # noqa: F403


ROOT_NAMES = [
    "DFA", "NFA", "DPDA", "NPDA", "MOORE", "MEALY", "Turing",
    "MultiStackPDA", "MultiTapeTuring", "SimulationResult", "AcceptanceMode",
    "By", "Push", "MappingType", "AutomataError", "AutomataValidationError",
    "InvalidStateError", "DuplicateStateError", "StateNotFoundError",
    "InvalidSelectorError", "TransitionValidationError",
    "DuplicateTransitionError", "InputValidationError",
    "UnsupportedOperationError", "FlaciValidationError", "nfa_to_dfa",
    "subset_construction", "create_dfa",
    "AutomatonToRegexConverter", "convert_to_regex", "to_flaci_dict",
    "automaton_from_flaci", "export_to_flaci", "load_from_flaci",
]
CONVERSION_NAMES = ["nfa_to_dfa", "subset_construction", "create_dfa",
                    "AutomatonToRegexConverter", "convert_to_regex"]
SERIALIZE_NAMES = ["to_flaci_dict", "automaton_from_flaci",
                   "export_to_flaci", "load_from_flaci"]


class TestPublicApi(unittest.TestCase):
    def test_exact_root_all_and_star_surface(self):
        self.assertEqual(ROOT_NAMES, automata.__all__)
        imported = {name: globals()[name] for name in ROOT_NAMES}
        self.assertEqual(set(ROOT_NAMES), set(imported))
        for name, value in imported.items():
            self.assertIs(value, getattr(automata, name))

    def test_defining_module_object_identities(self):
        modules = {
            "automata.automata_classes": ROOT_NAMES[:9],
            "automata.simulation": ["SimulationResult", "AcceptanceMode"],
            "automata.state": ["By"],
            "automata.transition": ["Push", "MappingType"],
            "automata.errors": ROOT_NAMES[14:25],
            "automata.conversion.nfa_to_dfa": ROOT_NAMES[25:28],
            "automata.conversion.convert_to_regex": ROOT_NAMES[28:30],
            "automata.serialize.serialize_flaci": ROOT_NAMES[30:34],
        }
        for module_name, names in modules.items():
            module = importlib.import_module(module_name)
            for name in names:
                self.assertIs(getattr(automata, name), getattr(module, name))

    def test_error_inheritance(self):
        validation_errors = (
            FlaciValidationError, InvalidStateError, DuplicateStateError,
            StateNotFoundError, InvalidSelectorError, TransitionValidationError,
            DuplicateTransitionError, InputValidationError,
        )
        for error in validation_errors:
            self.assertTrue(issubclass(error, AutomataValidationError))
            self.assertTrue(issubclass(error, ValueError))
        self.assertTrue(issubclass(AutomataValidationError, AutomataError))
        self.assertTrue(issubclass(UnsupportedOperationError, AutomataError))

    def test_exact_mapping_type_surface(self):
        self.assertEqual(
            {"ALL_TO_ALL": MappingType.ALL_TO_ALL,
             "ONE_TO_ONE": MappingType.ONE_TO_ONE},
            MappingType.__members__)
        self.assertEqual(
            [MappingType.ALL_TO_ALL, MappingType.ONE_TO_ONE],
            list(MappingType))
        self.assertEqual(
            ["all_to_all", "one_to_one"],
            [mode.value for mode in MappingType])
        self.assertNotIn("CUSTOM", MappingType.__members__)

    def test_turing_rejects_class_and_equality_forged_mapping_atomically(self):
        class MappingForge:
            @property
            def __class__(self):
                return MappingType

            def __eq__(self, other):
                return True

        machine = Turing()
        machine.add_state("start")
        machine.add_state("target")
        start = machine.states["start"]
        alphabet = set(machine.alphabet)
        stack_alphabet = set(machine.stack_alphabet)
        with self.assertRaises(TransitionValidationError):
            machine.add_transition(
                "start", "target", "a", "b", "N",
                mapping_type=MappingForge())
        self.assertEqual({}, start.transitions)
        self.assertEqual(set(), start.used_symbols)
        self.assertEqual(alphabet, machine.alphabet)
        self.assertEqual(stack_alphabet, machine.stack_alphabet)

    def test_forbidden_root_attributes_are_absent(self):
        forbidden = (
            "Automaton", "State", "AutomatonState", "MooreState",
            "Transition", "MealyTransition", "PDATransition",
            "TuringTransition", "Regex", "RegexExpression", "flaci_template",
            "flaci_to_" + "python", "flaci_to_" + "python_template",
            "automaton_" + "python", "create_" + "file",
        )
        for name in forbidden:
            self.assertFalse(hasattr(automata, name), name)

    def test_exact_subpackage_facades(self):
        conversion = importlib.import_module("automata.conversion")
        serialize = importlib.import_module("automata.serialize")
        self.assertEqual(CONVERSION_NAMES, conversion.__all__)
        self.assertEqual(SERIALIZE_NAMES, serialize.__all__)
        for package, names in ((conversion, CONVERSION_NAMES),
                               (serialize, SERIALIZE_NAMES)):
            namespace = {}
            exec(f"from {package.__name__} import *", {}, namespace)
            self.assertEqual(set(names), set(namespace))
            for name in names:
                self.assertIs(getattr(package, name), getattr(automata, name))
        conversion_module = importlib.import_module(
            "automata.conversion.nfa_to_dfa")
        self.assertIs(automata.nfa_to_dfa, conversion_module.nfa_to_dfa)
        self.assertIs(automata.nfa_to_dfa, conversion.nfa_to_dfa)
        self.assertTrue(callable(automata.nfa_to_dfa))
        self.assertFalse(hasattr(automata.nfa_to_dfa, "nfa_to_dfa"))

    def test_cold_import_orders_are_silent_and_side_effect_free(self):
        repository = Path(__file__).resolve().parents[1]
        orders = (
            ("automata", "automata.conversion", "automata.serialize"),
            ("automata.serialize", "automata.conversion", "automata"),
            ("automata.conversion", "automata", "automata.serialize"),
        )
        script = textwrap.dedent("""
            import importlib, json, pathlib, sys
            before = sorted(p.name for p in pathlib.Path.cwd().iterdir())
            for name in json.loads(sys.argv[1]): importlib.import_module(name)
            after = sorted(p.name for p in pathlib.Path.cwd().iterdir())
            assert before == after
        """)
        with tempfile.TemporaryDirectory() as directory:
            for order in orders:
                result = subprocess.run(
                    [sys.executable, "-B", "-I", "-c", script,
                     json.dumps(order)], cwd=directory,
                    env={**dict(__import__("os").environ),
                         "PYTHONPATH": str(repository)},
                    text=True, capture_output=True)
                # -I ignores PYTHONPATH, so expose the source explicitly in code.
                if result.returncode:
                    explicit = "import sys;sys.path.insert(0," + repr(str(repository)) + ");" + script
                    result = subprocess.run(
                        [sys.executable, "-B", "-I", "-c", explicit,
                         json.dumps(order)], cwd=directory,
                        text=True, capture_output=True)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual("", result.stdout)
                self.assertEqual("", result.stderr)

    def test_isolated_temporary_source_install_and_smoke(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"; target = root / "target"; outside = root / "outside"
            source.mkdir(); target.mkdir(); outside.mkdir()
            shutil.copy2(repository / "pyproject.toml", source / "pyproject.toml")
            shutil.copy2(repository / "README.md", source / "README.md")
            shutil.copytree(repository / "automata", source / "automata",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for excluded in ("tests", "examples", "custom_automata", "docs"):
                sentinel = source / excluded
                sentinel.mkdir()
                (sentinel / "__init__.py").write_text(
                    "SENTINEL = 'must not be installed'\n", encoding="utf-8")
                (sentinel / "excluded.txt").write_text(
                    "must not be installed\n", encoding="utf-8")
            install = subprocess.run(
                [sys.executable, "-B", "-m", "pip", "install", "--no-deps",
                 "--no-build-isolation", "--target", str(target), str(source)],
                cwd=outside, text=True, capture_output=True)
            self.assertEqual(0, install.returncode, install.stderr)
            smoke = textwrap.dedent(f"""
                import importlib.metadata, pathlib, sys
                sys.path.insert(0, {str(target)!r})
                import automata
                assert pathlib.Path(automata.__file__).resolve().is_relative_to(pathlib.Path({str(target)!r}).resolve())
                d = automata.DFA(allow_partial=True); d.add_state('s'); d.add_state('f', is_final=True); d.add_transition('s','f','a')
                assert d.process_input('a').accepted
                n = automata.NFA(); n.add_state('s'); n.add_state('f', is_final=True); n.add_transition('s','f','a')
                assert automata.nfa_to_dfa(n).process_input('a').accepted
                assert automata.nfa_to_dfa is automata.subset_construction is automata.create_dfa
                assert automata.convert_to_regex(d)
                payload = automata.to_flaci_dict(d)
                assert automata.automaton_from_flaci(payload).process_input('a').accepted
                assert automata.load_from_flaci(payload).process_input('a').accepted
                distributions = [
                    item for item in importlib.metadata.distributions(path=[{str(target)!r}])
                    if item.metadata['Name'] == 'PyAutomata'
                ]
                assert len(distributions) == 1
                distribution = distributions[0]
                assert pathlib.Path(distribution._path).resolve().is_relative_to(pathlib.Path({str(target)!r}).resolve())
                assert distribution.metadata['Name'] == 'PyAutomata'
                assert distribution.metadata['Version'] == '0.1.0'
                assert distribution.metadata['Requires-Python'] == '>=3.10'
                assert distribution.metadata.get_all('Requires-Dist') in (None, [])
                assert distribution.metadata['Description-Content-Type'] == 'text/markdown'
                assert '# PyAutomata' in distribution.read_text('METADATA')
            """)
            result = subprocess.run([sys.executable, "-B", "-I", "-c", smoke],
                                    cwd=outside, text=True, capture_output=True)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("", result.stdout); self.assertEqual("", result.stderr)
            installed = {path.name for path in target.iterdir()}
            self.assertIn("automata", installed)
            self.assertFalse({"tests", "examples", "custom_automata", "docs"} & installed)
            for excluded in ("tests", "examples", "custom_automata", "docs"):
                self.assertFalse(any(path.name == excluded
                                     for path in target.rglob("*")))
            packaged_sources = {
                path.relative_to(target / "automata").as_posix()
                for path in (target / "automata").rglob("*.py")}
            self.assertIn("__init__.py", packaged_sources)
            self.assertTrue(any(path.startswith("conversion/")
                                for path in packaged_sources))
            self.assertTrue(any(path.startswith("serialize/")
                                for path in packaged_sources))


if __name__ == "__main__":
    unittest.main()
