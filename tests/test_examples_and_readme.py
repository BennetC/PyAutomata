import doctest
import importlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest

from automata import (
    DFA, DPDA, MEALY, MOORE, NFA, NPDA, MultiStackPDA,
    MultiTapeTuring, Turing,
)


REPOSITORY = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "example_dfa": "DFA 101010: accepted\nDFA 101011: rejected\n",
    "example_nfa": "NFA bbaab: accepted\nNFA bbbb: rejected\n",
    "example_moore":
        "MOORE 1010101: even,odd,odd,even,even,odd,odd,even\n",
    "example_mealy":
        "MEALY 1010101: odd,odd,even,even,odd,odd,even\n",
    "example_npda": "NPDA aaabbb: accepted\nNPDA aabbb: rejected\n",
}
MACHINE_TYPES = (DFA, NFA, DPDA, NPDA, MOORE, MEALY, Turing,
                 MultiStackPDA, MultiTapeTuring)


def transition_objects(machine):
    result = []
    for state in machine.states.values():
        for value in state.transitions.values():
            result.extend(value if isinstance(value, list) else [value])
    return result


class TestExamplesAndReadme(unittest.TestCase):
    def test_fresh_subprocess_imports_are_completely_inert(self):
        script = """
import importlib, json, pathlib, random, sys
sys.path.insert(0, sys.argv[1])
random.seed(8675309)
expected = random.Random(8675309).randint(0, 1000)
before = sorted(path.name for path in pathlib.Path.cwd().iterdir())
module = importlib.import_module(sys.argv[2])
after = sorted(path.name for path in pathlib.Path.cwd().iterdir())
from automata import DFA, NFA, DPDA, NPDA, MOORE, MEALY, Turing, MultiStackPDA, MultiTapeTuring
types = (DFA, NFA, DPDA, NPDA, MOORE, MEALY, Turing, MultiStackPDA, MultiTapeTuring)
assert not any(isinstance(value, types) for value in vars(module).values())
assert random.randint(0, 1000) == expected
assert before == after
assert callable(module.build_automaton) and callable(module.main)
"""
        for name in EXAMPLES:
            with self.subTest(example=name), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-B", "-I", "-c", script,
                     str(REPOSITORY), f"examples.{name}"], cwd=directory,
                    text=True, capture_output=True)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual("", result.stdout)
                self.assertEqual("", result.stderr)
                self.assertEqual([], list(Path(directory).iterdir()))

    def test_builders_return_fresh_independent_machines(self):
        for name in EXAMPLES:
            with self.subTest(example=name):
                module = importlib.import_module(f"examples.{name}")
                first = module.build_automaton(); second = module.build_automaton()
                self.assertIsNot(first, second)
                self.assertIsNone(first.last_result); self.assertIsNone(second.last_result)
                self.assertIsNot(first.states, second.states)
                self.assertIsNot(first.alphabet, second.alphabet)
                self.assertIsNot(first.stack_alphabet, second.stack_alphabet)
                self.assertFalse({id(value) for value in first.states.values()} &
                                 {id(value) for value in second.states.values()})
                self.assertFalse({id(value) for value in transition_objects(first)} &
                                 {id(value) for value in transition_objects(second)})

    def test_representative_machine_semantics(self):
        dfa = importlib.import_module("examples.example_dfa").build_automaton()
        self.assertTrue(dfa.process_input("101010")); self.assertFalse(dfa.process_input("101011"))
        self.assertFalse(dfa.process_input(""))
        nfa = importlib.import_module("examples.example_nfa").build_automaton()
        self.assertTrue(nfa.process_input("bbaab")); self.assertFalse(nfa.process_input("bbbb"))
        moore = importlib.import_module("examples.example_moore").build_automaton()
        self.assertEqual(("even", "odd", "odd", "even", "even", "odd", "odd", "even"),
                         moore.process_input("1010101").output)
        mealy = importlib.import_module("examples.example_mealy").build_automaton()
        self.assertEqual(("odd", "odd", "even", "even", "odd", "odd", "even"),
                         mealy.process_input("1010101").output)
        npda = importlib.import_module("examples.example_npda").build_automaton()
        self.assertTrue(npda.process_input("aaabbb")); self.assertFalse(npda.process_input("aabbb"))

    def test_clean_cwd_module_execution_has_exact_output_and_no_files(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(REPOSITORY)
        for name, expected in EXAMPLES.items():
            with self.subTest(example=name), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-B", "-m", f"examples.{name}"],
                    cwd=directory, env=environment, text=True, capture_output=True)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(expected, result.stdout)
                self.assertEqual("", result.stderr)
                self.assertEqual([], list(Path(directory).iterdir()))

    def test_example_source_contract_and_single_guards(self):
        banned = re.compile(
            r"automata\.(?:automata_classes|automaton|state|transition|serialize|conversion)")
        for name in EXAMPLES:
            source = (REPOSITORY / "examples" / f"{name}.py").read_text(encoding="utf-8")
            self.assertRegex(source, r"from automata import [A-Z]")
            self.assertNotRegex(source, banned)
            self.assertEqual(1, source.count('if __name__ == "__main__":'))
            self.assertEqual(1, len(re.findall(r"^def build_automaton\(\):", source, re.MULTILINE)))
            self.assertEqual(1, len(re.findall(r"^def main\(\):", source, re.MULTILINE)))
            self.assertNotRegex(source, r"(?:exec\s*\(|automaton_python|create_file|flaci_to_python)")

    def test_readme_doctests(self):
        failures, attempted = doctest.testfile(
            str(REPOSITORY / "README.md"), module_relative=False,
            optionflags=doctest.ELLIPSIS)
        self.assertEqual(0, failures)
        self.assertGreaterEqual(attempted, 20)

    def test_readme_required_contracts_and_banned_claims(self):
        readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
        normalized_readme = " ".join(readme.split())
        required = (
            "Python 3.10+", "python -m pip install .", "DFA", "NFA", "MOORE",
            "MEALY", "DPDA", "NPDA", "MultiStackPDA", "Turing",
            "MultiTapeTuring", "SimulationResult", "last_result", "immutable",
            "multicharacter", "n + 1", "exactly `n`", "AcceptanceMode",
            "AcceptanceMode.BOTH",
            "bottom marker", "max_configurations", "max_iterations",
            "nfa_to_dfa(nfa, allow_partial=False)", "subset_construction",
            "direct compatibility aliases", "allow_partial=True",
            "full non-epsilon alphabet", "single-character", "to_flaci_dict",
            "automaton_from_flaci", "export_to_flaci(automaton, path)",
            "load_from_flaci(source)", "collections.abc.Mapping",
            "os.PathLike[str]", "never treated as inline JSON",
            "UTF-8", "FlaciValidationError",
            "UnsupportedOperationError", "By.NAME", "By.ID", "Push",
            "MappingType.ONE_TO_ONE", "MappingType.ALL_TO_ALL",
            "equal but distinct", "newest completed run", "non-iterable scalar",
            "Successfully completed simulations return immutable",
            "Validation or precondition failures raise typed exceptions",
            "preserve the prior `last_result` and `simulation_result` publication",
            "`final_states` is sorted, unique", "`output` is always an immutable tuple",
            "Tape and head snapshots appear together with equal arity",
            "greatest consumed input index", "greatest depth",
            "one correlated snapshot", "direct tuple of machine stacks",
            "`consumed` equals `len(input_tokens)`",
            "unhashable token", "stack[-1]", "top-first",
            "Push.reversed", "Push.sequential", "Push.stack_symbol",
            "Push.symbol", "pure stateless factories", "mappings are invalid",
            "Every callback invocation returns a fresh list",
            "arbitrary singleton is not logically empty", "require_empty_stack=False",
            "overlapping consuming/epsilon guards", "breadth-first",
            "deterministic and nondeterministic", "initial final state",
            "zero steps", "nonnegative non-boolean", "Left and right tape growth",
            "synchronously", "aggregate step", "re.fullmatch", "empty language",
            "represents epsilon", "seven exact supported types",
            "never produce or execute Python source",
            "python -B -m pytest -p no:cacheprovider -q",
            "python -B -m unittest discover -v",
            "python -B -m doctest README.md",
            "python -B -m examples.example_dfa",
            "python -B -m examples.example_nfa",
            "python -B -m examples.example_moore",
            "python -B -m examples.example_mealy",
            "python -B -m examples.example_npda",
        )
        for phrase in required:
            self.assertIn(phrase, normalized_readme)
        self.assertNotIn("FINAL_STATE_AND_EMPTY_STACK", readme)
        self.assertNotIn("final_state_and_empty_stack", readme)
        self.assertNotRegex(readme, r"automata\.(?:automata_classes|state|transition)")
        self.assertNotRegex(readme, re.compile(
            r"PyPI|pip install PyAutomata|coming soon|visuali[sz]|CONTRIBUTING|LICENSE|"
            r"returns? (?:a )?bool(?:ean)?|automaton_python|create_file|flaci_to_python|"
            r"implicit(?:ly)? export", re.IGNORECASE))
        self.assertNotIn("![", readme)
        self.assertNotIn(
            "Every `process_input` call returns an immutable `SimulationResult`",
            readme)

    def test_push_implementation_has_no_mapping_placeholders(self):
        transition_source = (
            REPOSITORY / "automata" / "transition.py").read_text(
                encoding="utf-8")
        classes_source = (
            REPOSITORY / "automata" / "automata_classes.py").read_text(
                encoding="utf-8")
        for banned in (
                "dict functionality not implemented", "repeat, dict",
                "Union[int, dict]", "MappingType.CUSTOM", "_stack_push"):
            with self.subTest(banned=banned):
                self.assertNotIn(banned, transition_source)
                self.assertNotIn(banned, classes_source)

    def test_flaci_loader_does_not_catch_base_exception(self):
        source = (
            REPOSITORY / "automata" / "serialize" /
            "serialize_flaci.py").read_text(encoding="utf-8")
        self.assertNotIn("except BaseException", source)


if __name__ == "__main__":
    unittest.main()
