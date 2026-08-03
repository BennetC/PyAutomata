import json
import unittest
from unittest.mock import mock_open, patch

from automata.automata_classes import DFA, MEALY, MOORE
from automata.serialize.flaci_template import (
    flaci_template,
    flaci_to_python_template,
)


class TestFlaciStateSerialization(unittest.TestCase):
    @staticmethod
    def _generated_dfa(states):
        payload = {
            "name": "generated",
            "description": "",
            "type": "DEA",
            "automaton": {
                "Alphabet": ["a"],
                "StackAlphabet": ["|"],
                "States": states,
                "allowPartial": True,
            },
        }
        with patch("builtins.open", mock_open(read_data=json.dumps(payload))):
            source = flaci_to_python_template("automaton.json")
        namespace = {}
        exec(source, namespace)
        return namespace["DEA"]

    @staticmethod
    def _generated_nfa(states):
        payload = {
            "name": "generated nfa",
            "description": "ordinary transitions",
            "type": "NEA",
            "automaton": {
                "Alphabet": ["a"],
                "StackAlphabet": ["|"],
                "States": states,
                "allowPartial": True,
            },
        }
        with patch("builtins.open", mock_open(read_data=json.dumps(payload))):
            source = flaci_to_python_template("automaton.json")
        namespace = {}
        exec(source, namespace)
        return namespace["NEA"]

    @staticmethod
    def _generated_mealy(states):
        payload = {
            "name": "generated mealy",
            "description": "label pairs",
            "type": "MEALY",
            "automaton": {
                "Alphabet": ["a", "b", "c"],
                "StackAlphabet": ["|", "one", "two", "three"],
                "States": states,
                "allowPartial": True,
            },
        }
        with patch("builtins.open", mock_open(read_data=json.dumps(payload))):
            source = flaci_to_python_template("automaton.json")
        namespace = {}
        exec(source, namespace)
        return namespace["MEALY"]

    def test_moore_states_are_non_final_and_preserve_output(self):
        moore = MOORE(allow_partial=True)
        moore.add_state("start", output="zero")
        moore.add_state("target", output="one")
        moore.add_transition("start", "target", "a", x=3, y=4)

        exported = flaci_template(moore)
        states = exported["automaton"]["States"]

        self.assertEqual("MOORE", exported["type"])
        self.assertTrue(exported["allowPartial"])
        self.assertEqual([False, False], [state["Final"] for state in states])
        self.assertEqual(["zero", "one"], [state["Output"] for state in states])
        self.assertEqual(["a"], states[0]["Transitions"][0]["Labels"])
        self.assertEqual(
            (3, 4),
            (states[0]["Transitions"][0]["x"],
             states[0]["Transitions"][0]["y"]))

    def test_mealy_states_are_non_final_and_preserve_transition_label(self):
        mealy = MEALY()
        mealy.add_state("start")
        mealy.add_state("target")
        mealy.add_transition(
            "start", "target", "a", output="result", x=5, y=6)

        exported = flaci_template(mealy)
        states = exported["automaton"]["States"]
        transition = states[0]["Transitions"][0]

        self.assertEqual("MEALY", exported["type"])
        self.assertEqual([False, False], [state["Final"] for state in states])
        self.assertEqual([["a", "result"]], transition["Labels"])
        self.assertEqual((5, 6), (transition["x"], transition["y"]))

    def test_dfa_preserves_final_and_non_final_flags(self):
        dfa = DFA()
        dfa.add_state("start")
        dfa.add_state("accept", is_final=True)

        states = flaci_template(dfa)["automaton"]["States"]

        self.assertEqual([False, True], [state["Final"] for state in states])

    def test_generated_dfa_honors_designated_start_state(self):
        states = [
            {
                "ID": 1, "Name": "first", "Final": False,
                "Start": False, "Transitions": [],
            },
            {
                "ID": 2, "Name": "designated", "Final": False,
                "Start": True,
                "Transitions": [{
                    "Source": 2, "Target": 3, "Labels": ["a"],
                    "x": 0, "y": 0,
                }],
            },
            {
                "ID": 3, "Name": "accept", "Final": True,
                "Start": False, "Transitions": [],
            },
        ]

        dfa = self._generated_dfa(states)

        self.assertEqual("designated", dfa.initial_state.name)
        self.assertTrue(dfa.process_input("a").accepted)

    def test_generated_dfa_without_start_keeps_first_state_fallback(self):
        states = [
            {
                "ID": 1, "Name": "first", "Final": False,
                "Transitions": [],
            },
            {
                "ID": 2, "Name": "second", "Final": True,
                "Transitions": [],
            },
        ]

        dfa = self._generated_dfa(states)

        self.assertEqual("first", dfa.initial_state.name)

    def test_generated_nfa_executes_nondeterministic_symbol_branches(self):
        states = [
            {
                "ID": 1, "Name": "unused", "Final": False,
                "Start": False, "Transitions": [],
            },
            {
                "ID": 2, "Name": "start", "Final": False,
                "Start": True,
                "Transitions": [
                    {
                        "Source": 2, "Target": 3, "Labels": ["a"],
                        "x": 1, "y": 2,
                    },
                    {
                        "Source": 2, "Target": 4, "Labels": ["a"],
                        "x": 3, "y": 4,
                    },
                ],
            },
            {
                "ID": 3, "Name": "reject", "Final": False,
                "Start": False, "Transitions": [],
            },
            {
                "ID": 4, "Name": "accept", "Final": True,
                "Start": False, "Transitions": [],
            },
        ]

        nfa = self._generated_nfa(states)
        transitions = nfa.states["start"].transitions["a"]

        self.assertEqual("start", nfa.initial_state.name)
        self.assertEqual({"a"}, nfa.alphabet)
        self.assertTrue(nfa.states["accept"].is_final)
        self.assertEqual(
            ["reject", "accept"],
            [transition.target.name for transition in transitions])
        self.assertEqual(
            [(1, 2), (3, 4)],
            [(transition.x, transition.y) for transition in transitions])
        self.assertTrue(nfa.process_input("a").accepted)

    def test_generated_mealy_decodes_single_and_grouped_label_pairs(self):
        states = [
            {
                "ID": 1, "Name": "unused", "Final": False,
                "Start": False, "Transitions": [],
            },
            {
                "ID": 2, "Name": "start", "Final": False,
                "Start": True,
                "Transitions": [
                    {
                        "Source": 2, "Target": 3,
                        "Labels": [["a", "one"]], "x": 1, "y": 2,
                    },
                    {
                        "Source": 2, "Target": 4,
                        "Labels": [["b", "two"], ["c", "three"]],
                        "x": 3, "y": 4,
                    },
                ],
            },
            {
                "ID": 3, "Name": "single", "Final": False,
                "Start": False, "Transitions": [],
            },
            {
                "ID": 4, "Name": "grouped", "Final": False,
                "Start": False, "Transitions": [],
            },
        ]

        mealy = self._generated_mealy(states)

        self.assertEqual("start", mealy.initial_state.name)
        self.assertEqual(
            ("single", "one", 1, 2),
            (mealy.states["start"].transitions["a"].target.name,
             mealy.states["start"].transitions["a"].output,
             mealy.states["start"].transitions["a"].x,
             mealy.states["start"].transitions["a"].y))
        self.assertEqual(
            [("b", "two"), ("c", "three")],
            [(symbol, mealy.states["start"].transitions[symbol].output)
             for symbol in ("b", "c")])
        self.assertEqual("single", mealy.process_input("a").state)
        self.assertEqual(
            {"output": ["one"], "state": "single"}, mealy.output["a"])
        self.assertEqual("grouped", mealy.process_input("b").state)
        self.assertEqual(
            {"output": ["two"], "state": "grouped"}, mealy.output["b"])


if __name__ == "__main__":
    unittest.main()
