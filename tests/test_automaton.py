import unittest

from automata.automata_classes import DFA, MEALY


class TestTransitionCoordinates(unittest.TestCase):
    @staticmethod
    def _automaton_with_states(automaton):
        automaton.add_state("start")
        automaton.add_state("target", is_final=True)
        return automaton

    def test_scalar_dfa_preserves_non_default_coordinates(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", "a", x=12, y=-7)

        transition = dfa.states["start"].transitions["a"]
        self.assertEqual((12, -7), (transition.x, transition.y))
        self.assertIs(dfa.states["target"], transition.target)

    def test_scalar_mealy_preserves_coordinates_and_output(self):
        mealy = self._automaton_with_states(MEALY())

        mealy.add_transition(
            "start", "target", "a", output="result", x=-3, y=9)

        transition = mealy.states["start"].transitions["a"]
        self.assertEqual((-3, 9), (transition.x, transition.y))
        self.assertEqual("result", transition.output)

    def test_scalar_coordinates_default_to_zero(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", "a")

        transition = dfa.states["start"].transitions["a"]
        self.assertEqual((0, 0), (transition.x, transition.y))

    def test_list_symbols_keep_shared_coordinates(self):
        dfa = self._automaton_with_states(DFA())

        dfa.add_transition("start", "target", ["a", "b"], x=4, y=6)

        for symbol in ("a", "b"):
            transition = dfa.states["start"].transitions[symbol]
            self.assertEqual((4, 6), (transition.x, transition.y))


if __name__ == "__main__":
    unittest.main()
