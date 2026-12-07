import unittest

from automata.automata_classes import NFA
from automata.errors import DuplicateTransitionError


class TestNFA(unittest.TestCase):
    def test_transitive_cyclic_epsilon_closure_accepts_empty_input(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("middle")
        nfa.add_state("accept", is_final=True)
        nfa.add_epsilon_transition("start", "middle")
        nfa.add_epsilon_transition("middle", "accept")
        nfa.add_epsilon_transition("accept", "start")

        result = nfa.process_input("")

        self.assertTrue(result.accepted)
        self.assertEqual(("accept", "middle", "start"), result.final_states)
        self.assertNotIn("", nfa.alphabet)

    def test_epsilon_transitions_apply_before_and_after_symbol(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("before")
        nfa.add_state("after")
        nfa.add_state("accept", is_final=True)
        nfa.add_epsilon_transition("start", "before")
        nfa.add_transition("before", "after", "a")
        nfa.add_epsilon_transition("after", "accept")

        self.assertTrue(nfa.process_input("a").accepted)

    def test_rejects_when_no_accepting_path_exists(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("reachable")
        nfa.add_state("accept", is_final=True)
        nfa.add_epsilon_transition("start", "reachable")
        nfa.add_transition("reachable", "reachable", "a")

        self.assertFalse(nfa.process_input("a").accepted)
        self.assertFalse(nfa.process_input("b").accepted)

    def test_ordinary_nondeterminism_accepts_if_any_branch_accepts(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("reject")
        nfa.add_state("accept", is_final=True)
        nfa.add_transition("start", "reject", "a")
        nfa.add_transition("start", "accept", "a")

        accepted = nfa.process_input("a")
        rejected = nfa.process_input("aa")

        self.assertTrue(accepted.accepted)
        self.assertEqual(("accept", "reject"), accepted.final_states)
        self.assertFalse(rejected.accepted)

    def test_exact_duplicate_edge_is_rejected_without_losing_branching(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("left", is_final=True)
        nfa.add_state("right", is_final=True)
        nfa.add_transition("start", "left", "a")
        nfa.add_transition("start", "right", "a")

        with self.assertRaises(DuplicateTransitionError):
            nfa.add_transition("start", "left", "a")

        transitions = nfa.states["start"].transitions["a"]
        self.assertEqual(
            ["left", "right"],
            [transition.target.name for transition in transitions])
        self.assertEqual({"a"}, nfa.alphabet)
        self.assertTrue(nfa.process_input("a").accepted)

    def test_multicharacter_token_iterable_uses_exact_alphabet_member(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("accept", is_final=True)
        nfa.add_transition("start", "accept", "token")

        result = nfa.process_input(iter(["token"]))

        self.assertTrue(result.accepted)
        self.assertEqual(("accept",), result.final_states)
        self.assertIn(("token",), nfa.output)

    def test_epsilon_exact_duplicate_is_typed_and_atomic(self):
        nfa = NFA()
        nfa.add_state("start")
        nfa.add_state("left")
        nfa.add_state("right")
        nfa.add_epsilon_transition("start", "left")
        transition = nfa.states["start"].transitions[""][0]

        with self.assertRaises(DuplicateTransitionError):
            nfa.add_epsilon_transition("start", "left")

        self.assertEqual([transition], nfa.states["start"].transitions[""])
        self.assertEqual(set(), nfa.alphabet)
        self.assertEqual(set(), nfa.states["start"].used_symbols)

        nfa.add_epsilon_transition("start", "right")
        self.assertEqual(
            ["left", "right"],
            [edge.target.name
             for edge in nfa.states["start"].transitions[""]])
        self.assertEqual(set(), nfa.alphabet)
        self.assertEqual(set(), nfa.states["start"].used_symbols)


if __name__ == "__main__":
    unittest.main()
