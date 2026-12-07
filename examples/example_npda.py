"""NPDA example: recognize ``a^n b^n`` for positive ``n``."""

from automata import NPDA


def build_automaton():
    machine = NPDA("a^n b^n", initial_stack=["Z"], bottom_marker="Z")
    machine.add_state("push")
    machine.add_state("pop")
    machine.add_state("accept", is_final=True)
    machine.add_transition("push", "push", "a", None, ["A"])
    machine.add_transition("push", "pop", "b", "A", [])
    machine.add_transition("pop", "pop", "b", "A", [])
    machine.add_transition("pop", "accept", "", "Z", ["Z"])
    return machine


def main():
    machine = build_automaton()
    for value in ("aaabbb", "aabbb"):
        status = "accepted" if machine.process_input(value) else "rejected"
        print(f"NPDA {value}: {status}")


if __name__ == "__main__":
    main()
