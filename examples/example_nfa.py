"""NFA example: recognize strings containing the substring ``ab``."""

from automata import NFA


def build_automaton():
    machine = NFA("Contains ab")
    machine.add_state("scan")
    machine.add_state("seen_a")
    machine.add_state("accept", is_final=True)
    machine.add_transition("scan", "scan", ["a", "b"])
    machine.add_transition("scan", "seen_a", "a")
    machine.add_transition("seen_a", "accept", "b")
    machine.add_transition("accept", "accept", ["a", "b"])
    return machine


def main():
    machine = build_automaton()
    for value in ("bbaab", "bbbb"):
        status = "accepted" if machine.process_input(value) else "rejected"
        print(f"NFA {value}: {status}")


if __name__ == "__main__":
    main()
