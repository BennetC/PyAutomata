"""DFA example: recognize binary strings ending in zero."""

from automata import DFA


def build_automaton():
    machine = DFA("Binary ending in zero", allow_partial=False)
    machine.add_state("not_zero")
    machine.add_state("ends_zero", is_final=True)
    machine.add_transition("not_zero", "ends_zero", "0")
    machine.add_transition("not_zero", "not_zero", "1")
    machine.add_transition("ends_zero", "ends_zero", "0")
    machine.add_transition("ends_zero", "not_zero", "1")
    return machine


def main():
    machine = build_automaton()
    for value in ("101010", "101011"):
        status = "accepted" if machine.process_input(value) else "rejected"
        print(f"DFA {value}: {status}")


if __name__ == "__main__":
    main()
