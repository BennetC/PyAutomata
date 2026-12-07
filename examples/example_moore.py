"""Moore example: report parity after the initial state and every token."""

from automata import MOORE


def build_automaton():
    machine = MOORE("Parity outputs")
    machine.add_state("even", output="even")
    machine.add_state("odd", output="odd")
    machine.add_transition("even", "even", "0")
    machine.add_transition("even", "odd", "1")
    machine.add_transition("odd", "odd", "0")
    machine.add_transition("odd", "even", "1")
    return machine


def main():
    value = "1010101"
    result = build_automaton().process_input(value)
    print(f"MOORE {value}: {','.join(result.output)}")


if __name__ == "__main__":
    main()
