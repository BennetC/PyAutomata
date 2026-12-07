"""Mealy example: report parity after every consumed token."""

from automata import MEALY


def build_automaton():
    machine = MEALY("Parity outputs")
    machine.add_state("even")
    machine.add_state("odd")
    machine.add_transition("even", "even", "0", "even")
    machine.add_transition("even", "odd", "1", "odd")
    machine.add_transition("odd", "odd", "0", "odd")
    machine.add_transition("odd", "even", "1", "even")
    return machine


def main():
    value = "1010101"
    result = build_automaton().process_input(value)
    print(f"MEALY {value}: {','.join(result.output)}")


if __name__ == "__main__":
    main()
