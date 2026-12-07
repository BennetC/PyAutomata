from automata.serialize import load_from_flaci


if __name__ == "__main__":
    automaton = load_from_flaci(
        r"C:\Users\benne\Downloads\Max-Magnor_Automaton_Palindrome.json")
    print(automaton)


