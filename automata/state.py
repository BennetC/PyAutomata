import random

from automata.errors import InvalidStateError


def validate_state_identity(name, state_id):
    if not isinstance(name, str) or name == "":
        raise InvalidStateError("State name must be a non-empty string")
    valid_integer_id = isinstance(state_id, int) and not isinstance(state_id, bool)
    valid_string_id = isinstance(state_id, str) and state_id != ""
    if not (valid_integer_id or valid_string_id):
        raise InvalidStateError(
            "State ID must be a non-boolean integer or non-empty string")

class State:
    def __init__(self, name, state_id):
        validate_state_identity(name, state_id)
        self.name = name
        self.id = state_id
        self.transitions = {}
        self.used_symbols = set()
        self.x = random.randint(0, 1000)
        self.y = random.randint(0, 1000)
        self.radius = 30

    def clear(self):
        self.transitions = {}
        self.used_symbols = set()

class AutomatonState(State):
    def __init__(self, name, state_id, is_final=False):
        super().__init__(name, state_id)
        self.is_final = is_final  # Only used by DFA and NFA
        self.epsilon_transitions = {}  # Only used by NFA


    def clear(self):
        self.transitions = {}
        self.used_symbols = set()
        self.is_final = False


class MooreState(State):
    def __init__(self, name, state_id, output=None):
        super().__init__(name, state_id)
        self.output = output  # Only used by Moore machines


class By:
    NAME = 1
    ID = 2
