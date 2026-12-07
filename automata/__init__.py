"""Stable public facade for PyAutomata."""

from automata.automata_classes import (
    DFA,
    DPDA,
    MEALY,
    MOORE,
    NFA,
    NPDA,
    MultiStackPDA,
    MultiTapeTuring,
    Turing,
)
from automata.conversion.convert_to_regex import (
    AutomatonToRegexConverter,
    convert_to_regex,
)
from automata.conversion.nfa_to_dfa import (
    create_dfa,
    nfa_to_dfa,
    subset_construction,
)
from automata.errors import (
    AutomataError,
    AutomataValidationError,
    DuplicateStateError,
    DuplicateTransitionError,
    FlaciValidationError,
    InputValidationError,
    InvalidSelectorError,
    InvalidStateError,
    StateNotFoundError,
    TransitionValidationError,
    UnsupportedOperationError,
)
from automata.serialize.serialize_flaci import (
    automaton_from_flaci,
    export_to_flaci,
    load_from_flaci,
    to_flaci_dict,
)
from automata.simulation import AcceptanceMode, SimulationResult
from automata.state import By
from automata.transition import MappingType, Push

__all__ = [
    "DFA", "NFA", "DPDA", "NPDA", "MOORE", "MEALY", "Turing",
    "MultiStackPDA", "MultiTapeTuring", "SimulationResult", "AcceptanceMode",
    "By", "Push", "MappingType", "AutomataError", "AutomataValidationError",
    "InvalidStateError", "DuplicateStateError", "StateNotFoundError",
    "InvalidSelectorError", "TransitionValidationError",
    "DuplicateTransitionError", "InputValidationError",
    "UnsupportedOperationError", "FlaciValidationError", "nfa_to_dfa",
    "subset_construction", "create_dfa",
    "AutomatonToRegexConverter", "convert_to_regex", "to_flaci_dict",
    "automaton_from_flaci", "export_to_flaci", "load_from_flaci",
]
