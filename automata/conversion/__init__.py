"""Stable public automata-conversion facade."""

from automata.conversion.convert_to_regex import (
    AutomatonToRegexConverter,
    convert_to_regex,
)
from automata.conversion.nfa_to_dfa import (
    create_dfa,
    nfa_to_dfa,
    subset_construction,
)

__all__ = ["nfa_to_dfa", "subset_construction", "create_dfa",
           "AutomatonToRegexConverter", "convert_to_regex"]

# Import machinery exposes loaded implementation modules on their package.
# Deliberately imported facade bindings remain public; accidental modules do not.
globals().pop("regex_algebra", None)
