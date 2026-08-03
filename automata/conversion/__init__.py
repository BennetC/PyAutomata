"""Stable public automata-conversion facade."""

from automata.conversion.convert_to_regex import (
    AutomatonToRegexConverter,
    convert_to_regex,
)
from automata.conversion.nfa_to_dfa import create_dfa, subset_construction

__all__ = ["subset_construction", "create_dfa",
           "AutomatonToRegexConverter", "convert_to_regex"]

# Import machinery exposes loaded implementation modules on their package.
# They are deliberately removed so the facade has no accidental public attrs.
globals().pop("nfa_to_dfa", None)
globals().pop("regex_algebra", None)
