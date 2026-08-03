"""Compatibility alias for the safe FLACI serializer."""


def flaci_template(automaton):
    """Return a fresh FLACI dictionary without performing I/O."""
    from automata.serialize.serialize_flaci import to_flaci_dict
    return to_flaci_dict(automaton)
