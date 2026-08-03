class AutomataError(Exception):
    """Base class for public PyAutomata errors."""


class AutomataValidationError(AutomataError, ValueError):
    """Base class for validation failures."""


class FlaciValidationError(AutomataValidationError):
    """Raised when FLACI data cannot be safely serialized or loaded."""


class InvalidStateError(AutomataValidationError):
    """Raised when a state name or ID is invalid."""


class DuplicateStateError(AutomataValidationError):
    """Raised when a state name or ID is already present."""


class StateNotFoundError(AutomataValidationError):
    """Raised when a requested state cannot be found."""


class InvalidSelectorError(AutomataValidationError):
    """Raised when a state lookup selector is invalid."""


class TransitionValidationError(AutomataValidationError):
    """Raised when finite-transition fields are invalid."""


class DuplicateTransitionError(AutomataValidationError):
    """Raised when a finite transition duplicates an existing edge."""


class InputValidationError(AutomataValidationError):
    """Raised when simulation input cannot be normalized safely."""


class UnsupportedOperationError(AutomataError):
    """Raised when an operation is undefined for a machine type."""
