from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import List, Union, Callable, Tuple, Dict

from automata.state import State


class Transition:
    def __init__(self, symbol, source, target, x=0, y=0):
        self.symbol = symbol
        self.source = source
        self.target = target
        self.x = x
        self.y = y

class MealyTransition(Transition):
    def __init__(self, symbol, source, target, output, x=0, y=0):
        super().__init__(symbol, source, target, x, y)
        self.output = output # Only used by Mealy machines


@dataclass
class PDATransition(Transition):
    """Transition class for PDAs with stack operations"""
    stack_symbol: str  # Symbol to read from stack
    stack_push: List[str]  # Symbols to push onto stack (an empty list means no push)

    def __init__(self, symbol: str, source: 'State', target: 'State',
                 stack_symbol: str, stack_push: List[str], x: int = 0, y: int = 0):
        super().__init__(symbol, source, target, x, y)
        self.stack_symbol = stack_symbol
        self.stack_push = stack_push


@dataclass
class TuringTransition(Transition):
    """Transition class for Turing machines"""
    tape_symbol: str  # Symbol to read from tape
    tape_write: str  # Symbol to write to tape
    move: str  # Move tape head (L, R, or N for None)

    def __init__(self, source: 'State', target: 'State',
                 tape_symbol: str, tape_write: str, move: str, x: int = 0, y: int = 0):
        super().__init__(tape_symbol, source, target, x, y)
        self.tape_symbol = tape_symbol
        self.tape_write = tape_write
        self.move = move


@dataclass
class MultiStackPDATransition(Transition):
    """Transition class for PDAs with multiple stack operations"""
    stack_operations: Dict[str, List[str]]

    def __init__(self, symbol: str, source: 'State', target: 'State',
                 stack_operations: Dict,
                 x: int = 0, y: int = 0):
        """
        Initialize a multi-stack PDA transition

        Args:
            symbol: Input symbol triggering the transition
            source: Source state
            target: Target state
            stack_symbols: Dict[stack_name, pop_symbol] or List[List[pop_symbols]]
            stack_pushes: Dict[stack_name, push_symbols] or List[List[push_symbols]]
            x: X coordinate for visualization (optional)
            y: Y coordinate for visualization (optional)
        """
        super().__init__(symbol, source, target, x, y)
        self.stack_operations = MappingProxyType({
            index: (guard, tuple(push))
            for index, (guard, push) in sorted(stack_operations.items())
        })


@dataclass
class MultiTapeTuringTransition(Transition):
    """A transition whose read, write, and move vectors are immutable."""

    def __init__(self, source, target, tape_symbols, tape_writes, moves,
                 x=0, y=0):
        tape_symbols = tuple(tape_symbols)
        super().__init__(tape_symbols, source, target, x, y)
        self.tape_symbols = tape_symbols
        self.tape_writes = tuple(tape_writes)
        self.moves = tuple(moves)



class Push:
    """
    Class representing a push operation in a PDA transition
    Makes more complex push operations easier to handle and create
    """

    @staticmethod
    def _validate_repeat(repeat):
        if type(repeat) is not int or repeat < 0:
            from automata.errors import TransitionValidationError
            raise TransitionValidationError(
                "Push repeat must be a nonnegative non-bool integer")
        return repeat

    @staticmethod
    def _tokens(value, omit_none=False):
        if omit_none and value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    @staticmethod
    def reversed(repeat=1) -> Tuple[Callable[..., any], int]:
        Push._validate_repeat(repeat)
        return Push._reversed, repeat

    @staticmethod
    def _reversed(repeat, symbols, stack_symbols):
        repeat = Push._validate_repeat(repeat)
        values = (Push._tokens(symbols) +
                  Push._tokens(stack_symbols, omit_none=True))
        return list(reversed(values)) * repeat

    @staticmethod
    def sequential(repeat=1) -> Tuple[Callable[..., any], int]:
        Push._validate_repeat(repeat)
        return Push._sequential, repeat

    @staticmethod
    def _sequential(repeat, symbols, stack_symbols):
        repeat = Push._validate_repeat(repeat)
        return (Push._tokens(symbols) +
                Push._tokens(stack_symbols, omit_none=True)) * repeat

    @staticmethod
    def stack_symbol(repeat=1) -> Tuple[Callable[..., any], int]:
        Push._validate_repeat(repeat)
        return Push._stack_symbol, repeat

    @staticmethod
    def _stack_symbol(repeat, symbols, stack_symbols):
        repeat = Push._validate_repeat(repeat)
        return Push._tokens(stack_symbols, omit_none=True) * repeat

    @staticmethod
    def symbol(repeat=1) -> Tuple[Callable[..., any], int]:
        Push._validate_repeat(repeat)
        return Push._symbol, repeat

    @staticmethod
    def _symbol(repeat, symbols, stack_symbols):
        repeat = Push._validate_repeat(repeat)
        return Push._tokens(symbols) * repeat


class MappingType(Enum):
    ALL_TO_ALL = "all_to_all"
    ONE_TO_ONE = "one_to_one"
