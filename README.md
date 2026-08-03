# PyAutomata

PyAutomata is a Python 3.10+ library for constructing and simulating finite
automata, transducers, pushdown automata, and Turing machines. The supported
public machines are `DFA`, `NFA`, `MOORE`, `MEALY`, `DPDA`, `NPDA`,
`MultiStackPDA`, `Turing`, and `MultiTapeTuring`.

## Install locally

From a checkout, install the package with:

```console
python -m pip install .
```

All stable objects are imported from the package root:

```py
>>> from automata import DFA, NFA, MOORE
>>> from automata import nfa_to_dfa, to_flaci_dict, automaton_from_flaci

```

The root facade also provides selectors `By.NAME` and `By.ID`, the stack
operation builder `Push`, and `MappingType.ONE_TO_ONE` and
`MappingType.ALL_TO_ALL`. Its stable groups are the nine machines,
`SimulationResult` and `AcceptanceMode`, these three helpers, public errors,
five conversions, and four safe FLACI functions.

## Results and runtime input

Successfully completed simulations return immutable `SimulationResult`
objects. Their `accepted` flag controls truth testing, and the same result is
published as `machine.last_result`. Validation or precondition failures raise
typed exceptions, reset runtime state as defined for the machine, and preserve
the prior `last_result` and `simulation_result` publication. Every run resets
the machine's runtime configuration.
The exact fields are `accepted`, `halt_reason`, `final_states`, `input_tokens`,
`consumed`, `output`, `steps`, `stacks`, `tapes`, and `head_positions`.
`final_states` is sorted, unique, and contains nonempty names. `consumed` is a
strict nonnegative integer no greater than the input-token count. `output` is
always an immutable tuple (empty for non-transducers); only non-applicable
stack, tape, and head-position snapshots are `None`. Tape and head snapshots
appear together with equal arity, and every head position addresses its tape.

Repeated fresh runs can return equal but distinct result objects. `last_result`
is authoritative only for the newest completed run: publishing a result
replaces that reference without mutating older immutable results. Reset and
publication keep public runtime fields aligned with the returned snapshot.

```py
>>> dfa = DFA(allow_partial=True)
>>> dfa.add_state("start")
>>> dfa.add_state("accept", is_final=True)
>>> dfa.add_transition("start", "accept", "go")
>>> result = dfa.process_input(["go"])
>>> (result.accepted, bool(result), result.final_states, result.consumed, result.steps)
(True, True, ('accept',), 1, 1)
>>> result is dfa.last_result
True

```

A string input is consumed one character at a time. Pass any other iterable to
use explicit tokens, including multicharacter tokens as above. Tokens must be
hashable and nonempty; the empty string is reserved for epsilon transitions.
Unknown input symbols produce a rejected result rather than mutating the
declared alphabet.
Passing a non-iterable scalar, an unhashable token, or a runtime empty-string
token raises `InputValidationError`.

## Finite automata and transducers

A DFA has at most one transition per state and symbol. `allow_partial=False`
makes `check_automaton` report missing alphabet transitions. An NFA stores all
branches and supports epsilon edges through `add_epsilon_transition`; it
accepts when any reachable state is final. State and transition coordinates
are optional finite numbers used only as serializable metadata.

Moore outputs include the initial state's output and therefore contain
`n + 1` values for `n` consumed tokens. Mealy outputs belong to transitions
and contain exactly `n` values.

```py
>>> moore = MOORE(allow_partial=True)
>>> moore.add_state("off", output=0)
>>> moore.add_state("on", output=1)
>>> moore.add_transition("off", "on", "toggle")
>>> moore.process_input(["toggle"]).output
(0, 1)

```

## Pushdown automata

`DPDA` and `NPDA` transitions specify an input symbol, a stack guard, and a
list of symbols to push. `None` or `""` is a no-pop guard, an empty input
symbol is epsilon, and an empty push list performs no push after the guarded
pop. Initial stacks and optional bottom markers are restored for every run.
The top is `stack[-1]`, and push lists are top-first: their first item becomes
the new top. A stack is logically empty only when empty or equal to its
configured singleton bottom marker; an arbitrary singleton is not logically
empty. Legacy `require_empty_stack=False` maps to final-state acceptance and
`True` maps to final-state-and-empty-stack acceptance unless an explicit mode
is supplied.
Acceptance is configured with `AcceptanceMode.FINAL_STATE`,
`AcceptanceMode.EMPTY_STACK`, or `AcceptanceMode.BOTH`; a bottom marker by itself is
logically empty. DPDA rejects overlapping deterministic choices. NPDA explores
independent configurations and can bound them with `max_configurations`.
`Push.reversed`, `Push.sequential`, `Push.stack_symbol`, and `Push.symbol` are
pure stateless factories callable on either `Push` or a `Push()` instance.
Their `repeat` is exactly a nonnegative non-boolean integer; zero produces a
fresh empty list and mappings are invalid. Scalar stack tokens, including
multicharacter strings, remain atomic, while a `None` guard contributes no
push token. Every callback invocation returns a fresh list.
DPDA rejects overlapping consuming/epsilon guards and terminates repeated
epsilon configurations rather than cycling forever. NPDA uses breadth-first
exploration, supports all three acceptance modes, and requires a positive
non-boolean `max_configurations` when a limit is supplied.
NPDA acceptance publishes the first accepting BFS configuration. On rejection,
its one diagnostic snapshot is selected by greatest consumed input index,
greatest depth, then state name and stack representation; `final_states`,
`consumed`, `steps`, and `stacks` describe that same configuration.

`MultiStackPDA` applies one guarded push operation per named or indexed stack.
It validates the stack count, initial stacks, bottom markers, deterministic
overlap, acceptance mode, and optional configuration limit. Its result exposes
all final stacks as immutable tuples.
It supports deterministic and nondeterministic operation; nondeterministic
runs breadth-first search independent multi-stack configurations.
Deterministic results expose the direct tuple of machine stacks.
Nondeterministic rejection uses the same greatest-index, greatest-depth,
state/stack tie-break and publishes one correlated snapshot.

## Turing machines

`Turing` transitions read one tape symbol, write one symbol, and move `L`, `R`,
or `N`. The configurable nonempty blank symbol surrounds input; each run starts
with a fresh tape and head. `max_iterations` is a nonnegative bound, and the
result records the tape, head position, step count, and halt reason.
Symbols are validated nonempty hashable values, moves are exactly `L`, `R`, or
`N`, and an initial final state halts immediately with zero steps. Iteration
limits are exact nonnegative non-boolean integers; step counts include only
transitions taken. Left and right tape growth are independent and retain cells.
For Turing machines, `consumed` equals `len(input_tokens)` on every semantic
exit because the normalized input is loaded onto the tape before execution.

`MultiTapeTuring` uses fixed-length read, write, and move vectors matching its
positive `tape_amount`. Runtime input initializes the first tape while the
remaining tapes start blank. Read vectors are deterministic, all heads and
tapes reset per run, and the same iteration bound prevents unbounded execution.
Each transition reads, writes, and moves all tapes synchronously and increments
one aggregate step.

## Conversions

`nfa_to_dfa(nfa, allow_partial=False)` converts an NFA to an equivalent DFA
without mutating the source. By default it builds the reachable total epsilon-
closed subset construction, including the `[]` dead subset only when reachable.
With `allow_partial=True`, empty targets and the dead subset are omitted, the
full non-epsilon alphabet is retained, and the returned DFA has
`allow_partial=True`. `subset_construction` and `create_dfa` are direct
compatibility aliases with the same keyword. `convert_to_regex` and
`AutomatonToRegexConverter` accept only DFA/NFA machines whose symbols are
single-character strings; epsilon is supported only for NFA. A machine with no
final states converts to `None`.
The rendered expression is Python `re.fullmatch` syntax. `None` represents the
empty language, while `''` represents epsilon.

```py
>>> nfa = NFA()
>>> nfa.add_state("start")
>>> nfa.add_state("final", is_final=True)
>>> nfa.add_transition("start", "final", "a")
>>> converted = nfa_to_dfa(nfa)
>>> [nfa.process_input(text).accepted == converted.process_input(text).accepted for text in ("", "a", "aa")]
[True, True, True]

```

## Safe FLACI JSON

The safe APIs are `to_flaci_dict`, `automaton_from_flaci`,
`export_to_flaci(automaton, path)`, and `load_from_flaci(source)`. The load
source may be any `collections.abc.Mapping`, which is materialized without I/O
or mutation, or an explicit `str`/`os.PathLike[str]` file path. Strings are
always paths and are never treated as inline JSON; bytes and other scalar
sources raise `FlaciValidationError`. They support
DFA, NFA, Moore, Mealy, DPDA, NPDA, and single-tape Turing machines. Conversion
validates the complete document before construction and raises
`FlaciValidationError` for mapping materialization, path conversion, file
reading, decoding, JSON, schema, configuration, construction, or unsupported
machine types.
The seven exact supported types are DFA, NFA, Moore, Mealy, DPDA, NPDA, and
single-tape Turing; multi-stack and multi-tape machines are rejected.

Dictionary conversion is pure and returns fresh data. File export requires an
explicit caller path, writes UTF-8 JSON only there, and returns the expanded,
resolved `Path`. Loading accepts UTF-8 and UTF-8 with a byte-order mark. Text in
names, symbols, descriptions, and outputs remains inert JSON data; these APIs
never produce or execute Python source.

```py
>>> payload = to_flaci_dict(nfa)
>>> restored = automaton_from_flaci(payload)
>>> (restored.type, restored.process_input("a").accepted, to_flaci_dict(restored) == payload)
('NFA', True, True)

```

## Public errors

`AutomataError` is the common public base. Validation failures derive from both
`AutomataValidationError` and `ValueError`: `InvalidStateError`,
`DuplicateStateError`, `StateNotFoundError`, `InvalidSelectorError`,
`TransitionValidationError`, `DuplicateTransitionError`,
`InputValidationError`, and `FlaciValidationError`. Undefined machine
operations raise `UnsupportedOperationError`.
The complete error facade is `AutomataError`, `AutomataValidationError`,
`InvalidStateError`, `DuplicateStateError`, `StateNotFoundError`,
`InvalidSelectorError`, `TransitionValidationError`,
`DuplicateTransitionError`, `InputValidationError`,
`UnsupportedOperationError`, and `FlaciValidationError`.

## Run tests and examples

```console
python -B -m pytest -p no:cacheprovider -q
python -B -m unittest discover -v
python -B -m doctest README.md
python -B -m examples.example_dfa
python -B -m examples.example_nfa
python -B -m examples.example_moore
python -B -m examples.example_mealy
python -B -m examples.example_npda
```
