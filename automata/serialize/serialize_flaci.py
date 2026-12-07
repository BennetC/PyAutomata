"""Safe, data-only FLACI JSON serialization."""

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
import json
import math
from numbers import Real
import os
from pathlib import Path

from automata.automata_classes import DFA, DPDA, MEALY, MOORE, NFA, NPDA, Turing
from automata.errors import FlaciValidationError
from automata.simulation import AcceptanceMode
from automata.state import By


_TO_FLACI = {"DFA": "DEA", "NFA": "NEA", "MEALY": "MEALY",
             "MOORE": "MOORE", "DPDA": "DKA", "NPDA": "NKA",
             "Turing": "TM"}
_FROM_FLACI = {value: key for key, value in _TO_FLACI.items()}
_CLASSES = {"DFA": DFA, "NFA": NFA, "MEALY": MEALY, "MOORE": MOORE,
            "DPDA": DPDA, "NPDA": NPDA, "Turing": Turing}


def _fail(message, error=None):
    exception = FlaciValidationError(message)
    if error is None:
        raise exception
    raise exception from error


def _finite_number(value, field):
    if not isinstance(value, Real) or isinstance(value, bool):
        _fail(f"{field} must be a finite number")
    try:
        finite = math.isfinite(value)
    except Exception as error:
        _fail(f"{field} must be a finite number", error)
    if not finite:
        _fail(f"{field} must be a finite number")
    return value


def _scalar(value, field, *, nonempty=False):
    if not isinstance(value, str) or (nonempty and value == ""):
        _fail(f"{field} must be {'a non-empty ' if nonempty else ''}string")
    return value


def _string_list(value, field, *, unique=True):
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        _fail(f"{field} must be a list of strings")
    if unique and len(value) != len(set(value)):
        _fail(f"{field} must not contain duplicates")
    return list(value)


_MISSING = object()


def _canonical_field(document, body, field, default=_MISSING):
    """Read a canonical body field and reject conflicting legacy root aliases."""
    root_value = document.get(field, _MISSING)
    body_value = body.get(field, _MISSING)
    if root_value is not _MISSING and body_value is not _MISSING:
        if (type(root_value) is not type(body_value)
                or root_value != body_value):
            _fail(f"Conflicting root and automaton {field} values")
    if body_value is not _MISSING:
        return body_value, True
    if root_value is not _MISSING:
        return root_value, True
    if default is _MISSING:
        _fail(f"automaton is missing {field}")
    return default, False


def _transition_values(state):
    for transitions in state.transitions.values():
        if isinstance(transitions, list):
            yield from transitions
        else:
            yield transitions


def _labels(machine_type, transition):
    if machine_type == "MEALY":
        return [transition.symbol, transition.output]
    if machine_type in {"DPDA", "NPDA"}:
        guard = "" if transition.stack_symbol is None else transition.stack_symbol
        return [guard, transition.symbol, list(transition.stack_push)]
    if machine_type == "Turing":
        return [transition.tape_symbol, transition.tape_write, transition.move]
    return transition.symbol


def to_flaci_dict(automaton):
    """Convert one supported automaton to a fresh FLACI-compatible dictionary."""
    machine_type = getattr(automaton, "type", None)
    expected = _CLASSES.get(machine_type)
    if expected is None or not isinstance(automaton, expected):
        _fail(f"Unsupported automaton type: {machine_type!r}")
    try:
        states = []
        for state in automaton.states.values():
            grouped = OrderedDict()
            for transition in _transition_values(state):
                key = (transition.target.id, transition.x, transition.y)
                grouped.setdefault(key, []).append(_labels(machine_type, transition))
            transitions = [
                {"Source": state.id, "Target": target, "x": x, "y": y,
                 "Labels": labels}
                for (target, x, y), labels in grouped.items()
            ]
            item = {"ID": state.id, "Name": state.name,
                    "x": state.x, "y": state.y, "Radius": state.radius,
                    "Final": (state.is_final if machine_type not in {"MOORE", "MEALY"}
                              else False),
                    "Start": state is automaton.initial_state,
                    "Transitions": transitions}
            if machine_type == "MOORE":
                item["Output"] = state.output
            states.append(item)
        body = {"Alphabet": sorted(automaton.alphabet),
                "StackAlphabet": sorted(automaton.stack_alphabet),
                "States": states, "acceptCache": [], "lastInputs": [],
                "simulationInput": deepcopy(automaton.inputs[0]) if automaton.inputs else []}
        if machine_type in {"DPDA", "NPDA"}:
            body.update({"InitialStack": list(automaton.initial_stack),
                         "BottomMarker": automaton.bottom_marker,
                         "AcceptanceMode": automaton.acceptance_mode.value})
            if machine_type == "NPDA":
                body["MaxConfigurations"] = automaton.max_configurations
        if machine_type == "Turing":
            body["BlankSymbol"] = automaton.blank_symbol
        result = {"name": automaton.name, "description": automaton.description,
                  "type": _TO_FLACI[machine_type],
                  "allowPartial": automaton.allow_partial,
                  "automaton": body}
        # Prove that every emitted value is JSON data before returning it.
        json.dumps(result, allow_nan=False)
        _validated_document(result)
        return deepcopy(result)
    except FlaciValidationError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        _fail("Automaton contains data that FLACI cannot represent", error)


def _validated_document(document):
    if not isinstance(document, dict):
        _fail("FLACI document must be an object")
    required = {"name", "description", "type", "automaton"}
    if not required.issubset(document):
        _fail("FLACI document is missing required fields")
    name = _scalar(document["name"], "name")
    description = _scalar(document["description"], "description")
    label = document["type"]
    if label not in _FROM_FLACI or not isinstance(label, str):
        _fail(f"Unsupported FLACI machine type: {label!r}")
    machine_type = _FROM_FLACI[label]
    body = document["automaton"]
    if not isinstance(body, dict):
        _fail("automaton must be an object")
    for field in ("Alphabet", "StackAlphabet", "States"):
        if field not in body:
            _fail(f"automaton is missing {field}")
    alphabet = _string_list(body["Alphabet"], "Alphabet")
    stack_alphabet = _string_list(body["StackAlphabet"], "StackAlphabet")
    if machine_type == "Turing" and not set(alphabet).issubset(stack_alphabet):
        _fail("Turing Alphabet must be a subset of StackAlphabet")
    states_raw = body["States"]
    if not isinstance(states_raw, list) or not states_raw:
        _fail("States must be a non-empty list")
    allow_partial, _ = _canonical_field(
        document, body, "allowPartial", False)
    if not isinstance(allow_partial, bool):
        _fail("allowPartial must be exactly bool")
    ids, names, starts, states = set(), set(), 0, []
    for index, raw in enumerate(states_raw):
        if not isinstance(raw, dict):
            _fail(f"States[{index}] must be an object")
        needed = {"ID", "Name", "Final", "Start", "Transitions"}
        if not needed.issubset(raw):
            _fail(f"States[{index}] is missing required fields")
        state_id = raw["ID"]
        if (isinstance(state_id, bool) or not isinstance(state_id, (int, str))
                or state_id == ""):
            _fail(f"States[{index}].ID is invalid")
        state_name = _scalar(raw["Name"], f"States[{index}].Name", nonempty=True)
        if state_id in ids or state_name in names:
            _fail("State IDs and names must be unique")
        ids.add(state_id); names.add(state_name)
        if not isinstance(raw["Final"], bool) or not isinstance(raw["Start"], bool):
            _fail("Final and Start must be exactly bool")
        starts += int(raw["Start"])
        if machine_type in {"MOORE", "MEALY"} and raw["Final"]:
            _fail(f"{machine_type} states cannot be final")
        x = _finite_number(raw.get("x", 0), f"States[{index}].x")
        y = _finite_number(raw.get("y", 0), f"States[{index}].y")
        radius = _finite_number(raw.get("Radius", 30), f"States[{index}].Radius")
        if radius < 0:
            _fail("State Radius must be nonnegative")
        output = raw.get("Output")
        if machine_type == "MOORE":
            if not isinstance(output, str):
                _fail("MOORE state Output must be a string")
            if output not in stack_alphabet:
                _fail("MOORE state Output must be declared in StackAlphabet")
        transitions = raw["Transitions"]
        if not isinstance(transitions, list):
            _fail("Transitions must be a list")
        states.append((state_id, state_name, raw["Final"], raw["Start"],
                       x, y, radius, output, transitions))
    if starts != 1:
        _fail("Exactly one state must have Start true")
    normalized_transitions = []
    seen = set()
    semantic_seen = set()
    dpda_seen = {}
    for state_index, state in enumerate(states):
        source_id = state[0]
        for edge_index, edge in enumerate(state[8]):
            if not isinstance(edge, dict) or not {"Source", "Target", "Labels"}.issubset(edge):
                _fail("Each transition must contain Source, Target, and Labels")
            if edge["Source"] != source_id:
                _fail("Transition Source must match its containing state")
            if edge["Target"] not in ids:
                _fail("Transition Target must identify a known state")
            x = _finite_number(edge.get("x", 0), "transition x")
            y = _finite_number(edge.get("y", 0), "transition y")
            labels = edge["Labels"]
            if not isinstance(labels, list) or not labels:
                _fail("Transition Labels must be a non-empty list")
            for label_item in labels:
                if machine_type in {"DFA", "NFA", "MOORE"}:
                    symbol = _scalar(label_item, "transition symbol")
                    if machine_type != "NFA" and symbol == "":
                        _fail("Only NFA supports epsilon labels")
                    if symbol != "" and symbol not in alphabet:
                        _fail("Input symbol must be declared in Alphabet")
                    values = (symbol,)
                elif machine_type == "MEALY":
                    if not isinstance(label_item, list) or len(label_item) != 2:
                        _fail("MEALY labels must be [symbol, output]")
                    values = tuple(_scalar(value, "MEALY label") for value in label_item)
                    if values[0] == "": _fail("MEALY symbol must be non-empty")
                    if values[0] not in alphabet:
                        _fail("MEALY symbol must be declared in Alphabet")
                    if values[1] not in stack_alphabet:
                        _fail("MEALY output must be declared in StackAlphabet")
                elif machine_type in {"DPDA", "NPDA"}:
                    if not isinstance(label_item, list) or len(label_item) != 3:
                        _fail("PDA labels must be [stack guard, symbol, push list]")
                    guard = _scalar(label_item[0], "PDA stack guard")
                    symbol = _scalar(label_item[1], "PDA input symbol")
                    push = _string_list(label_item[2], "PDA push list", unique=False)
                    if any(token == "" for token in push):
                        _fail("PDA push tokens must be non-empty")
                    if symbol != "" and symbol not in alphabet:
                        _fail("PDA input symbol must be declared in Alphabet")
                    if guard != "" and guard not in stack_alphabet:
                        _fail("PDA stack guard must be declared in StackAlphabet")
                    if any(token not in stack_alphabet for token in push):
                        _fail("PDA push tokens must be declared in StackAlphabet")
                    values = (guard, symbol, tuple(push))
                else:
                    if not isinstance(label_item, list) or len(label_item) != 3:
                        _fail("TM labels must be [read, write, move]")
                    read, write, move = (_scalar(value, "TM label", nonempty=True)
                                         for value in label_item)
                    if move not in {"L", "R", "N"}: _fail("TM move must be L, R, or N")
                    if read not in stack_alphabet or write not in stack_alphabet:
                        _fail("TM read/write symbols must be declared in StackAlphabet")
                    values = (read, write, move)
                duplicate = (source_id, edge["Target"], values, x, y)
                if duplicate in seen:
                    _fail("Duplicate FLACI transition")
                seen.add(duplicate)
                if machine_type in {"DFA", "MOORE", "MEALY"}:
                    semantic = (source_id, values[0])
                elif machine_type == "NFA":
                    semantic = (source_id, values[0], edge["Target"])
                elif machine_type == "NPDA":
                    semantic = (source_id, edge["Target"], values)
                elif machine_type == "Turing":
                    semantic = (source_id, values[0])
                else:
                    semantic = None
                    guard = None if values[0] == "" else values[0]
                    symbol = values[1]
                    prior = dpda_seen.setdefault(source_id, [])
                    for prior_symbol, prior_guard in prior:
                        overlaps = (guard is None or prior_guard is None
                                    or guard == prior_guard)
                        if overlaps and (symbol == prior_symbol
                                         or (symbol == "") != (prior_symbol == "")):
                            _fail("Conflicting DPDA transition")
                    prior.append((symbol, guard))
                if semantic is not None:
                    if semantic in semantic_seen:
                        _fail("Conflicting FLACI transition")
                    semantic_seen.add(semantic)
                normalized_transitions.append((source_id, edge["Target"], values, x, y))
    config = {}
    if machine_type in {"DPDA", "NPDA"}:
        initial, _ = _canonical_field(document, body, "InitialStack", ["|"])
        if not isinstance(initial, list) or any(not isinstance(v, str) or v == "" for v in initial):
            _fail("InitialStack must be a list of non-empty strings")
        if any(token not in stack_alphabet for token in initial):
            _fail("InitialStack tokens must be declared in StackAlphabet")
        marker, _ = _canonical_field(
            document, body, "BottomMarker",
            initial[0] if len(initial) == 1 else None)
        if marker is not None and (not isinstance(marker, str) or marker == ""):
            _fail("BottomMarker must be null or a non-empty string")
        if marker is not None and marker not in stack_alphabet:
            _fail("BottomMarker must be declared in StackAlphabet")
        mode, mode_present = _canonical_field(
            document, body, "AcceptanceMode", None)
        if mode_present:
            if not isinstance(mode, str):
                _fail("AcceptanceMode is invalid")
            try:
                mode = AcceptanceMode(mode).value
            except ValueError:
                _fail("AcceptanceMode is invalid")
        config.update(initial_stack=list(initial), bottom_marker=marker)
        if mode_present:
            config["acceptance_mode"] = mode
        if machine_type == "NPDA":
            limit, _ = _canonical_field(
                document, body, "MaxConfigurations", None)
            if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
                _fail("MaxConfigurations must be null or a positive integer")
            config["max_configurations"] = limit
    elif machine_type == "Turing":
        blank, _ = _canonical_field(document, body, "BlankSymbol", "|")
        if not isinstance(blank, str) or blank == "": _fail("BlankSymbol must be non-empty")
        if blank not in stack_alphabet:
            _fail("BlankSymbol must be declared in StackAlphabet")
        config["blank_symbol"] = blank
    return (machine_type, name, description, allow_partial, alphabet,
            stack_alphabet, states, normalized_transitions, config)


def automaton_from_flaci(document):
    """Validate a FLACI dictionary completely, then construct an automaton."""
    try:
        data = _validated_document(deepcopy(document))
        machine_type, name, description, allow_partial, alphabet, stack_alphabet, states, transitions, config = data
        cls = _CLASSES[machine_type]
        if machine_type in {"DFA", "MOORE", "MEALY"}:
            automaton = cls(name, description, allow_partial)
        elif machine_type in {"DPDA", "NPDA", "Turing"}:
            automaton = cls(name, description, **config)
        else:
            automaton = cls(name, description)
        for state_id, state_name, final, _, x, y, radius, output, _ in states:
            automaton.add_state(state_name, state_id, final, output)
            state = automaton.states[state_name]
            state.x, state.y, state.radius = x, y, radius
        start_id = next(state[0] for state in states if state[3])
        automaton.set_initial_state(start_id, By.ID)
        for source, target, values, x, y in transitions:
            if machine_type == "NFA" and values[0] == "":
                automaton.add_epsilon_transition(source, target, By.ID, x=x, y=y)
            elif machine_type in {"DFA", "MOORE"}:
                automaton.add_transition(source, target, values[0], x=x, y=y, by=By.ID)
            elif machine_type == "MEALY":
                automaton.add_transition(source, target, values[0], values[1], x, y, By.ID)
            elif machine_type in {"DPDA", "NPDA"}:
                guard = None if values[0] == "" else values[0]
                automaton.add_transition(source, target, values[1], guard,
                                         list(values[2]), By.ID, x=x, y=y)
            elif machine_type == "Turing":
                automaton.add_transition(source, target, *values, By.ID, x=x, y=y)
            else:
                automaton.add_transition(source, target, values[0], x=x, y=y, by=By.ID)
        automaton.alphabet = set(alphabet)
        automaton.stack_alphabet = set(stack_alphabet)
        automaton.allow_partial = allow_partial
        return automaton
    except FlaciValidationError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        _fail("Invalid FLACI automaton", error)


def export_to_flaci(automaton, path):
    """Write UTF-8 FLACI JSON only to the explicit caller-supplied path."""
    try:
        resolved = Path(path).expanduser().resolve()
        resolved.write_text(json.dumps(to_flaci_dict(automaton), indent=4,
                                       ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
        return resolved
    except FlaciValidationError:
        raise
    except (OSError, TypeError, ValueError) as error:
        _fail("Could not write FLACI JSON", error)


def load_from_flaci(source):
    """Load a FLACI mapping or an explicit UTF-8 JSON file path."""
    if isinstance(source, Mapping):
        try:
            document = dict(source)
        except Exception as error:
            _fail("Could not materialize FLACI mapping", error)
    elif isinstance(source, (str, os.PathLike)):
        try:
            path_value = os.fspath(source)
            if not isinstance(path_value, str):
                raise TypeError("FLACI paths must resolve to strings")
            resolved = Path(path_value).expanduser().resolve()
            document = json.loads(
                resolved.read_text(encoding="utf-8-sig"))
        except Exception as error:
            _fail("Could not read FLACI JSON", error)
    else:
        _fail("FLACI source must be a mapping or string path")
    try:
        return automaton_from_flaci(document)
    except FlaciValidationError:
        raise
    except Exception as error:
        _fail("Could not construct FLACI automaton", error)
