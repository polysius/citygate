"""Values on pins, and which type may be turned into which.

Ported from XCOM123's graph/Value.cpp (without the Vec3 type). A wire joins two pins only when
the value of the first can be converted to the type of the second. An artifact converts only to
its own kind, so a ``Forecast`` wire never feeds a ``SupplyPlan`` pin.
"""

from __future__ import annotations

import math

from citygate.core.contracts import Artifact
from citygate.graph.model import PinType, Primitive, Value, is_artifact_type

# The types a saved graph may hold as a typed-in value, and a graph variable may have.
STORABLE_TYPES: tuple[PinType, ...] = (Primitive.BOOL, Primitive.INT, Primitive.FLOAT, Primitive.STRING)

_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


def type_of(value: Value) -> PinType:
    """The pin type a value belongs on. ``None`` is not a value of any type."""
    if isinstance(value, bool):  # bool is an int in Python, so it must be asked first
        return Primitive.BOOL
    if isinstance(value, int):
        return Primitive.INT
    if isinstance(value, float):
        return Primitive.FLOAT
    if isinstance(value, str):
        return Primitive.STRING
    if isinstance(value, Artifact):
        return value.KIND
    raise TypeError(f"{value!r} is not a pin value")


def default_value(pin_type: PinType) -> Value:
    """What a pin of ``pin_type`` holds when nothing was put on it. Artifact pins hold nothing."""
    match pin_type:
        case Primitive.BOOL:
            return False
        case Primitive.INT:
            return 0
        case Primitive.FLOAT:
            return 0.0
        case Primitive.STRING:
            return ""
        case _:
            return None


def can_convert(source: PinType, target: PinType) -> bool:
    if source == target:
        return True
    if Primitive.EXEC in (source, target):
        return False
    if is_artifact_type(source) or is_artifact_type(target):
        return False
    if target == Primitive.STRING:
        return True
    # Among bool, int and float: a bool goes up to a number, and a number goes either way except to a bool.
    return target != Primitive.BOOL and source != Primitive.STRING


def to_text(value: Value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, "g")
    return str(value)


def convert(value: Value, target: PinType) -> Value:
    """``value`` as ``target``, or the default of ``target`` when no conversion exists.

    The lenient rule is XCOM123's: a wire is checked when it is drawn, so a value that cannot be
    converted at run time is a missing value, not an error.
    """
    if value is None:
        return default_value(target)
    source = type_of(value)
    if source == target:
        return value
    if not can_convert(source, target):
        return default_value(target)
    if target == Primitive.STRING:
        return to_text(value)
    if target == Primitive.INT:
        if isinstance(value, float):
            return int(value) if math.isfinite(value) else 0
        return int(value)  # a bool
    return float(value)  # to a float, from a bool or an int


def coerce(value: Value, target: PinType, what: str) -> Value:
    """Like ``convert`` but a value that cannot be converted is a bug in the caller, so say so."""
    if value is None and is_artifact_type(target):
        return None
    if value is None or not can_convert(type_of(value), target):
        if value is None:
            shown = "nothing"
        elif isinstance(value, Artifact):
            shown = f"a {value.KIND}"
        else:
            shown = f"the {type_of(value)} {value!r}"
        raise TypeError(f"{what}: cannot turn {shown} into a {target}")
    return convert(value, target)


def parse_text(text: str, target: PinType) -> Value:
    """Read a value typed on a command line, such as ``2.5`` for a float variable."""
    if target == Primitive.STRING:
        return text
    word = text.strip().lower()
    if target == Primitive.BOOL:
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
        raise ValueError(f"{text!r} is not true or false")
    try:
        return int(word) if target == Primitive.INT else float(word)
    except ValueError:
        raise ValueError(f"{text!r} is not a {target} number") from None
