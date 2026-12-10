import math

import pytest

from citygate.graph.values import can_convert, convert, parse_text, to_text, type_of

PRIMITIVES = ("bool", "int", "float", "string")


@pytest.mark.parametrize(
    ("source", "target", "allowed"),
    [
        ("bool", "int", True), ("bool", "float", True), ("bool", "string", True),
        ("int", "float", True), ("int", "string", True), ("int", "bool", False),
        ("float", "int", True), ("float", "string", True), ("float", "bool", False),
        ("string", "string", True), ("string", "bool", False), ("string", "int", False), ("string", "float", False),
        ("exec", "exec", True), ("exec", "bool", False), ("float", "exec", False),
        ("ScenarioSet", "ScenarioSet", True), ("ScenarioSet", "Forecast", False),
        ("ScenarioSet", "string", False), ("float", "ScenarioSet", False),
    ],
)
def test_values_convert_where_they_should_and_only_there(source, target, allowed):
    assert can_convert(source, target) is allowed


def test_conversions_follow_xcom123():
    assert convert(True, "int") == 1
    assert convert(3, "float") == 3.0
    assert convert(2.9, "int") == 2
    assert convert(-2.9, "int") == -2
    assert convert(math.inf, "int") == 0
    assert convert(20.0, "string") == "20"
    assert convert(0.5, "string") == "0.5"
    assert convert(False, "string") == "false"


def test_a_value_that_cannot_convert_becomes_the_default_of_the_target():
    assert convert("text", "float") == 0.0
    assert convert(1.5, "bool") is False
    assert convert(None, "ScenarioSet") is None


def test_bool_is_not_taken_for_an_int():
    assert type_of(True) == "bool"
    assert type_of(1) == "int"
    assert to_text(True) == "true"


def test_command_line_text_is_read_as_the_variable_type():
    assert parse_text("2.5", "float") == 2.5
    assert parse_text("3", "int") == 3
    assert parse_text("Yes", "bool") is True
    assert parse_text("anything", "string") == "anything"
    with pytest.raises(ValueError, match="float"):
        parse_text("high", "float")
