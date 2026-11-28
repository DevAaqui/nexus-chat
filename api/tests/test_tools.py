import pytest

from app.llm.base import ToolCall
from app.tools import default_registry
from app.tools.builtin import convert_units, safe_eval
from app.tools.registry import ToolContext


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(12.5 * 4) ^ 2", 2500.0),
        ("-2 ** 2", -4),
        ("10 // 3 + 10 % 3", 4),
        ("sqrt(16) + factorial(5)", 124.0),
        ("round(pi, 2)", 3.14),
    ],
)
def test_safe_eval_arithmetic(expression: str, expected: float) -> None:
    assert safe_eval(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('ls')", "().__class__", "open('x')", "a + 1", "9 ** 99999", "'a' * 3"],
)
def test_safe_eval_rejects_unsafe_or_huge_input(expression: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expression)


@pytest.mark.parametrize(
    ("value", "src", "dst", "expected"),
    [
        (10, "km", "miles", 6.213712),
        (212, "F", "C", 100.0),
        (0, "celsius", "kelvin", 273.15),
        (1, "GiB", "MB", 1073.741824),
        (2, "lbs", "kg", 0.907185),
        (90, "minutes", "h", 1.5),
    ],
)
def test_convert_units(value: float, src: str, dst: str, expected: float) -> None:
    assert convert_units(value, src, dst) == pytest.approx(expected, rel=1e-5)


def test_convert_units_rejects_incompatible_categories() -> None:
    with pytest.raises(ValueError, match="cannot convert"):
        convert_units(1, "kg", "km")
    with pytest.raises(ValueError, match="unknown unit"):
        convert_units(1, "parsec", "km")


async def test_registry_executes_and_reports_errors() -> None:
    registry = default_registry()
    ctx = ToolContext()

    ok = await registry.execute(ToolCall("1", "calculator", {"expression": "6 * 7"}), ctx)
    assert ok.content == "6 * 7 = 42"
    assert not ok.is_error

    bad_args = await registry.execute(ToolCall("2", "calculator", {"expr": "1"}), ctx)
    assert bad_args.is_error
    assert "Invalid arguments" in bad_args.content

    unknown = await registry.execute(ToolCall("3", "rm_rf", {}), ctx)
    assert unknown.is_error
    assert "Unknown tool" in unknown.content

    bad_tz = await registry.execute(ToolCall("4", "current_time", {"timezone": "Mars/Olympus"}), ctx)
    assert bad_tz.is_error
    assert "unknown timezone" in bad_tz.content

    time = await registry.execute(ToolCall("5", "current_time", {"timezone": "Asia/Kolkata"}), ctx)
    assert "Asia/Kolkata" in time.content
    assert "UTC+0530" in time.content


def test_tool_specs_are_json_schema() -> None:
    specs = {s.name: s for s in default_registry().specs()}
    assert set(specs) == {"calculator", "current_time", "unit_converter", "search_documents"}
    schema = specs["unit_converter"].parameters
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"value", "from_unit", "to_unit"}
