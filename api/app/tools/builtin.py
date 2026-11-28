"""Self-contained tools: a safe calculator, the current time, and a unit converter."""

from __future__ import annotations

import ast
import math
import operator
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from app.tools.registry import Tool, ToolContext

# --- Calculator -----------------------------------------------------------------------

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _factorial(n: float) -> int:
    if n != int(n) or n < 0 or n > 170:
        raise ValueError("factorial needs an integer between 0 and 170")
    return math.factorial(int(n))


_FUNCTIONS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": _factorial,
}


def safe_eval(expression: str) -> float | int:
    """Evaluate an arithmetic expression without `eval`, by walking a whitelisted AST."""
    tree = ast.parse(expression.replace("^", "**"), mode="eval")

    def visit(node: ast.AST) -> float | int:
        match node:
            case ast.Expression(body=body):
                return visit(body)
            case ast.Constant(value=value) if isinstance(value, int | float) and not isinstance(value, bool):
                return value
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BIN_OPS:
                lhs, rhs = visit(left), visit(right)
                if isinstance(op, ast.Pow) and (abs(rhs) > 1000 or abs(lhs) > 1e6):
                    raise ValueError("exponent or base too large")
                return _BIN_OPS[type(op)](lhs, rhs)
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY_OPS:
                return _UNARY_OPS[type(op)](visit(operand))
            case ast.Name(id=name) if name in _CONSTANTS:
                return _CONSTANTS[name]
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](*(visit(a) for a in args))
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    return visit(tree)


class CalculatorArgs(BaseModel):
    expression: str = Field(
        max_length=200,
        description="Arithmetic expression, e.g. '(12.5 * 4) ^ 2' or 'sqrt(2) * pi'. "
        "Supports + - * / // % ^, parentheses, pi, e, and sqrt/log/sin/cos/... functions.",
    )


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate an arithmetic expression exactly. Use for any non-trivial math."
    Args = CalculatorArgs

    async def run(self, args: CalculatorArgs, ctx: ToolContext) -> str:
        try:
            result = safe_eval(args.expression)
        except SyntaxError as exc:
            raise ValueError(f"could not parse expression: {exc.msg}") from exc
        if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
            result = int(result)
        elif isinstance(result, float):
            result = round(result, 10)
        return f"{args.expression} = {result}"


# --- Current time ---------------------------------------------------------------------


class CurrentTimeArgs(BaseModel):
    timezone: str = Field(
        default="UTC", description="IANA timezone name, e.g. 'Asia/Kolkata' or 'Europe/London'."
    )


class CurrentTimeTool(Tool):
    name = "current_time"
    description = "Get the current date and time in a given IANA timezone."
    Args = CurrentTimeArgs

    async def run(self, args: CurrentTimeArgs, ctx: ToolContext) -> str:
        try:
            tz = ZoneInfo(args.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {args.timezone!r}") from exc
        now = datetime.now(tz)
        return f"{now.strftime('%A, %d %B %Y, %H:%M:%S')} ({args.timezone}, UTC{now.strftime('%z')})"


# --- Unit converter -------------------------------------------------------------------

# Factor to the category's base unit (metre, kilogram, litre, second, byte).
_UNITS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 1e-3,
        "cm": 1e-2,
        "m": 1.0,
        "km": 1e3,
        "in": 0.0254,
        "ft": 0.3048,
        "yd": 0.9144,
        "mi": 1609.344,
    },
    "mass": {"mg": 1e-6, "g": 1e-3, "kg": 1.0, "t": 1e3, "oz": 0.028349523125, "lb": 0.45359237},
    "volume": {
        "ml": 1e-3,
        "l": 1.0,
        "tsp": 0.00492892,
        "tbsp": 0.0147868,
        "cup": 0.236588,
        "gal": 3.785411784,
    },
    "time": {"ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0, "week": 604800.0},
    "data": {
        "b": 1.0,
        "kb": 1e3,
        "mb": 1e6,
        "gb": 1e9,
        "tb": 1e12,
        "kib": 1024.0,
        "mib": 1024.0**2,
        "gib": 1024.0**3,
    },
}
_ALIASES = {
    "millimeter": "mm",
    "millimetre": "mm",
    "centimeter": "cm",
    "centimetre": "cm",
    "meter": "m",
    "metre": "m",
    "kilometer": "km",
    "kilometre": "km",
    "inch": "in",
    "inches": "in",
    "foot": "ft",
    "feet": "ft",
    "yard": "yd",
    "mile": "mi",
    "miles": "mi",
    "gram": "g",
    "kilogram": "kg",
    "kilo": "kg",
    "tonne": "t",
    "ounce": "oz",
    "pound": "lb",
    "lbs": "lb",
    "liter": "l",
    "litre": "l",
    "milliliter": "ml",
    "millilitre": "ml",
    "gallon": "gal",
    "cups": "cup",
    "second": "s",
    "sec": "s",
    "minute": "min",
    "hour": "h",
    "hr": "h",
    "days": "day",
    "weeks": "week",
    "byte": "b",
    "bytes": "b",
    "kilobyte": "kb",
    "megabyte": "mb",
    "gigabyte": "gb",
    "terabyte": "tb",
    "celsius": "c",
    "°c": "c",
    "fahrenheit": "f",
    "°f": "f",
    "kelvin": "k",
}
_TEMPERATURE = {"c", "f", "k"}


def _normalise(unit: str) -> str:
    u = unit.strip().lower()
    if u in _ALIASES:
        return _ALIASES[u]
    if u in _TEMPERATURE or _find_category(u):
        return u
    singular = u.removesuffix("s")
    return _ALIASES.get(singular, singular)


def _find_category(unit: str) -> str | None:
    return next((cat for cat, table in _UNITS.items() if unit in table), None)


def _convert_temperature(value: float, src: str, dst: str) -> float:
    celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[src]
    return {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[dst]


def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """Convert `value` between compatible units; raises ValueError otherwise."""
    src, dst = _normalise(from_unit), _normalise(to_unit)
    if src in _TEMPERATURE or dst in _TEMPERATURE:
        if src in _TEMPERATURE and dst in _TEMPERATURE:
            return _convert_temperature(value, src, dst)
        raise ValueError(f"cannot convert {from_unit} to {to_unit}")
    src_cat, dst_cat = _find_category(src), _find_category(dst)
    if src_cat is None or dst_cat is None:
        raise ValueError(f"unknown unit: {from_unit if src_cat is None else to_unit}")
    if src_cat != dst_cat:
        raise ValueError(f"cannot convert {src_cat} ({from_unit}) to {dst_cat} ({to_unit})")
    return value * _UNITS[src_cat][src] / _UNITS[dst_cat][dst]


class UnitConverterArgs(BaseModel):
    value: float = Field(description="The numeric value to convert.")
    from_unit: str = Field(max_length=20, description="Source unit, e.g. 'km', 'lb', 'F', 'GiB'.")
    to_unit: str = Field(max_length=20, description="Target unit, e.g. 'mi', 'kg', 'C', 'MB'.")


class UnitConverterTool(Tool):
    name = "unit_converter"
    description = "Convert between units of length, mass, volume, time, data size and temperature (C/F/K)."
    Args = UnitConverterArgs

    async def run(self, args: UnitConverterArgs, ctx: ToolContext) -> str:
        result = convert_units(args.value, args.from_unit, args.to_unit)
        return f"{args.value:g} {args.from_unit} = {round(result, 6):g} {args.to_unit}"
