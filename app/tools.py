"""
Tools available to the executor agent.

These are small, deterministic, sandboxed functions exposed to the LLM via
Anthropic's tool-use API. They exist because LLMs are unreliable at exact
arithmetic, date math, and counting -- handing those off to real code makes
step results trustworthy instead of merely plausible-sounding.

Each tool has:
- a JSON-schema definition (TOOL_DEFINITIONS, passed to the API)
- an implementation, wired up in dispatch_tool()

Add new tools by adding a schema entry and a branch in dispatch_tool.
"""

import ast
import operator
from datetime import datetime, timezone
from typing import Any

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a precise arithmetic expression (e.g. '12.5 * 3 + 7 / 2'). "
            "Use this for ANY exact numeric computation instead of computing it "
            "yourself; supports + - * / // % ** and parentheses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A Python-style arithmetic expression, e.g. '(150 * 0.2) + 30'",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "current_datetime",
        "description": "Get the current UTC date and time. Use this for any step that needs to know 'today' or compute date offsets.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "word_count",
        "description": "Count words and characters in a block of text. Use this to verify length constraints (e.g. 'write a 100-word summary').",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to measure"}
            },
            "required": ["text"],
        },
    },
]

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate a restricted arithmetic AST. No names, calls, attributes, or
    subscripts are permitted -- only numeric literals and arithmetic ops."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        return _ALLOWED_BIN_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed)
        return str(result)
    except Exception as exc:  # noqa: BLE001
        return f"Error evaluating expression: {exc}"


def current_datetime() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC (%A)")


def word_count(text: str) -> str:
    words = len(text.split())
    chars = len(text)
    return f"{words} words, {chars} characters"


def dispatch_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Route a tool_use block to its implementation. Raises on unknown tool
    so the caller can surface a clean error back to the model."""
    if name == "calculator":
        return calculator(tool_input.get("expression", ""))
    if name == "current_datetime":
        return current_datetime()
    if name == "word_count":
        return word_count(tool_input.get("text", ""))
    raise ValueError(f"Unknown tool: {name}")
