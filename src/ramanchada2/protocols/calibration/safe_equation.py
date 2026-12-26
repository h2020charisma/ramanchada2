"""Evaluation of calibration equations without ``eval``.

Certificate and fitted-model equations are plain text and can come from a calibration
file made by someone else, so they must never be executed as Python code. The text is
parsed to a syntax tree and only this subset is computed; anything else is rejected
with ``ValueError``:

- numeric constants, the declared parameter names and ``x``;
- ``+``, ``-``, ``*``, ``/``, ``**`` and parentheses;
- ``np.pi``, ``np.e`` and the elementwise functions in ``_FUNCTIONS``, e.g. ``np.exp(x)``.
"""
import ast
import operator
from functools import lru_cache
from typing import Any, Dict, Iterable, Mapping

import numpy as np

_MAX_LENGTH = 2000

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": np.pi, "e": np.e}
# name -> (function, number of arguments)
_FUNCTIONS = {
    **{name: (getattr(np, name), 1) for name in (
        "exp", "expm1", "log", "log2", "log10", "log1p", "sqrt", "square", "abs",
        "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    )},
    "power": (np.power, 2),
}


def _numpy_name(node):
    """``name`` for an ``np.name`` node, else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
        return node.attr
    return None


def _check(node, names):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        float(node.value)  # OverflowError for integers that do not fit
    elif isinstance(node, ast.Name) and node.id in names:
        pass
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _check(node.left, names)
        _check(node.right, names)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        _check(node.operand, names)
    elif _numpy_name(node) in _CONSTANTS:
        pass
    elif (isinstance(node, ast.Call) and _numpy_name(node.func) in _FUNCTIONS and not node.keywords
          and len(node.args) == _FUNCTIONS[_numpy_name(node.func)][1]):
        for arg in node.args:
            _check(arg, names)
    else:
        what = f"name {node.id!r}" if isinstance(node, ast.Name) else type(node).__name__
        raise ValueError(f"{what} is not allowed")


@lru_cache(maxsize=256)
def _parse(equation, names):
    if len(equation) > _MAX_LENGTH:
        raise ValueError(f"Calibration equation is longer than {_MAX_LENGTH} characters")
    try:
        body = ast.parse(equation.strip(), mode="eval").body
        _check(body, names)
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError) as err:
        raise ValueError(f"Unsupported calibration equation {equation[:200]!r}: {err}") from err
    return body


def _compute(node, variables):
    if isinstance(node, ast.Constant):
        # float, not int: a chain of integer powers could run for ever
        return float(node.value)
    if isinstance(node, ast.Name):
        return variables[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_compute(node.left, variables), _compute(node.right, variables))
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_compute(node.operand, variables))
    if isinstance(node, ast.Attribute):
        return _CONSTANTS[node.attr]
    return _FUNCTIONS[node.func.attr][0](*(_compute(arg, variables) for arg in node.args))


def check_equation(equation: str, names: Iterable[str] = ()) -> None:
    """Raise ``ValueError`` unless ``equation`` uses only the allowed subset and ``names``."""
    _parse(equation, frozenset(names))


def evaluate_equation(equation: str, variables: Mapping[str, Any]) -> Any:
    """Compute ``equation`` with the given values of its variables."""
    return _compute(_parse(equation, frozenset(variables)), variables)


def parse_params(params: str) -> Dict[str, float]:
    """Parse certificate parameters, ``"A0 = 9.7e-02, A1 = 2.3e-04"``."""
    values = {}
    for param in params.split(","):
        name, value = param.split("=")
        values[name.strip()] = float(evaluate_equation(value, {}))
    return values
