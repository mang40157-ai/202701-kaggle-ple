"""Safe arithmetic with a second, independent recomputation path.

`calculate` never evals Python source. It walks an allow-listed AST twice:

1. in `float`, with math functions, for the value the agent sees;
2. in `fractions.Fraction` (exact rational arithmetic) when the expression uses
   only + - * / ** and numeric literals.

If the two disagree beyond a small tolerance the result is rejected, so a value
produced by a wrong operator precedence or a lost fraction never becomes an
answer. Transcendental functions have no rational path: they are reported with
`exact_verified: false` instead of being silently trusted.
"""

from __future__ import annotations

import ast
import math
import re

MAX_EXPRESSION_CHARS = 2000
MAX_AST_NODES = 400
MAX_EXPONENT = 12

_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "hypot": math.hypot,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": math.pow,
    "degrees": math.degrees,
    "radians": math.radians,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_EXACT_FUNCS = {"abs", "min", "max", "round", "pow"}  # keep exact arithmetic where it is valid


class CalcError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message}


def _parse(expression: str) -> ast.Expression:
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("empty_expression", "expression is empty")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalcError("too_long", f"expression is longer than {MAX_EXPRESSION_CHARS} characters")
    # engineering notation writes a power as ^ or **; both mean the same thing
    expression = re.sub(r"\*\*|\^", "**", expression.replace("×", "*").replace("÷", "/"))
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalcError("syntax_error", f"cannot parse the expression: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise CalcError("too_complex", f"expression has more than {MAX_AST_NODES} nodes")
    return tree


def _check_node(node: ast.AST) -> None:
    if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load, ast.Constant, ast.Name,
                         ast.Call, ast.Tuple, ast.operator, ast.unaryop)):
        return
    if isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                         ast.USub, ast.UAdd)):
        return
    raise CalcError("forbidden_syntax", f"{type(node).__name__} is not allowed in an expression")


def _float_eval(node: ast.AST, variables: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _float_eval(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("bad_literal", "only numeric literals are allowed")
        return float(node.value)
    if isinstance(node, ast.Name):
        name = node.id
        if name in variables:
            return float(variables[name])
        if name in _CONSTANTS:
            return _CONSTANTS[name]
        raise CalcError("unknown_name", f"unknown name: {name}")
    if isinstance(node, ast.UnaryOp):
        operand = _float_eval(node.operand, variables)
        return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.BinOp):
        left = _float_eval(node.left, variables)
        right = _float_eval(node.right, variables)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise CalcError("division_by_zero", "division by zero")
            return left / right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise CalcError("division_by_zero", "modulo by zero")
            return math.fmod(left, right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalcError("exponent_too_large", f"exponent must be within ±{MAX_EXPONENT}")
            try:
                return float(left ** right)
            except OverflowError:
                raise CalcError("overflow", "the exponentiation overflows") from None
        raise CalcError("forbidden_syntax", "unsupported operator")
    if isinstance(node, ast.Tuple):
        return tuple(_float_eval(elt, variables) for elt in node.elts)  # type: ignore[return-value]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise CalcError("forbidden_function", "only the listed math functions may be called")
        if node.keywords:
            raise CalcError("forbidden_syntax", "keyword arguments are not supported")
        args = [_float_eval(arg, variables) for arg in node.args]
        try:
            return _FUNCS[node.func.id](*args)
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            raise CalcError("math_error", f"{node.func.id}: {exc}") from None
    raise CalcError("forbidden_syntax", f"{type(node).__name__} is not allowed")


def _exact_eval(node: ast.AST, variables: dict[str, "Fraction"]) -> "Fraction":
    from fractions import Fraction

    if isinstance(node, ast.Expression):
        return _exact_eval(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("bad_literal", "only numeric literals are allowed")
        return Fraction(str(node.value))
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        raise CalcError("no_exact_path", f"{node.id} has no exact value")
    if isinstance(node, ast.UnaryOp):
        operand = _exact_eval(node.operand, variables)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp):
        left = _exact_eval(node.left, variables)
        right = _exact_eval(node.right, variables)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise CalcError("division_by_zero", "division by zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > MAX_EXPONENT:
                raise CalcError("no_exact_path", "fractional or large exponent has no exact path")
            return left ** right.numerator
        raise CalcError("no_exact_path", "operator has no exact path")
    if isinstance(node, ast.Tuple):
        raise CalcError("no_exact_path", "tuples have no exact path")
    if isinstance(node, ast.Call):
        if node.func.id not in _EXACT_FUNCS:  # type: ignore[attr-defined]
            raise CalcError("no_exact_path", "function has no exact path")
        args = [_exact_eval(arg, variables) for arg in node.args]
        if node.func.id == "abs" and len(args) == 1:  # type: ignore[attr-defined]
            return abs(args[0])
        if node.func.id == "min":  # type: ignore[attr-defined]
            return min(args)
        if node.func.id == "max":  # type: ignore[attr-defined]
            return max(args)
        if node.func.id == "round" and len(args) == 1:  # type: ignore[attr-defined]
            return Fraction(round(args[0]))
        if node.func.id == "pow" and len(args) == 2:  # type: ignore[attr-defined]
            if args[1].denominator != 1 or abs(args[1].numerator) > MAX_EXPONENT:
                raise CalcError("no_exact_path", "exponent has no exact path")
            return args[0] ** args[1].numerator
        raise CalcError("no_exact_path", "function has no exact path")
    raise CalcError("no_exact_path", "node has no exact path")


def calculate(expression: str, variables: dict | None = None, digits: int | None = None) -> dict:
    """Evaluates an arithmetic expression and returns its value.

    `variables` maps a name to a number. `digits` rounds the reported value.
    """
    tree = _parse(expression)
    for node in ast.walk(tree):
        _check_node(node)

    floats: dict[str, float] = {}
    for name, value in (variables or {}).items():
        try:
            floats[str(name)] = float(value)
        except (TypeError, ValueError):
            raise CalcError("bad_variable", f"variable {name!r} is not a number") from None

    value = _float_eval(tree, floats)
    if not isinstance(value, float):
        raise CalcError("not_a_scalar", "the expression must produce one number")
    if not math.isfinite(value):
        raise CalcError("not_finite", "the result is not a finite number")

    exact_verified = False
    exact_value: float | None = None
    exact_note = ""
    try:
        from fractions import Fraction

        exact = _exact_eval(tree, {k: Fraction(str(v)) for k, v in floats.items()})
        exact_value = float(exact)
        if not math.isfinite(exact_value):
            raise CalcError("no_exact_path", "exact value is not finite")
        tolerance = 1e-9 * max(1.0, abs(exact_value))
        if abs(exact_value - value) > tolerance:
            raise CalcError(
                "recompute_mismatch",
                f"the float and exact recomputations disagree ({value!r} vs {exact_value!r}); "
                "do not adopt this value",
            )
        exact_verified = True
    except CalcError as exc:
        if exc.code in ("recompute_mismatch", "division_by_zero", "not_finite", "overflow"):
            raise
        exact_note = "no exact rational path (transcendental function or irrational constant)"
    except (OverflowError, ZeroDivisionError) as exc:
        exact_note = f"exact path failed: {exc}"

    reported = value if digits is None else round(value, int(digits))
    return {
        "ok": True,
        "expression": expression,
        "value": reported,
        "value_full_precision": value,
        "exact_verified": exact_verified,
        "exact_value": exact_value if exact_verified else None,
        "note": exact_note or ("confirmed by independent exact recomputation" if exact_verified else ""),
    }
