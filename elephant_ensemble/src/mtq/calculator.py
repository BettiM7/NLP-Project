"""Evaluate bounded numeric expressions supplied by a model."""

import ast
import math
import operator
import re
from fractions import Fraction

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def factorials_with_zeros(target):
    """Count positive integers whose factorial has exactly target trailing zeros."""
    if type(target) is not int or not 0 <= target <= 10**12:
        raise ValueError("Trailing-zero target must be an integer from 0 to 10**12")
    if target == 0:
        return 4

    def trailing_zeros(block):
        count = 0
        while block:
            count += block
            block //= 5
        return count

    # The count for (5 * block)! is shared by the next four factorials.
    low, high = 1, target
    while low < high:
        middle = (low + high) // 2
        if trailing_zeros(middle) < target:
            low = middle + 1
        else:
            high = middle
    return 5 * (trailing_zeros(low) == target)


def _bounded_power(base, exponent):
    if abs(exponent) > 100:
        raise ValueError("Exponent too large")
    return base ** exponent


FUNCTIONS = {"log": math.log, "sqrt": math.sqrt, "exp": math.exp, "pow": _bounded_power, "powmod": pow,
             "factorials_with_zeros": factorials_with_zeros}

_DECIMAL = r"\d{1,12}(?:\.\d{1,12})?"
_LINEAR_TERM = rf"(?:{_DECIMAL}\s*\*?\s*)?[A-Za-z]"
_LINEAR_FORM = rf"[+-]?\s*{_LINEAR_TERM}\s*[+-]\s*{_LINEAR_TERM}"
_LINEAR_EQUATION = rf"{_LINEAR_FORM}\s*=\s*[+-]?{_DECIMAL}"
_LINEAR_QUESTION = re.compile(
    rf"(?:if|given(?: that)?)\s+(?P<first>{_LINEAR_EQUATION})\s*(?:,\s*)?and\s+"
    rf"(?P<second>{_LINEAR_EQUATION})\s*[,.:]\s*"
    rf"(?:what is(?: the value of)?|find|evaluate)\s+(?P<target>{_LINEAR_FORM})\s*[?.]?",
    re.IGNORECASE,
)
_TERM_COEFFICIENT = re.compile(rf"([+-]?)({_DECIMAL})?\*?([A-Za-z])")


def solve_linear_question(text):
    """Evaluate an explicit two-variable linear form under two linear equations."""
    if len(text) > 400:
        return None
    text = text.replace("$", "").replace(r"\(", "").replace(r"\)", "").replace("−", "-")
    question = _LINEAR_QUESTION.fullmatch(text.strip())
    if question is None:
        return None

    rows = []
    for form in (question["first"], question["second"], question["target"]):
        lhs, _, rhs = "".join(form.split()).partition("=")
        terms = {variable: Fraction(coefficient or "1") * (-1 if sign == "-" else 1)
                 for sign, coefficient, variable in _TERM_COEFFICIENT.findall(lhs)}
        rows.append((terms, Fraction(rhs or "0")))
    (first, first_rhs), (second, second_rhs), (target, _) = rows
    if len(first) != 2 or first.keys() != second.keys() or first.keys() != target.keys():
        return None
    x, y = first
    determinant = first[x] * second[y] - first[y] * second[x]
    if not determinant:
        return None
    x_value = (first_rhs * second[y] - first[y] * second_rhs) / determinant
    y_value = (first[x] * second_rhs - first_rhs * second[x]) / determinant
    return target[x] * x_value + target[y] * y_value


def calculate(expression):
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Invalid expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid expression") from exc
    if len(list(ast.walk(tree))) > 60:
        raise ValueError("Expression too complex")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand)
            value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow):
                value = _bounded_power(left, right)
            elif type(node.op) in OPERATORS:
                value = OPERATORS[type(node.op)](left, right)
            else:
                raise ValueError("Unsupported operator")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            args = [evaluate(arg) for arg in node.args]
            if node.func.id == "powmod":
                if len(args) != 3 or any(type(arg) is not int for arg in args) or args[1] < 0 or args[1] > 10**12 or args[2] == 0:
                    raise ValueError("Invalid powmod arguments")
            value = FUNCTIONS[node.func.id](*args)
        else:
            raise ValueError("Unsupported expression")
        if type(value) not in (int, float) or abs(value) > 10**100 or not math.isfinite(value):
            raise ValueError("Result out of range")
        return value

    try:
        return evaluate(tree.body)
    except (ArithmeticError, OverflowError, TypeError) as exc:
        raise ValueError("Calculation failed") from exc
