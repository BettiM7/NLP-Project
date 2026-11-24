"""Evaluate bounded numeric expressions supplied by a model."""

import ast
import math
import operator

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
FUNCTIONS = {"log": math.log, "sqrt": math.sqrt, "exp": math.exp, "powmod": pow}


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
                if abs(right) > 100:
                    raise ValueError("Exponent too large")
                value = left ** right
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
