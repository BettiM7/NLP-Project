"""Run one symbolic or unit calculation in a deadline-controlled process."""

import ast
import json
import math
import sys


def symbolic(operation, expression, variable):
    import sympy as sp
    from sympy.calculus.util import continuous_domain

    if not isinstance(variable, str) or not variable.isidentifier() or len(variable) > 20:
        raise ValueError("Invalid variable")
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Invalid expression")
    symbol = sp.Symbol(variable, real=True)
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 60:
        raise ValueError("Expression too complex")

    def parse(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 10**12:
                raise ValueError("Number out of range")
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id == variable:
            return symbol
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = parse(node.operand)
            return value if isinstance(node.op, ast.UAdd) else sp.Mul(-1, value, evaluate=False)
        if isinstance(node, ast.BinOp):
            left, right = parse(node.left), parse(node.right)
            if isinstance(node.op, ast.Add):
                return sp.Add(left, right, evaluate=False)
            if isinstance(node.op, ast.Sub):
                return sp.Add(left, sp.Mul(-1, right, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Mult):
                return sp.Mul(left, right, evaluate=False)
            if isinstance(node.op, ast.Div):
                return sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Pow) and right.is_Integer and abs(right) <= 12:
                return sp.Pow(left, right, evaluate=False)
        raise ValueError("Unsupported symbolic expression")

    expr = parse(tree.body)
    domain = continuous_domain(expr, symbol, sp.S.Reals)
    if operation == "domain":
        result = domain
    elif operation == "simplify":
        result = sp.simplify(expr)
    elif operation == "solve":
        result = sp.solveset(expr, symbol, domain=domain)
    else:
        raise ValueError("Unsupported symbolic operation")
    return {"result": str(result), "domain": str(domain)}


def convert_units(value, source, target):
    import pint

    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
        raise ValueError("Invalid quantity")
    if not all(isinstance(unit, str) and 0 < len(unit) <= 100 for unit in (source, target)):
        raise ValueError("Invalid unit")
    registry = pint.UnitRegistry()
    result = registry.Quantity(value, source).to(target)
    if not math.isfinite(result.magnitude):
        raise ValueError("Result out of range")
    return {"value": result.magnitude, "unit": str(result.units)}


def main():
    request = json.load(sys.stdin)
    if request["tool"] == "symbolic":
        result = symbolic(request["operation"], request["expression"], request["variable"])
    elif request["tool"] == "units":
        result = convert_units(request["value"], request["source"], request["target"])
    else:
        raise ValueError("Unknown tool")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
