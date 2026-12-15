"""Small numeric expression interpreter; no eval, files, imports, or arbitrary code."""

import ast
import math
from statistics import NormalDist

FUNCTIONS = {'sqrt': math.sqrt, 'log': math.log, 'log10': math.log10,
             'exp': math.exp, 'abs': abs, 'round': round,
             'normal_ppf': NormalDist().inv_cdf}
CONSTANTS = {'pi': math.pi, 'e': math.e}


def log_base(value, exponent):
    """Solve log_b(value)=exponent for a valid real logarithm base."""
    if value<=0 or value==1 or exponent==0 or abs(1/exponent)>12:
        raise ValueError('Invalid or unbounded logarithm-base problem')
    return value ** (1/exponent)


def calculate(expression, *, extended=False):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError('Calculator needs a nonempty expression of at most 256 characters')
    try:
        tree = ast.parse(expression, mode='eval')
    except (SyntaxError, RecursionError) as error:
        raise ValueError('Invalid calculator expression') from error
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError('Expression is too complex')
    functions={**FUNCTIONS, 'log_base':log_base} if extended else FUNCTIONS

    def bounded(value):
        if type(value) not in {int, float} or not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError('Calculator result must be a finite real number with magnitude <= 1e100')
        return value

    def visit(node):
        if isinstance(node, ast.Constant):
            return bounded(node.value)
        if isinstance(node, ast.Name) and node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return bounded(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.Mod):
                if type(left) is not int or type(right) is not int:
                    raise ValueError('Modulo requires integer arguments')
                value = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > 12:
                    raise ValueError('Exponent magnitude must be <= 12')
                value = left ** right
            else:
                raise ValueError('Unsupported arithmetic operator')
            return bounded(value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            if node.keywords or not 1 <= len(node.args) <= 2:
                raise ValueError('Use one or two positional numeric arguments')
            args = [visit(arg) for arg in node.args]
            if node.func.id == 'round' and len(args) == 2 and (type(args[1]) is not int or abs(args[1]) > 12):
                raise ValueError('Rounding precision must be an integer in [-12,12]')
            return bounded(functions[node.func.id](*args))
        raise ValueError('Only arithmetic, approved functions, pi, and e are allowed')

    try:
        return bounded(visit(tree.body))
    except (ArithmeticError, TypeError, RecursionError) as error:
        raise ValueError(f'Invalid numeric calculation: {type(error).__name__}') from error
