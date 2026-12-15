"""Local numerical/CAS execution. Untrusted strings become allowlisted AST nodes, never eval."""

import ast
import math
from statistics import NormalDist

from mtq.math_tools.contracts import validate_plan
from mtq.typed_math import evaluate as typed_evaluate


def finite(value):
    result=float(value)
    if not math.isfinite(result) or abs(result)>1e100:raise ValueError('Result is not a bounded finite real number')
    return result


def expression(text,*,variable=False,guards=None):
    import sympy as s
    if not isinstance(text,str) or not text.strip() or len(text)>256:raise ValueError('Expression needs 1–256 characters')
    tree=ast.parse(text,mode='eval')
    if sum(1 for _ in ast.walk(tree))>64:raise ValueError('Expression has too many nodes')
    x=s.Symbol('x',real=True)
    functions={'sqrt':s.sqrt,'sin':s.sin,'cos':s.cos,'tan':s.tan,'log':s.log,'exp':s.exp,'abs':s.Abs}
    def visit(node,depth=0):
        if depth>12:raise ValueError('Expression nesting exceeds limit')
        if isinstance(node,ast.Constant) and type(node.value) in {int,float}:
            if not math.isfinite(node.value) or abs(node.value)>1e12:raise ValueError('Expression constant out of range')
            return s.Rational(str(node.value))
        if isinstance(node,ast.Name):
            if node.id=='pi':return s.pi
            if node.id=='e':return s.E
            if node.id=='x' and variable:return x
            raise ValueError('Unknown name or variable')
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value=visit(node.operand,depth+1)
            return value if isinstance(node.op,ast.UAdd) else -value
        if isinstance(node,ast.BinOp):
            left,right=visit(node.left,depth+1),visit(node.right,depth+1)
            if isinstance(node.op,ast.Add):return left+right
            if isinstance(node.op,ast.Sub):return left-right
            if isinstance(node.op,ast.Mult):return left*right
            if isinstance(node.op,ast.Div):
                if right==0:raise ValueError('Division by zero')
                if guards is not None and right.free_symbols:guards.append(('nonzero',right))
                return left/right
            if isinstance(node.op,ast.Pow):
                if right.free_symbols or not right.is_real or abs(float(right))>12:raise ValueError('Exponent must be real, constant and bounded by 12')
                if guards is not None and left.free_symbols:
                    if right<0:guards.append(('nonzero',left))
                    if right.is_integer is not True:guards.append(('nonnegative',left))
                return left**right
            if isinstance(node.op,ast.Mod):
                if left.free_symbols or right.free_symbols or left.is_integer is not True or right.is_integer is not True or right==0:
                    raise ValueError('Modulo needs integer constants and nonzero divisor')
                return s.Mod(left,right)
            raise ValueError('Unsupported operator; use ** for powers')
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in functions:
            if node.keywords or len(node.args)!=1:raise ValueError('Approved expression functions take exactly one argument')
            value=visit(node.args[0],depth+1)
            if guards is not None and value.free_symbols:
                if node.func.id=='log':guards.append(('positive',value))
                if node.func.id=='sqrt':guards.append(('nonnegative',value))
                if node.func.id=='tan':guards.append(('nonzero',s.cos(value)))
            return functions[node.func.id](value)
        raise ValueError('Unsupported expression syntax')
    result=visit(tree.body)
    if s.count_ops(result)>150:raise ValueError('Symbolic expression too complex')
    return result


def real_numeric(expr):
    import sympy as s
    if expr.free_symbols or expr.has(s.Integral,s.Derivative) or expr.is_real is False:
        raise ValueError('No evaluated real numeric result')
    return finite(expr.evalf(16))


def check_guards(guards,domain):
    import sympy as s
    x=s.Symbol('x',real=True)
    for kind,value in guards:
        if kind=='nonzero':
            if s.solveset(value,x,domain=domain)!=s.S.EmptySet:raise ValueError('Original expression has an undefined denominator or tangent')
        else:
            allowed=s.solve_univariate_inequality(value>0 if kind=='positive' else value>=0,x,relational=False)
            if domain.is_subset(allowed) is not True:raise ValueError('Original expression violates a real log/root domain')


def interval(expr,a,b,guards=()):
    import sympy as s
    x=s.Symbol('x',real=True)
    av,bv=real_numeric(a),real_numeric(b)
    if max(abs(av),abs(bv))>1e6:raise ValueError('Bounds must be within [-1e6,1e6]')
    requested=s.Interval(a,b) if av<=bv else s.Interval(b,a)
    domain=s.calculus.util.continuous_domain(expr,x,s.S.Reals)
    if requested.is_subset(domain) is not True:raise ValueError('Only continuous real integrands on the closed interval are supported')
    check_guards(guards,requested)


def zeroes(expr,a,b):
    import sympy as s
    roots=s.solveset(expr,s.Symbol('x',real=True),domain=s.Interval(a,b))
    if not isinstance(roots,s.FiniteSet) or len(roots)>64:raise ValueError('Could not enumerate a bounded finite set of intersections')
    return sorted(list(roots),key=real_numeric)


def symbolic(tool,args):
    import sympy as s
    x=s.Symbol('x',real=True)
    details={}
    if tool=='arithmetic':
        value=expression(args['expression'])
    elif tool=='derivative':
        guards=[]
        value=s.diff(expression(args['expression'],variable=True,guards=guards),x)
        details['derivative']=str(value)
        details['original_domain_constraints']=[kind+': '+str(v) for kind,v in guards]
        if args['at'].strip():
            point=expression(args['at'])
            check_guards(guards,s.FiniteSet(point))
            value=value.subs(x,point)
        else:return {'exact':str(value),'value':None,'details':details}
    elif tool=='definite_integral':
        guards=[]
        integrand=expression(args['expression'],variable=True,guards=guards)
        a,b=expression(args['lower']),expression(args['upper'])
        interval(integrand,a,b,guards)
        value=s.integrate(integrand,(x,a,b))
        details={'lower':str(a),'upper':str(b)}
    else:
        fguards,gguards=[],[]
        f,g=expression(args['f'],variable=True,guards=fguards),expression(args['g'],variable=True,guards=gguards)
        a,b=expression(args['lower']),expression(args['upper'])
        interval(f,a,b,fguards);interval(g,a,b,gguards)
        if real_numeric(a)>=real_numeric(b):raise ValueError('Area/search bounds must increase')
        difference=s.trigsimp(s.expand(f-g))
        roots=zeroes(difference,a,b)
        if args['next_intersection']:
            later=[r for r in roots if real_numeric(r)>real_numeric(a)+1e-10]
            if not later:raise ValueError('No next intersection found inside the supplied search bound')
            b=later[0]
        interior=[r for r in roots if real_numeric(a)+1e-10<real_numeric(r)<real_numeric(b)-1e-10]
        cuts=[a]+interior+[b]
        value=sum(s.Abs(s.integrate(difference,(x,left,right))) for left,right in zip(cuts,cuts[1:]))
        details={'lower':str(a),'upper':str(b),'split_points':[str(r) for r in interior],
                 'difference':str(difference),'next_intersection':args['next_intersection']}
    return {'exact':str(value),'value':real_numeric(value),'details':details}


def execute(plan):
    validate_plan(plan)
    tool,args=plan['tool'],plan['arguments']
    details={}
    if tool in {'arithmetic','derivative','definite_integral','area_between_curves'}:
        result=symbolic(tool,args)
    else:
        if tool=='normal_quantile':
            z=NormalDist().inv_cdf(args['probability'])
            value=args['mean']+args['standard_deviation']*(z if args['tail']=='lower' else -z)
            details={'standard_normal_cutoff':z,'tail':args['tail']}
        elif tool=='normal_probability':
            z=(args['threshold']-args['mean'])/args['standard_deviation']
            value=NormalDist().cdf(z if args['tail']=='lower' else -z)
        elif tool=='student_t_quantile':
            from scipy.stats import t
            value=(t.ppf if args['tail']=='lower' else t.isf)(args['probability'],args['degrees_of_freedom'])
        elif tool=='least_common_multiple':value=math.lcm(*args['values'])
        elif tool=='percent_change':value=100*(args['final']-args['original'])/args['original']
        elif tool=='path_distance':
            dx,dy=0.,0.
            for move in args['moves']:
                direction,distance=move['direction'],move['distance']
                dx+=distance if direction=='east' else -distance if direction=='west' else 0
                dy+=distance if direction=='north' else -distance if direction=='south' else 0
            value=math.hypot(dx,dy);details={'east_displacement':dx,'north_displacement':dy}
        elif tool in {'decay_time','logarithm_base'}:
            typed=typed_evaluate(tool,args)
            value=typed['result'];details={'canonical_expression':typed['expression']}
        else:raise ValueError('No executable tool selected')
        value=finite(value)
        result={'exact':str(value),'value':value,'details':details}
    return {'tool':tool,'arguments':args,**result}
