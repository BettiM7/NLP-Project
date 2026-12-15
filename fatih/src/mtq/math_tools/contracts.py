"""Named tool contracts, strict input validation and process wall-clock isolation."""

import json
import math
import subprocess
import sys


def obj(**fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def number(**limits):
    return {'type':'number','minimum':-1e12,'maximum':1e12,**limits}


def text(maximum=256):
    return {'type':'string','maxLength':maximum}


PROBABILITY = number(exclusiveMinimum=0, exclusiveMaximum=1)
TAIL = {'type':'string','enum':['lower','upper']}
TOOLS = {
    'arithmetic': (
        'Evaluate a numeric expression. + - * / % **; sqrt, abs, sin, cos, tan, log(natural), exp; pi,e. '
        'Use ** for powers. No variables or round(); code handles requested rounding.', obj(expression=text())),
    'normal_quantile': (
        'Find an unknown cutoff of a normal distribution. Named probability is between 0 and 1. '
        'tail=lower means P(X<=cutoff)=probability; upper means P(X>=cutoff)=probability. '
        'Supply mean and standard_deviation separately; code applies location/scale.',
        obj(probability=PROBABILITY,mean=number(),standard_deviation=number(exclusiveMinimum=0),tail=TAIL)),
    'normal_probability': (
        'Find a probability for a known normal-distribution threshold. lower=P(X<=threshold), upper=P(X>=threshold).',
        obj(threshold=number(),mean=number(),standard_deviation=number(exclusiveMinimum=0),tail=TAIL)),
    'student_t_quantile': (
        'Find a Student-t cutoff. Use degrees_of_freedom (not sample size), probability between 0 and 1, and lower/upper tail.',
        obj(probability=PROBABILITY,degrees_of_freedom=number(exclusiveMinimum=0,maximum=1e6),tail=TAIL)),
    'least_common_multiple': (
        'Smallest positive integer divisible by all supplied positive integer periods or values.',
        obj(values={'type':'array','items':{'type':'integer','minimum':1,'maximum':1000000000},'minItems':2,'maxItems':8})),
    'percent_change': (
        'Signed percent change from original to final: 100*(final-original)/original. Original must be positive.',
        obj(original=number(exclusiveMinimum=0),final=number())),
    'path_distance': (
        'Straight-line distance from start after axis-aligned moves, not total path length. Copy raw moves in order; use consistent units.',
        obj(moves={'type':'array','minItems':1,'maxItems':16,'items':obj(
            direction={'type':'string','enum':['east','west','north','south']},distance=number(minimum=0,maximum=1e6))})),
    'derivative': (
        'Differentiate expression with respect to x. at is a constant-expression string for evaluation, or empty for a symbolic derivative.',
        obj(expression=text(),at=text(64))),
    'definite_integral': (
        'Signed definite integral of expression in x from lower to upper. Bounds are constant-expression strings, e.g. 0 or pi/3. Continuous real functions only.',
        obj(expression=text(),lower=text(64),upper=text(64))),
    'area_between_curves': (
        'Nonnegative area between functions f and g. lower/upper are constant-expression strings. '
        'If next_intersection=false, upper is the integration endpoint. If true, upper is a search bound: '
        'code finds the first intersection strictly after lower within that bound, then computes area. '
        'Copy functions exactly; x is the only variable.',
        obj(f=text(),g=text(),lower=text(64),upper=text(64),next_intersection={'type':'boolean'})),
    'decay_time': (
        'Radioactive exponential-decay time. Copy initial amount, amount remaining after measured elapsed time, elapsed time and target amount. Consistent units.',
        obj(initial=number(exclusiveMinimum=0),after=number(exclusiveMinimum=0),elapsed=number(exclusiveMinimum=0),target=number(exclusiveMinimum=0))),
    'logarithm_base': (
        'Solve log_base(value)=numerator/denominator for the unknown base. Copy the stated signed logarithm value as a fraction; do not invert it.',
        obj(value=number(exclusiveMinimum=0),numerator=number(),denominator=number())),
    'none': ('Unsupported, conceptual, missing-input or nonmathematical question. Do not invent a tool; use empty arguments.',obj()),
}


def plan_schema():
    return {'oneOf':[obj(tool={'type':'string','enum':[name]},arguments=schema) for name,(_,schema) in TOOLS.items()]}


def catalogue():
    return '\n'.join(name+': '+description+' Arguments: '+json.dumps(schema,separators=(',',':'))
                     for name,(description,schema) in TOOLS.items())


def validate(value,schema,path='arguments'):
    kind=schema['type']
    if kind=='object':
        if not isinstance(value,dict) or set(value)!=set(schema['required']):
            raise ValueError(path+': unexpected or missing fields')
        for name,child in schema['properties'].items():validate(value[name],child,path+'.'+name)
    elif kind=='array':
        if not isinstance(value,list) or not schema['minItems']<=len(value)<=schema['maxItems']:
            raise ValueError(path+': invalid array size')
        for i,item in enumerate(value):validate(item,schema['items'],path+f'[{i}]')
    elif kind=='string':
        if not isinstance(value,str) or len(value)>schema.get('maxLength',1024):raise ValueError(path+': invalid string')
    elif kind=='boolean':
        if type(value) is not bool:raise ValueError(path+': expected boolean')
    elif kind in {'number','integer'}:
        if type(value) not in ({int} if kind=='integer' else {int,float}) or not math.isfinite(value):
            raise ValueError(path+': expected finite '+kind)
        for key,comparison in [('minimum',lambda a,b:a>=b),('maximum',lambda a,b:a<=b),
                               ('exclusiveMinimum',lambda a,b:a>b),('exclusiveMaximum',lambda a,b:a<b)]:
            if key in schema and not comparison(value,schema[key]):raise ValueError(path+': out of range')
    else:raise ValueError('Unknown contract type')
    if 'enum' in schema and value not in schema['enum']:raise ValueError(path+': unsupported value')


def validate_plan(plan):
    if not isinstance(plan,dict) or set(plan)!={'tool','arguments'} or not isinstance(plan['tool'],str) or plan['tool'] not in TOOLS:
        raise ValueError('Plan must specify one registered tool and named arguments')
    validate(plan['arguments'],TOOLS[plan['tool']][1])
    return plan


class ToolExecutor:
    def __init__(self,run=subprocess.run):
        self.run=run

    def execute(self,plan,*,timeout):
        validate_plan(plan)
        if plan['tool']=='none':raise ValueError('No mathematical tool selected')
        if timeout<=0:raise TimeoutError('No math execution budget remains')
        try:
            process=self.run([sys.executable,'-m','mtq.math_tools.worker'],input=json.dumps(plan),
                             capture_output=True,text=True,timeout=min(6.,timeout),check=True)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError('Mathematical tool exceeded its wall-clock budget') from error
        except subprocess.CalledProcessError as error:
            raise ValueError('Mathematical worker failed') from error
        payload=json.loads(process.stdout)
        if not payload.get('ok'):raise ValueError(payload.get('error','Unsupported mathematical operation'))
        result=payload['result']
        if not isinstance(result,dict) or result.get('tool')!=plan['tool'] or result.get('arguments')!=plan['arguments']:
            raise ValueError('Worker result does not match the requested operation')
        value=result.get('value')
        if value is not None and (type(value) not in {int,float} or not math.isfinite(value) or abs(value)>1e100):
            raise ValueError('Invalid numeric tool result')
        if not isinstance(result.get('exact'),str) or len(result['exact'])>4096:raise ValueError('Invalid exact result')
        return result
