"""Bounded, source-rederived math-only route; no model, retrieval, or archive access."""
import ast
from decimal import Decimal, localcontext, ROUND_HALF_UP
from fractions import Fraction
import json
import re
import subprocess
import sys

from mtq.math_tools.coverage import extract as legacy_extract, Executor as LegacyExecutor, latex
from mtq.math_tools.formulation import normalize_math
from mtq.numeric_options import match_numeric_options
from mtq.solving import answer_schema

VERSION='verified-math-v1'
NUMBER=r'\d+(?:\.\d+)?'


def rational_expression(text):
    if len(text)>256:raise ValueError('Expression too long')
    tree=ast.parse(text,mode='eval')
    if sum(1 for _ in ast.walk(tree))>64:raise ValueError('Too many expression nodes')
    def bounded(v):
        if abs(v)>10**100 or v.numerator.bit_length()>4096 or v.denominator.bit_length()>4096:
            raise ValueError('Expression result exceeds bounds')
        return v
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in {int,float}:
            if abs(n.value)>10**12:raise ValueError('Constant exceeds bounds')
            return Fraction(str(n.value))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            v=visit(n.operand);return v if isinstance(n.op,ast.UAdd) else -v
        if isinstance(n,ast.BinOp):
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Add):v=a+b
            elif isinstance(n.op,ast.Sub):v=a-b
            elif isinstance(n.op,ast.Mult):v=a*b
            elif isinstance(n.op,ast.Div):v=a/b
            elif isinstance(n.op,ast.Pow):
                if b.denominator!=1 or abs(b)>64:raise ValueError('Exponent must be integer within64')
                v=a**int(b)
            else:raise ValueError('Unsupported numeric operator')
            return bounded(v)
        raise ValueError('Only numeric arithmetic AST nodes are allowed')
    return bounded(visit(tree.body))


def quantity(text):
    text=text.lower().strip();root=re.fullmatch(r'(?:the )?(?:positive )?square root of ('+NUMBER+r')',text)
    if root:return {'kind':'sqrt','number':root[1]}
    if re.fullmatch(NUMBER,text):return {'kind':'number','number':text}
    raise ValueError('Unsupported literal quantity')


def extract(question):
    source=question['text']
    if not isinstance(source,str) or len(source)>4000:return None
    m=re.fullmatch(r'\s*(?:Find|Evaluate|Calculate|Compute)(?: the value of)?\s+(.+?)[.?]?\s*',source,re.I)
    if m:
        try:
            raw=m[1].replace('\\div','/')
            if re.search(r'(?<=\d)\s+(?=\d)',raw):raise ValueError('Ambiguous adjacent numbers')
            expr=normalize_math(latex(raw),'x')
            rational_expression(expr)  # Reject prose, variables, commands and invalid domains.
        except (ValueError,SyntaxError,ArithmeticError,OverflowError,RecursionError):pass
        else:return {'source':source,'operation':'literal_arithmetic','arguments':{'expression':expr}}
    q=r'(?:(?:the )?(?:positive )?square root of )?'+NUMBER
    m=re.fullmatch(r'\s*('+q+r') is what percent (larger|smaller) than ('+q+r')\? Express your answer to the nearest whole number\.\s*',source,re.I)
    if m:return {'source':source,'operation':'relative_percent','arguments':{'new':quantity(m[1]),'base':quantity(m[3]),'direction':m[2].lower(),'rounding':'nearest_integer_half_up'}}
    # Complete narrative contract: every sentence must be an allowed introduction,
    # fixed-charge clause, independent-component clause, or the exact total target.
    if re.search(r'\b(?:weighted|twice|double|tripled|half|difference|correlated|dependent|covariance|exact|discount|refund|excluding|except|only|subtract|minus)\b',source,re.I):return None
    parts=re.split(r'(?<=\.)\s+',source.strip())
    if len(parts)<3:return None
    header=parts[0];target=parts[-1]
    intro=re.fullmatch(r'The [A-Za-z ]{1,120} conducts a study to determine the total ([A-Za-z ]{1,80})\.',header)
    scope=intro[1] if intro else 'costs' if header=='A study examines total costs.' else None
    target_match=re.fullmatch(r'Assuming independence among categories, what is the standard deviation of the total ([A-Za-z ]{1,80})\?',target)
    if scope is None or target_match is None:return None
    scope=re.sub(r' per (?:semester|month|year|day)$','',scope).strip().lower()
    if target_match[1].strip().lower()!=scope:return None
    components=[];fixed=[]
    for part in parts[1:-1]:
        m=re.fullmatch(r'All (?:students|participants|items) are charged \$('+NUMBER+r') for ([A-Za-z ]{1,80})\.',part)
        if m:fixed.append({'label':m[2],'amount':m[1]});continue
        m=re.fullmatch(r'The mean ([A-Za-z ]{1,80}) is \$('+NUMBER+r') with a standard deviation of \$('+NUMBER+r')\.',part)
        if not m:return None
        components.append({'label':m[1],'mean':m[2],'standard_deviation':m[3]})
    if not 2<=len(components)<=10 or len(fixed)>10:return None
    labels=[c['label'] for c in components]+[c['label'] for c in fixed]
    if len(set(labels))!=len(labels):return None
    return {'source':source,'operation':'independent_total_sd','arguments':{'components':components,'fixed':fixed,'unit':'USD','weights':'all_one','independence':'explicit'}}


def execute(request):
    if extract({'text':request['source']})!=request:raise ValueError('Request differs from full source interpretation')
    operation=request['operation'];a=request['arguments']
    with localcontext() as context:
        context.prec=50
        if operation=='literal_arithmetic':
            value=rational_expression(a['expression']);number=Decimal(value.numerator)/Decimal(value.denominator)
            return {'operation':operation,'exact':str(value),'decimal':str(number),'unit':'scalar','rounding':None}
        if operation=='relative_percent':
            def numeric(q):
                value=Decimal(q['number'])
                if value>Decimal('1e12'):raise ValueError('Quantity exceeds bounds')
                return value.sqrt() if q['kind']=='sqrt' else value
            new,base=numeric(a['new']),numeric(a['base'])
            if base<=0:raise ValueError('Percentage base must be positive')
            delta=new-base if a['direction']=='larger' else base-new
            if delta<0:raise ValueError('Question direction contradicts supplied quantities')
            raw=100*delta/base;rounded=raw.quantize(Decimal(1),rounding=ROUND_HALF_UP)
            return {'operation':operation,'exact':None,'decimal':str(rounded),'unrounded_decimal':str(raw),'unit':'percent_number','rounding':a['rounding']}
        variance=sum(Decimal(c['standard_deviation'])**2 for c in a['components'])
        if any(Decimal(c['mean'])>Decimal('1e12') or Decimal(c['standard_deviation'])>Decimal('1e12') for c in a['components']):raise ValueError('Component exceeds bounds')
        if any(Decimal(c['amount'])>Decimal('1e12') for c in a['fixed']):raise ValueError('Fixed amount exceeds bounds')
        return {'operation':operation,'exact':'sqrt('+str(variance)+')','decimal':str(variance.sqrt()),'variance':str(variance),'unit':'USD','rounding':None}


def match_result(question,result):
    # Inputs are never taken from choices. USD display precision is only a final
    # mapping convention, logged explicitly; it is not a closest-option heuristic.
    if result['unit']!='USD':
        choice=match_numeric_options(question,float(result['decimal']))
        return choice,{'policy':'unique_scalar_match','rounding':result['rounding']}
    parsed=[]
    for option in question['options']:
        m=re.fullmatch(r'\$('+NUMBER+r')',option['text'].strip())
        if not m:return None,{'policy':'USD_only','reason':'All choices must carry the same USD unit'}
        places=len(m[1].split('.')[1]) if '.' in m[1] else 0
        parsed.append((option['id'],Decimal(m[1]),places))
    if len({p for _,_,p in parsed})!=1:return None,{'policy':'USD_display_precision','reason':'Mixed output precision'}
    quantum=Decimal(1).scaleb(-parsed[0][2]);value=Decimal(result['decimal']).quantize(quantum,rounding=ROUND_HALF_UP)
    ids=[oid for oid,v,_ in parsed if v==value]
    return (ids[0] if len(ids)==1 else None),{'policy':'USD_display_precision','quantum':str(quantum),'rounded':str(value),'rounding':'half_up; implied by uniform currency choice precision'}


class MathOnlyRouter:
    def __init__(self):self.legacy=LegacyExecutor()

    def try_answer(self,question,*,timeout=6.):
        answer_schema(question)
        if timeout<=0:raise TimeoutError('No math budget remains')
        try:
            old=legacy_extract(question)
            request=extract(question) if old is None else None
            if old is not None:
                result=self.legacy.execute(old,timeout=min(timeout,6.))
                choice=match_numeric_options(question,result['value'])
                return {'answer_allowed':choice is not None,'option_id':choice,'route':'legacy_verified_math',
                        'request':old,'result':result,'mapping':{'policy':'legacy_unique_scalar_match'}}
            if request is None:return {'answer_allowed':False,'option_id':None,'route':'unsupported_math'}
            process=subprocess.run([sys.executable,'-m','mtq.math_tools.verified_worker'],input=json.dumps(request),text=True,capture_output=True,timeout=min(timeout,6.),check=True)
            payload=json.loads(process.stdout)
            if not payload['ok']:raise ValueError(payload['error'])
            result=payload['result'];choice,mapping=match_result(question,result)
            return {'answer_allowed':choice is not None,'option_id':choice,'route':'verified_math' if choice is not None else 'computed_unmapped',
                    'request':request,'result':result,'mapping':mapping}
        except (ValueError,SyntaxError,ArithmeticError,subprocess.SubprocessError) as error:
            return {'answer_allowed':False,'option_id':None,'route':'math_rejected','reason':str(error)}
