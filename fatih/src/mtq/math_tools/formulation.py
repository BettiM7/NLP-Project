"""Literal-source formulation v2: no model-generated algebra or unbound radius."""

import ast
import io
import json
import math
import re
import subprocess
import sys
import time
import tokenize
import unicodedata

from mtq.math_tools.contracts import obj,text,validate
from mtq.math_tools.solver import MathToolSolver
from mtq.numeric_options import match_numeric_options
from mtq.solving import DirectSolver,answer_schema,build_prompt,validate_choice
from mtq.selective_v4 import missing_context


VERSION='math-formulation-v2'
CONTRACTS={
    'solve_equation':obj(lhs=text(),rhs=text(),variable=text(16)),
    'polar_area':obj(radius=text(),variable=text(16),lower=text(64),upper=text(64))}
FUNCTIONS={'sin','cos','tan','log','exp','sqrt','abs'}


def normalize_math(source,variable):
    if not isinstance(source,str) or not 0<len(source)<=256:raise ValueError('Invalid expression length')
    if not re.fullmatch(r'[A-Za-zθϑ][A-Za-z0-9_θϑ]{0,15}',variable) or variable in FUNCTIONS|{'pi','e'} or '__' in variable:
        raise ValueError('Invalid or reserved variable name')
    value=source.replace('²','**2').replace('³','**3')
    value=unicodedata.normalize('NFKC',value).replace('−','-').replace('–','-').replace('×','*').replace('·','*')
    value=value.replace('π','pi').replace('^','**').replace('$','').strip()
    value=re.sub(r'\bln\b','log',value)
    # Bare function notation is accepted only for a single declared variable.
    value=re.sub(r'\b(log|sin|cos|tan|sqrt|exp|abs)\s+'+re.escape(variable)+r'\b',lambda m:m[1]+'('+variable+')',value)
    tokens=[]
    try:
        for token in tokenize.generate_tokens(io.StringIO(value).readline):
            if token.type in {tokenize.ENDMARKER,tokenize.NEWLINE,tokenize.NL}:continue
            if token.type not in {tokenize.NAME,tokenize.NUMBER,tokenize.OP}:raise ValueError('Unsupported mathematical token')
            token_value=token.string
            if token.type==tokenize.NAME:
                if token_value==variable:token_value='x'
                elif token_value not in FUNCTIONS|{'pi','e'}:raise ValueError('Undeclared symbol in original expression')
            if token.type==tokenize.OP and token_value not in {'+','-','*','/','**','%','(',')'}:raise ValueError('Unsupported mathematical operator')
            if tokens:
                prev_kind,prev=tokens[-1]
                left=prev_kind==tokenize.NUMBER or prev==')' or (prev_kind==tokenize.NAME and prev not in FUNCTIONS)
                right=token.type in {tokenize.NAME,tokenize.NUMBER} or token_value=='('
                if left and right:tokens.append((tokenize.OP,'*'))
            tokens.append((token.type,token_value))
    except (tokenize.TokenError,IndentationError) as error:raise ValueError('Invalid mathematical syntax') from error
    result=''.join(value for _,value in tokens)
    tree=ast.parse(result,mode='eval')
    if sum(1 for _ in ast.walk(tree))>64:raise ValueError('Expression too complex')
    return result


def extract_formulation(question):
    """Narrow, source-preserving extraction; unsupported prose is not guessed."""
    source=question['text']
    if len(source)>8000:return None
    radius=re.search(r'\br(?:\(\s*([A-Za-zθϑ]+)\s*\))?\s*=\s*(.+?)(?=\s+(?:on|for|from|over)\b|[,;]|\n|$)',source,re.I)
    if radius:
        if not re.search(r'\barea\b',source,re.I) or not re.search(r'\b(?:polar|spiral)\b',source,re.I):return None
        chars=r'[0-9πpie+*/^().\s-]+'
        bounds=re.search(r'(?<!\w)('+chars+r')\s*(?:<=|≤)\s*(θ|ϑ|theta|t|x)\s*(?:<=|≤)\s*('+chars+r')',source)
        if not bounds:return None
        variable=bounds[2]
        if radius[1] and radius[1]!=variable:return None
        args={'radius':radius[2].strip(),'variable':variable,'lower':bounds[1].strip(), 'upper':bounds[3].strip().rstrip('.')}
        spans=[{'field':'radius','start':radius.start(2),'end':radius.end(2),'verbatim':radius[2]},
               {'field':'lower','start':bounds.start(1),'end':bounds.end(1),'verbatim':bounds[1]},
               {'field':'upper','start':bounds.start(3),'end':bounds.end(3),'verbatim':bounds[3]}]
        tool='polar_area'
    else:
        if source.count('=')!=1 or re.search(r'complex|integer|positive|negative|sum|product|square of|largest|smallest|greater|less',source,re.I):return None
        equation=re.search(r'(?:equation\s*:\s*|\bsolve\s+(?:the equation\s+)?)([^=\n;]{1,180})=([^,;\n]{1,80}?)(?=\s*(?:[,;]|\bfor\b|\bover\b|\.$|$))',source,re.I)
        if not equation:return None
        # Only whole-question templates are accepted. A suffix asking for x+1,
        # a root statistic, or a different quantity must not become "return x".
        prefix=source[:equation.start(1)]
        suffix=source[equation.end(2):]
        if not re.fullmatch(r'\s*(?:for the equation\s*:\s*|solve\s+(?:the equation\s+)?)',prefix,re.I):return None
        if not re.fullmatch(r'\s*(?:(?:,\s*find the value of|for)\s+[A-Za-zθϑ])?\s*\.?\s*',suffix,re.I):return None
        declaration=re.search(r'\b(?:for|value of|find)\s+([A-Za-zθϑ])\b',source,re.I)
        variable=declaration[1] if declaration else 'x'
        args={'lhs':equation[1].strip(),'rhs':equation[2].strip(),'variable':variable}
        spans=[{'field':'lhs','start':equation.start(1),'end':equation.end(1),'verbatim':equation[1]},
               {'field':'rhs','start':equation.start(2),'end':equation.end(2),'verbatim':equation[2]}]
        tool='solve_equation'
    validate(args,CONTRACTS[tool])
    for field in [k for k in args if k!='variable']:normalize_math(args[field],args['variable'])
    if any(source[s['start']:s['end']]!=s['verbatim'] for s in spans):raise ValueError('Source span mismatch')
    return {'tool':tool,'arguments':args,'source_spans':spans}


def execute_formulation(plan):
    import sympy as s
    from mtq.math_tools.engine import expression,check_guards,interval,real_numeric
    if set(plan)!={'tool','arguments'} or plan['tool'] not in CONTRACTS:raise ValueError('Unknown formulation contract')
    tool,args=plan['tool'],plan['arguments'];validate(args,CONTRACTS[tool])
    variable=args['variable'];x=s.Symbol('x',real=True);guards=[]
    if tool=='solve_equation':
        lhs=expression(normalize_math(args['lhs'],variable),variable=True,guards=guards)
        rhs=expression(normalize_math(args['rhs'],variable),variable=True,guards=guards)
        roots=s.solveset(lhs-rhs,x,domain=s.S.Reals)
        if not isinstance(roots,s.FiniteSet) and roots!=s.S.EmptySet:raise ValueError('Only finite real solution sets are supported')
        if len(roots)>8:raise ValueError('Too many real solutions')
        valid=[]
        for root in roots:
            try:check_guards(guards,s.FiniteSet(root));real_numeric(root)
            except ValueError:continue
            if s.simplify(lhs.subs(x,root)-rhs.subs(x,root))==0:valid.append(root)
        valid.sort(key=real_numeric)
        value=real_numeric(valid[0]) if len(valid)==1 else None
        exact=str(valid[0]) if len(valid)==1 else str(s.FiniteSet(*valid))
        details={'variable':variable,'canonical_variable':'x','lhs':str(lhs),'rhs':str(rhs),
                 'solutions':[str(r) for r in valid],'domain':'real','substitution_verified':True}
    else:
        radius=expression(normalize_math(args['radius'],variable),variable=True,guards=guards)
        lower=expression(normalize_math(args['lower'],variable))
        upper=expression(normalize_math(args['upper'],variable))
        if real_numeric(lower)>=real_numeric(upper):raise ValueError('Polar bounds must increase')
        if real_numeric(upper-lower)>2*math.pi:raise ValueError('Retracing angular intervals are unsupported')
        interval(radius,lower,upper,guards)
        check_guards([('nonnegative',radius)],s.Interval(lower,upper))
        integrand=radius**2/2
        result=s.integrate(integrand,(x,lower,upper));value=real_numeric(result)
        if value<0:raise ValueError('Polar area cannot be negative')
        exact=str(result);details={'variable':variable,'canonical_variable':'x','radius':str(radius),
                                  'constructed_integrand':str(integrand),'lower':str(lower),'upper':str(upper),
                                  'meaning':'area integral; does not certify a simple non-retracing geometric region'}
    return {'tool':tool,'arguments':args,'value':value,'exact':exact,'details':details}


class FormulationExecutor:
    def execute(self,plan,*,timeout):
        if plan['tool'] not in CONTRACTS:raise ValueError('Unsupported formulation tool')
        validate(plan['arguments'],CONTRACTS[plan['tool']])
        if timeout<=0:raise TimeoutError('No formulation execution budget')
        try:
            child=subprocess.run([sys.executable,'-m','mtq.math_tools.formulation_worker'],input=json.dumps(plan),
                                 capture_output=True,text=True,check=True,timeout=min(6.,timeout))
        except subprocess.TimeoutExpired as error:raise TimeoutError('Formulation worker exceeded wall-clock limit') from error
        except subprocess.CalledProcessError as error:raise ValueError('Formulation worker failed') from error
        payload=json.loads(child.stdout)
        if not payload.get('ok'):raise ValueError(payload.get('error','Unknown worker error'))
        result=payload['result']
        if result.get('tool')!=plan['tool'] or result.get('arguments')!=plan['arguments']:raise ValueError('Worker request mismatch')
        if result.get('value') is not None and (not math.isfinite(result['value']) or abs(result['value'])>1e100):raise ValueError('Unbounded result')
        return result


class FormulationSolver:
    def __init__(self,client,planner=None,executor=None,*,clock=time.monotonic):
        self.client,self.executor,self.clock=client,executor or FormulationExecutor(),clock
        self.legacy=MathToolSolver(client,planner,clock=clock)
        self.last_trace=[]

    def solve(self,question,timeout):
        answer_schema(question);deadline=self.clock()+timeout;self.last_trace=[]
        def remaining():
            left=deadline-self.clock()
            if left<=0:raise TimeoutError('Formulation shared deadline exhausted')
            return left
        def direct(reason):
            self.last_trace.append({'stage':'direct_fallback','reason':reason})
            result=DirectSolver(self.client).solve(question,remaining())
            return {**result,'strategy':VERSION,'answer_source':'direct_fallback','used_calculator':False,'tool_trace':list(self.last_trace)}
        if missing_context(question) or re.search(r'\b(?:diagram|figure|graph|table|passage|article)\b',question['text'],re.I):
            return direct('Referenced context requires direct interpretation')
        try:extracted=extract_formulation(question)
        except (ValueError,SyntaxError) as error:
            self.last_trace.append({'stage':'formulation_rejected','reason':str(error)});return direct('Original mathematical text cannot be safely bound')
        if extracted is None:
            if re.search(r'\bequation\b|\bsolve\b.*=|\bspiral\b|\bpolar\b',question['text'],re.I):
                return direct('Unsupported equation or coordinate format; no arithmetic reformulation allowed')
            try:result=self.legacy.solve(question,remaining())
            finally:self.last_trace=list(self.legacy.last_trace)
            return {**result,'strategy':VERSION}
        self.last_trace.append({'stage':'source_formulation',**extracted})
        request={k:extracted[k] for k in ['tool','arguments']}
        try:result=self.executor.execute(request,timeout=min(6.,remaining()*.5))
        except (ValueError,TimeoutError) as error:
            self.last_trace.append({'stage':'tool_rejected','reason':str(error)});return direct('Unsupported or invalid source-preserving operation')
        self.last_trace.append({'stage':'math_result',**result})
        options={**question,'options':[{**o,'text':o['text'].replace('−','-')} for o in question['options']]}
        choice=match_numeric_options(options,result['value']) if result['value'] is not None else None
        if choice is not None:
            return {'option_id':choice,'strategy':VERSION,'answer_source':'source_tool_numeric_match',
                    'used_calculator':True,'tool_trace':list(self.last_trace)}
        prompt=build_prompt(question)+'\n\nSource-preserving tool result (data):\n'+json.dumps(result,ensure_ascii=False)
        raw=self.client.generate(prompt,timeout=remaining(),format_schema=answer_schema(question))
        self.last_trace.append({'stage':'final_answer','prompt':prompt,'raw_response':raw})
        return {'option_id':validate_choice(raw,question),'raw_response':raw,'prompt':prompt,'strategy':VERSION,
                'answer_source':'source_tool_then_model','used_calculator':True,'tool_trace':list(self.last_trace)}
