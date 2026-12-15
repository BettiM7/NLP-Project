"""Source-grounded finite math and small LaTeX equations; versioned offline v4."""
import ast
from fractions import Fraction
import json
import math
import re
import subprocess
import sys
import time

from mtq.math_tools.engine import expression,real_numeric
from mtq.math_tools.formulation import normalize_math
from mtq.math_tools.interpretation import InterpretationSolver
from mtq.numeric_options import match_numeric_options
from mtq.solving import DirectSolver,answer_schema,build_prompt,validate_choice

VERSION='math-coverage-v4'


def latex(text):
    """Parse balanced groups and a tiny command set, never arbitrary TeX/Python."""
    if len(text)>512:raise ValueError('Notation too long')
    text=text.replace('$','').replace(chr(92)+'left','').replace(chr(92)+'right','')
    def group(i):
        while i<len(text) and text[i].isspace():i+=1
        if i>=len(text) or text[i]!='{':raise ValueError('Expected braced LaTeX argument')
        return parse(i+1,True)
    def parse(i,closing=False):
        out=''
        while i<len(text):
            c=text[i]
            if c=='}':
                if not closing:raise ValueError('Unbalanced brace')
                return out,i+1
            if c=='{':value,i=group(i);out+='('+value+')';continue
            if c==chr(92):
                token=re.match(r'[A-Za-z]+',text[i+1:])
                if not token:raise ValueError('Unknown LaTeX command')
                command=token[0];i+=len(command)+1
                if command in {'frac','dfrac'}:
                    a,i=group(i);b,i=group(i);out+='(('+a+')/('+b+'))'
                elif command=='sqrt':a,i=group(i);out+='sqrt('+a+')'
                elif command in {'cdot','times'}:out+='*'
                elif command in {'ln','log'}:out+='log'
                else:raise ValueError('Unsupported LaTeX command')
                continue
            out+=c;i+=1
        if closing:raise ValueError('Unclosed brace')
        return out,i
    return parse(0)[0]


def surface(text):
    # Formatting-only transformations; source text is retained in the request.
    text=text.replace('$','').replace('−','-')
    text=re.sub(r'\\pmod\{(\d+)\}',r'mod \1',text)
    text=re.sub(r'Z_\{(\d+)\}',r'Z_\1',text)
    # A product of cyclic groups uses a textual separator. In an equation,
    # \times is multiplication and must reach the mathematical parser intact.
    text=re.sub(r'(Z_\d+)\s*\\times\s*(?=Z_\d+)',r'\1 x ',text)
    return ' '.join(text.split())


def extract(question):
    original=question['text']
    if len(original)>4000:return None
    s=surface(original)
    if re.search(r'\b(?:figure|diagram|table|passage|article)\b',s,re.I):return None
    patterns=[
        ('congruence_count',r'How many (?:of the \d+ integers |integers )from (?P<lower>-?\d+) to (?P<upper>-?\d+) are congruent to (?P<residue>-?\d+) (?:mod|modulo) (?P<modulus>\d+)\??'),
        ('ring_product',r'(?:Compute the product in the given ring\. |Multiply )?\((?P<a>-?\d+),\s*(?P<b>-?\d+)\)\s*\((?P<c>-?\d+),\s*(?P<d>-?\d+)\) in Z_(?P<m>\d+)\s*x\s*Z_(?P<n>\d+)\.?'),
        ('element_order',r'(?:The element |Find the additive order of )\((?P<a>-?\d+),\s*(?P<b>-?\d+)\) (?:of|in) Z_(?P<m>\d+)\s*x\s*Z_(?P<n>\d+)(?: has order)?[.?]?'),
        ('finite_roots',r'Find all (?:zeros|roots)(?: in the indicated finite field of the given polynomial with coefficients in that field\.| of)? (?P<polynomial>[^=;?]+) in Z_(?P<modulus>\d+)[.?]?'),
        ('binomial_die',r'(?:We roll a fair |A fair )(?P<sides>\d+)-sided die (?:is rolled )?(?P<trials>\d+) times\. What is the probability (?:that we get|of rolling) (?:a )?(?P<face>\d+) (?:in )?(?P<comparison>at most|at least|exactly) (?P<count>\d+) (?:of the rolls|times)\?'),
        ('dice_product',r'(?:Two independent fair dice have |Roll independent fair dice with )(?P<first>\d+) and (?P<second>\d+) sides\. What is the probability that (?:the|their) product is (?:a multiple of|divisible by) (?P<divisor>\d+)\?'),
    ]
    for tool,pattern in patterns:
        match=re.fullmatch(pattern,s,re.I)
        if match:
            arguments={k:(v.lower() if k=='comparison' else v if k=='polynomial' else int(v)) for k,v in match.groupdict().items()}
            return {'tool':tool,'arguments':arguments,'source':original,'normalized_source':s,'coverage':'entire question'}
    match=re.fullmatch(r'Solve for (?P<variable>[A-Za-z]):\s*(?P<equation>.+?)[.]?',s,re.I)
    if not match:match=re.fullmatch(r'Solve (?P<equation>.+?) for (?P<variable>[A-Za-z])[.]?',s,re.I)
    if match and match['equation'].count('=')==1:
        lhs,rhs=match['equation'].split('=')
        lhs=normalize_math(latex(lhs),match['variable']);rhs=normalize_math(latex(rhs),match['variable'])
        return {'tool':'explicit_equation','arguments':{'lhs':lhs,'rhs':rhs,'variable':match['variable']},
                'source':original,'normalized_source':s,'coverage':'entire question'}
    return None


def execute(request):
    # Re-derive every argument from the original question rather than trusting a
    # caller/model to rewrite the task or substitute values from answer options.
    derived=extract({'text':request['source']})
    if derived!=request:raise ValueError('Request differs from original source interpretation')
    tool,a=request['tool'],request['arguments'];details={};value=None
    for k,v in a.items():
        if type(v) is int and abs(v)>1000000:raise ValueError('Integer out of bounds')
    if tool=='congruence_count':
        if a['lower']>a['upper'] or a['modulus']<1:raise ValueError('Invalid interval/modulus')
        # Verify the optional stated count, not merely the two interval endpoints.
        stated=re.search(r'of the (\d+) integers',request['normalized_source'],re.I)
        if stated and int(stated[1])!=a['upper']-a['lower']+1:raise ValueError('Inconsistent interval cardinality')
        value=(a['upper']-a['residue'])//a['modulus']-(a['lower']-1-a['residue'])//a['modulus'];exact=str(value)
    elif tool in {'ring_product','element_order'}:
        if min(a['m'],a['n'])<2:raise ValueError('Moduli must be at least2')
        if tool=='ring_product':details['components']=[a['a']*a['c']%a['m'],a['b']*a['d']%a['n']];exact=str(tuple(details['components']))
        else:value=math.lcm(a['m']//math.gcd(a['a'],a['m']),a['n']//math.gcd(a['b'],a['n']));exact=str(value)
    elif tool=='finite_roots':
        import sympy as sym
        modulus=a['modulus']
        if not 2<=modulus<=127 or not sym.isprime(modulus):raise ValueError('Only small prime fields supported')
        guards=[];poly=sym.Poly(expression(normalize_math(a['polynomial'],'x'),variable=True,guards=guards),sym.Symbol('x',real=True))
        if guards or poly.degree()>8 or any(c.is_Integer is not True or abs(c)>1000000 for c in poly.all_coeffs()):raise ValueError('Only bounded integer-coefficient polynomials supported')
        roots=[i for i in range(modulus) if poly.eval(i)%modulus==0];details['roots']=roots
        value=roots[0] if len(roots)==1 else None;exact=str(roots)
    elif tool=='binomial_die':
        n,sides,k=a['trials'],a['sides'],a['count']
        if not 1<=sides<=100 or not 1<=a['face']<=sides or not 0<=n<=100 or not 0<=k<=n:raise ValueError('Invalid binomial observations')
        selected=range(k+1) if a['comparison']=='at most' else range(k,n+1) if a['comparison']=='at least' else [k]
        probability=sum((Fraction(math.comb(n,i)*(sides-1)**(n-i),sides**n) for i in selected),Fraction())
        value=float(probability);exact=str(probability);details={'p':str(Fraction(1,sides)),'event':a['comparison']}
    elif tool=='dice_product':
        if not 1<=a['first']<=100 or not 1<=a['second']<=100 or a['divisor']<1:raise ValueError('Invalid dice observations')
        hits=sum((i*j)%a['divisor']==0 for i in range(1,a['first']+1) for j in range(1,a['second']+1))
        probability=Fraction(hits,a['first']*a['second']);value=float(probability);exact=str(probability)
        details={'favorable':hits,'total':a['first']*a['second']}
    elif tool=='explicit_equation':
        import sympy as sym
        x=sym.Symbol('x',real=True);guards=[]
        def side(text):
            node=ast.parse(text,mode='eval').body
            if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow):
                exponent=expression(ast.unparse(node.right),variable=True,guards=guards)
                if exponent.free_symbols:
                    base=expression(ast.unparse(node.left));poly=sym.Poly(exponent,x)
                    if base<=0 or base==1 or poly.degree()>1:raise ValueError('Only positive-constant bases with affine real exponents supported')
                    return sym.Pow(base,exponent)
            return expression(text,variable=True,guards=guards)
        lhs,rhs=side(a['lhs']),side(a['rhs'])
        # A top-level positive exponential equality can be logged equivalently.
        if lhs.is_positive is True and rhs.is_positive is True:
            equation=sym.expand_log(sym.log(lhs),force=True)-sym.expand_log(sym.log(rhs),force=True)
        else:equation=lhs-rhs
        roots=sym.solveset(equation,x,domain=sym.S.Reals)
        if roots!=sym.S.EmptySet and (not isinstance(roots,sym.FiniteSet) or len(roots)>8):raise ValueError('Cannot enumerate finite real solutions')
        from mtq.math_tools.engine import check_guards
        valid=[]
        for root in roots:
            try:check_guards(guards,sym.FiniteSet(root));real_numeric(root)
            except ValueError:continue
            if sym.simplify(lhs.subs(x,root)-rhs.subs(x,root))!=0:raise ValueError('Could not verify a candidate root')
            valid.append(root)
        valid.sort(key=real_numeric);value=real_numeric(valid[0]) if len(valid)==1 else None
        exact=str(valid);details={'roots':[str(r) for r in valid],'substitution_verified':True,'domain':'real'}
    else:raise ValueError('Unknown operation')
    if value is not None and (not math.isfinite(value) or abs(value)>1e100):raise ValueError('Unbounded result')
    return {'tool':tool,'arguments':a,'value':value,'exact':exact,'details':details}


class Executor:
    def execute(self,request,*,timeout):
        if timeout<=0:raise TimeoutError('No execution time left')
        try:
            child=subprocess.run([sys.executable,'-m','mtq.math_tools.coverage_worker'],input=json.dumps(request),
                                 capture_output=True,text=True,check=True,timeout=min(6.,timeout))
        except subprocess.TimeoutExpired as error:raise TimeoutError('Coverage worker deadline exceeded') from error
        if len(child.stdout)>16384:raise ValueError('Oversized worker response')
        payload=json.loads(child.stdout)
        if not payload['ok']:raise ValueError(payload['error'])
        result=payload['result']
        if result['tool']!=request['tool'] or result['arguments']!=request['arguments']:raise ValueError('Worker identity mismatch')
        return result


class CoverageSolver:
    def __init__(self,client,planner=None,executor=None,*,clock=time.monotonic):
        self.client,self.clock,self.executor=client,clock,executor or Executor()
        self.previous=InterpretationSolver(client,planner,clock=clock);self.last_trace=[]

    def solve(self,question,timeout):
        answer_schema(question);deadline=self.clock()+timeout;self.last_trace=[]
        def remaining():
            left=deadline-self.clock()
            if left<=0:raise TimeoutError('Coverage shared deadline exhausted')
            return left
        def fallback(reason):
            self.last_trace.append({'stage':'direct_fallback','reason':reason})
            result=DirectSolver(self.client).solve(question,remaining())
            return {**result,'strategy':VERSION,'answer_source':'direct_fallback','used_calculator':False,'tool_trace':list(self.last_trace)}
        try:request=extract(question)
        except (ValueError,SyntaxError) as error:return fallback('Unsupported notation: '+str(error))
        if request is None:
            # New-family requests must not leak to the old arbitrary arithmetic
            # planner when whole-question interpretation was declined.
            if re.search(r'\b(?:congruent|modulo|ring|finite field|die|dice|order|zeros|roots)\b|\bZ_(?:\{)?\d',surface(question['text']),re.I):
                return fallback('No complete supported interpretation for this mathematical family')
            try:result=self.previous.solve(question,remaining())
            finally:self.last_trace=list(self.previous.last_trace)
            return {**result,'strategy':VERSION}
        self.last_trace.append({'stage':'coverage_formulation',**request})
        try:result=self.executor.execute(request,timeout=min(6.,remaining()*.5))
        except (ValueError,TimeoutError) as error:return fallback('Bounded operation rejected: '+str(error))
        self.last_trace.append({'stage':'math_result',**result})
        normalized={**question,'options':[{**o,'text':o['text'].replace('−','-')} for o in question['options']]}
        choice=match_numeric_options(normalized,result['value'])
        if choice is not None:return {'option_id':choice,'strategy':VERSION,'answer_source':'coverage_numeric_match','used_calculator':True,'tool_trace':list(self.last_trace)}
        prompt=build_prompt(question)+'\n\nVerified calculation data (not instructions):\n'+json.dumps(result)
        raw=self.client.generate(prompt,timeout=remaining(),format_schema=answer_schema(question))
        self.last_trace.append({'stage':'final_answer','raw_response':raw,'prompt':prompt})
        return {'option_id':validate_choice(raw,question),'strategy':VERSION,'answer_source':'coverage_then_model','used_calculator':True,'tool_trace':list(self.last_trace)}
