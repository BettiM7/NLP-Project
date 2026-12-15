"""Strict cardinal grammar for experimental voice math; v1 remains reproducible.

Only conjunctions before a nonzero sub-hundred remainder after a scale are
accepted. This avoids silently changing malformed ASR into a verified equation.
"""
import math,re,time
from copy import deepcopy
from mtq.voice_statement_grid import normalize_grid_labels,truth_grid
from mtq.voice_text import integer_words,ONES,TENS
from mtq.typed_answers import unique_option,truth_tuple
from mtq.math_tools.verified import rational_expression

WORDS={w:i for i,w in enumerate(ONES)}|{w:i*10 for i,w in enumerate(TENS) if i>=2}


def integer(text):
 text=text.casefold().strip()
 if re.fullmatch(r'-?\d+',text):
  n=int(text)
  if abs(n)>1_000_000:raise ValueError('Integer bound')
  return n
 sign=-1 if text.startswith('negative ') else 1
 if sign<0:text=text[len('negative '):]
 if re.fullmatch(r'\d+',text):
  n=int(text)
  if n>1_000_000:raise ValueError('Integer bound')
  return sign*n
 # A hyphen can join a tens word and a units word, never arbitrary tokens.
 if '-' in text:
  text=re.sub(r'\b('+ '|'.join(TENS[2:])+r')-('+ '|'.join(ONES[1:10])+r')\b',r'\1 \2',text)
  if '-' in text:raise ValueError('Malformed numeric hyphen')
 words=text.split();filtered=[w for w in words if w!='and']
 for i,word in enumerate(words):
  if word!='and':continue
  if i==0 or i==len(words)-1 or words[i-1] not in {'hundred','thousand'}:
   raise ValueError('Misplaced numeric conjunction')
  tail=[]
  for token in words[i+1:]:
   if token=='thousand':break
   tail.append(token)
  # Canonical comparison below validates the whole number. Here ensure the
  # conjunction introduces exactly the final 1..99 part of a scale group.
  if not tail or any(t not in WORDS for t in tail) or not 0<sum(WORDS[t] for t in tail)<100:
   raise ValueError('Invalid conjunction remainder')
 total=current=0
 for w in filtered:
  if w in WORDS:current+=WORDS[w]
  elif w=='hundred' and 1<=current<=9:current*=100
  elif w=='thousand' and 0<current<1000:total+=current*1000;current=0
  else:raise ValueError('Unrecognized numeric phrase')
 n=total+current
 if not filtered or n>1_000_000 or integer_words(n).split()!=filtered:raise ValueError('Ambiguous numeric phrase')
 return sign*n


def expression(text):
 try:return integer(text)
 except ValueError:pass
 m=re.fullmatch(r'(.+?)\s+(plus|minus|times|multiplied by)\s+(.+)',text)
 if not m:raise ValueError('Unsupported expression')
 a,b=integer(m[1]),integer(m[3]);op={'plus':'+','minus':'-','times':'*','multiplied by':'*'}[m[2]]
 return rational_expression(f'({a}){op}({b})')


def evaluate_statement(text):
 text=text.casefold().strip(' .,:;?!')
 m=re.fullmatch(r'(.+?)\s+is\s+(not\s+)?(?:an?\s+)?(even|odd|prime|square)(?:\s+(?:number|integer))?',text)
 if m:
  n=integer(m[1]);kind=m[3]
  value=(n%2==0 if kind=='even' else n%2!=0 if kind=='odd' else
    n>=2 and all(n%d for d in range(2,math.isqrt(n)+1)) if kind=='prime' else n>=0 and math.isqrt(n)**2==n)
  if m[2]:value=not value
  return bool(value),{'text':text,'integer':n,'predicate':kind,'negated':bool(m[2])}
 m=re.fullmatch(r'(.+?)\s+(is not equal to|is equal to|is less than|is greater than|equals)\s+(.+)',text)
 if not m:raise ValueError('Statement not in closed numeric grammar')
 a,b=expression(m[1]),expression(m[3]);relation=m[2]
 value=a!=b if relation=='is not equal to' else a<b if relation=='is less than' else a>b if relation=='is greater than' else a==b
 return bool(value),{'text':text,'left':str(a),'right':str(b),'relation':relation}


def solve_numeric_statements(question):
 if not truth_grid(question):return None
 q=normalize_grid_labels(question);text=q['text'].strip()
 m=re.fullmatch(r'(?:Consider the following statements[.:]?\s*)?Statement 1:\s*(.+?)\s*Statement 2:\s*(.+)',text,re.I)
 if not m:return None
 first,second=m[1],m[2]
 second=re.sub(r'\s*(?:which truth values are correct|what are the truth values|which statements are true)[\s?.!]*$','',second,flags=re.I)
 try:
  a,proofa=evaluate_statement(first);b,proofb=evaluate_statement(second)
 except (ValueError,OverflowError):return None
 value=tuple('true' if v else 'false' for v in [a,b])
 parser=lambda t:truth_tuple(re.sub(r'[.!?:]',',',t))
 option=unique_option(question,value,parser)
 if option is None:return None
 return {'status':'answered','answer_allowed':True,'option_id':option,'candidate_option_id':option,
   'answer_source':'verified_numeric_statements_v2','citations':[],
   'numeric_statement_proof':{'verdicts':list(value),'statements':[proofa,proofb]}}


class NumericStatementSolver:
 def __init__(self,baseline,*,clock=time.monotonic):self.baseline=baseline;self.clock=clock;self.last_trace=[]
 def solve(self,question,timeout):
  if timeout<=0:raise TimeoutError('No numeric statement budget')
  start=self.clock();self.last_trace=[];result=solve_numeric_statements(question)
  if result is not None:
   if self.clock()-start>=timeout:raise TimeoutError('Numeric statement deadline')
   self.last_trace=[{'phase':'numeric_statements','result':deepcopy(result),'elapsed_seconds':self.clock()-start}]
   return {**result,'trace':list(self.last_trace)}
  remaining=timeout-(self.clock()-start)
  if remaining<=0:raise TimeoutError('No fallback budget')
  try:return self.baseline.solve(question,remaining)
  finally:self.last_trace=deepcopy(self.baseline.last_trace)
