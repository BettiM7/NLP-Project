"""Versioned whole-request gate around the frozen formulation-v2 solver."""
import re
import time

from mtq.math_tools.formulation import FormulationSolver, extract_formulation
from mtq.solving import DirectSolver, answer_schema

VERSION='math-interpretation-v3'

# A positive grammar describes the entire operation. Unknown modifiers, secondary
# targets, constraints and trailing instructions do not get silently discarded.
_BOUND=r'[0-9πpie+*/^().\s-]+?'
_POLAR=re.compile(
    r'\s*(?:find|calculate|compute|determine)\s+(?:the\s+)?'
    r'(?:polar\s+area\s+(?:for|of)\s+(?:(?:the\s+)?(?:polar\s+)?curve\s+)?'
    r'|area\s+bounded\s+by\s+(?:the\s+)?(?:spiral|polar\s+curve)\s+)'
    r'r(?:\(\s*(?P<radius_variable>[A-Za-zθϑ]+)\s*\))?\s*=\s*'
    r'(?P<radius>[^,;\n]{1,256}?)\s+(?:on|over)\s+(?:the\s+interval\s+)?'
    r'(?P<lower>'+_BOUND+r')\s*(?:<=|≤)\s*'
    r'(?P<variable>θ|ϑ|theta|t|x)\s*(?:<=|≤)\s*'
    r'(?P<upper>'+_BOUND+r')\s*[.?]?\s*',re.I)


def interpret_polar(question):
    """Return coverage evidence only when the whole request is ordinary area."""
    source=question['text']
    if len(source)>8000:return None
    match=_POLAR.fullmatch(source)
    if not match:return None
    variable=match['variable']
    if match['radius_variable'] and match['radius_variable']!=variable:return None
    arguments={field:match[field].strip() for field in ['radius','lower','upper']}
    arguments['upper']=arguments['upper'].rstrip('.')
    arguments['variable']=variable
    # The existing extractor must agree exactly before it can execute. Keeping
    # v2 unchanged preserves prior experiments and its domain/symbol validation.
    try:extracted=extract_formulation(question)
    except (ValueError,SyntaxError):return None
    if extracted is None or extracted['tool']!='polar_area' or extracted['arguments']!=arguments:return None
    return {'contract':'ordinary_polar_area','covered_start':0,'covered_end':len(source),
            'arguments':arguments,'source_spans':extracted['source_spans']}


class InterpretationSolver:
    def __init__(self,client,planner=None,executor=None,*,clock=time.monotonic):
        self.client,self.clock=client,clock
        self.delegate=FormulationSolver(client,planner,executor,clock=clock)
        self.last_trace=[]

    def solve(self,question,timeout):
        answer_schema(question);start=self.clock();self.last_trace=[]
        candidate=bool(re.search(r'\b(?:polar|spiral)\b',question['text'],re.I))
        if candidate:
            interpretation=interpret_polar(question)
            self.last_trace.append({'stage':'whole_request_interpretation','accepted':interpretation is not None,
                                    'coverage':interpretation,
                                    'reason':'Whole request matches ordinary polar area' if interpretation else
                                             'Entire request is outside the ordinary polar-area grammar'})
        else:interpretation=None
        remaining=timeout-(self.clock()-start)
        if remaining<=0:raise TimeoutError('Interpretation shared deadline exhausted')
        if candidate and interpretation is None:
            self.last_trace.append({'stage':'direct_fallback','reason':'No supported operation covers the entire polar request'})
            result=DirectSolver(self.client).solve(question,remaining)
            return {**result,'strategy':VERSION,'answer_source':'direct_fallback','used_calculator':False,
                    'tool_trace':list(self.last_trace)}
        prefix=list(self.last_trace)
        try:result=self.delegate.solve(question,remaining)
        finally:self.last_trace=prefix+list(self.delegate.last_trace)
        return {**result,'strategy':VERSION,'tool_trace':list(self.last_trace)}
