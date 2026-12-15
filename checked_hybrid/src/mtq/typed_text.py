"""Optional shared-deadline math/typed/evidence runtime; historical defaults unchanged."""
import time
from mtq.math_tools.verified import MathOnlyRouter
from mtq.solving import answer_schema
from mtq.typed_answers import plan

VERSION='typed-text-bound-v2'


class TypedTextSolver:
    def __init__(self,retriever,reader,typed_reader,math_router=None,*,clock=time.monotonic):
        self.retriever,self.reader,self.typed_reader=retriever,reader,typed_reader
        self.math_router=math_router or MathOnlyRouter();self.clock=clock;self.last_trace=[]

    def solve(self,question,timeout=28.5):
        answer_schema(question)
        if not 0<timeout<=28.5:raise ValueError('Use a positive budget of at most28.5 seconds')
        start=self.clock();deadline=start+timeout;self.last_trace=[]
        def remaining():
            value=deadline-self.clock()
            if value<=0:raise TimeoutError('Typed text shared deadline exhausted')
            return value
        def finish(result,source):
            remaining()
            if result.get('answer_allowed') and (type(result.get('option_id')) is not int or result['option_id'] not in {o['id'] for o in question['options']}):raise ValueError('Invalid mapped option')
            return {**result,'strategy':VERSION,'answer_source':source if result.get('answer_allowed') else 'abstention','trace':list(self.last_trace)}
        math=self.math_router.try_answer(question,timeout=min(6.,remaining()))
        self.last_trace.append({'phase':'math','elapsed_seconds':self.clock()-start,'result':math})
        if math['answer_allowed']:return finish(math,'source_bound_math')
        hits=self.retriever.search(question,timeout=remaining(),top_k=5);remaining()
        passages=[{'id':f'P{i+1}','text':p['text']} for i,p in enumerate(hits)]
        self.last_trace.append({'phase':'retrieval','elapsed_seconds':self.clock()-start,'source_mapping':{p['id']:hit for p,hit in zip(passages,hits)}})
        task=plan(question)
        reader=self.typed_reader if task is not None else self.reader
        result=reader.assess(question,passages,timeout=remaining());remaining()
        self.last_trace.append({'phase':'typed' if task is not None else 'evidence_v2','elapsed_seconds':self.clock()-start,'result':result})
        # A matched typed abstention must never fall through to another guessing call.
        source=('source_bound_observation' if task['kind']=='temporal' else 'source_bound_statement_judgment') if task is not None else 'evidence_v2'
        return finish(result,source)
