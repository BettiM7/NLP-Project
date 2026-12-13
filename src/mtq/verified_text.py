"""Experimental shared-deadline math-first, evidence-second text agent. No guessing."""
import time
from mtq.math_tools.verified import MathOnlyRouter
from mtq.solving import answer_schema


class VerifiedTextSolver:
    def __init__(self,retriever,reader,math_router=None,*,clock=time.monotonic):
        self.retriever,self.reader,self.math_router,self.clock=retriever,reader,math_router or MathOnlyRouter(),clock

    def solve(self,question,timeout=28.5):
        answer_schema(question)
        if not 0<timeout<=28.5:raise ValueError('Use a positive budget of at most28.5 seconds')
        deadline=self.clock()+timeout
        def remaining():
            value=deadline-self.clock()
            if value<=0:raise TimeoutError('Verified text shared deadline exhausted')
            return value
        math_result=self.math_router.try_answer(question,timeout=min(6.,remaining()))
        if math_result['answer_allowed']:
            remaining()
            return {**math_result,'answer_source':'verified_math','strategy':'verified-text-v1'}
        retrieval_budget=remaining()
        hits=self.retriever.search(question,timeout=retrieval_budget,top_k=5)
        remaining()
        passages=[{'id':f'P{i+1}','text':p['text']} for i,p in enumerate(hits)]
        result=self.reader.assess(question,passages,timeout=remaining())
        remaining()
        return {**result,'answer_source':'evidence' if result['answer_allowed'] else 'abstention',
                'strategy':'verified-text-v1','math_attempt':math_result}
