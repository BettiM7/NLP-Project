"""Do not submit an answer whose selected recording is still unintelligible."""
from copy import deepcopy


class QualityGuardedTextSolver:
 def __init__(self,solver):self.solver=solver;self.last_trace=[]
 def solve(self,question,timeout):
  self.last_trace=[];unresolved=question.get('unresolved_asr_clips',[])
  if 'question' in unresolved:
   return {'status':'abstained','answer_allowed':False,'option_id':None,'citations':[],
           'abstention_reason':'question_audio_unintelligible','trace':[]}
  try:result=self.solver.solve(question,timeout)
  finally:self.last_trace=deepcopy(self.solver.last_trace)
  if result.get('answer_allowed') and f"option_{result['option_id']}" in unresolved:
   return {**result,'status':'abstained','answer_allowed':False,'option_id':None,
     'candidate_option_id':result['option_id'],'abstention_reason':'selected_option_audio_unintelligible'}
  return result
