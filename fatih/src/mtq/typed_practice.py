"""Bounded practice-only controller with no question POST retry or guessing."""
from datetime import datetime,timezone
import json
import re
from pathlib import Path
import time


class TypedPracticeBatch:
    def __init__(self,client,solver,*,trace_path,team_delta_path,clock=time.monotonic,sleep=time.sleep):
        self.client,self.solver,self.clock,self.sleep=client,solver,clock,sleep
        self.trace_path,self.delta=Path(trace_path),Path(team_delta_path);self.last_api=clock()

    def log(self,event,*,team=False):
        record={'at':datetime.now(timezone.utc).isoformat(),**event}
        paths=[self.trace_path]+([self.delta] if team else [])
        for path in paths:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()

    def call(self,method,path,*,body=None,deadline=None):
        delay=max(0.,1.1-(self.clock()-self.last_api))
        if delay:self.sleep(delay)
        if deadline is not None and deadline-self.clock()<=1.5:raise TimeoutError('No safe submission margin remains')
        started=self.clock()
        try:payload=self.client._request(method,path,body=body,timeout=None if deadline is None else deadline-self.clock())
        finally:self.last_api=self.clock()
        return payload,started

    @staticmethod
    def check_status(status,round_id=None):
        round_info=status.get('round') or {}
        if not status.get('open') or round_info.get('practice') is not True:raise RuntimeError('Open practice round required; competition is forbidden')
        if round_id is not None and round_info.get('id')!=round_id:raise RuntimeError('Round changed')
        if status.get('pending'):raise RuntimeError('Pending question exists; will not resume or consume it')
        return round_info['id']

    @staticmethod
    def feedback_correct(feedback):
        if feedback.get('outcome') in {'correct','incorrect','wrong','late','expired'}:return feedback['outcome']=='correct'
        for key in ['correct','isCorrect']:
            if type(feedback.get(key)) is bool:return feedback[key]
        return None

    def run(self,max_count=4):
        if type(max_count) is not int or not 1<=max_count<=6:raise ValueError('Practice batch must contain1–6 questions at most')
        results=[];reason='schedule_complete';initial=None;question_posts=0
        try:
            initial,_=self.call('GET','/api/challenge/status');round_id=self.check_status(initial)
            catalog,_=self.call('GET','/api/challenge/categories')
            available={c['id'] for c in catalog['categories'] if c.get('remaining',0)>0}
            order=['university_knowledge','high_school_science','science_nature','philosophy_psychology','entertainment','ancient_history']
            schedule=[c for c in order if c in available][:max_count]
            self.log({'event':'run','round':initial['round'],'initial_score':initial.get('score'),'categories':schedule,'maximum_questions':max_count})
            if not schedule:reason='no_available_categories'
            for category in schedule:
                current,_=self.call('GET','/api/challenge/status');self.check_status(current,round_id)
                self.log({'event':'request_intent','category':category,'mode':'text'})
                # One POST only. A409/5xx/network failure stops; no implicit pending recovery.
                question_posts+=1
                envelope,started=self.call('POST','/api/challenge/questions',body={'category':category,'mode':'text'})
                served=self.client._served(envelope,started);question=served.question
                self.log({'event':'served','question':question,'envelope':envelope,'remaining_seconds':served.remaining(self.clock)},team=True)
                row={'question_id':question['id'],'category':question.get('category'),'requested_category':category,'submitted':False};results.append(row);solve_start=self.clock()
                if question.get('category')!=category or question.get('mode','text')!='text' or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',str(question['id'])):
                    row['error']='Unexpected question category/mode/identifier; stopping';self.log({'event':'result',**row},team=True)
                    raise RuntimeError(row['error'])
                try:
                    budget=min(28.5,served.remaining(self.clock)-1.5)
                    if budget<=0:raise TimeoutError('No inference budget remains')
                    answer=self.solver.solve(question,budget);row['prediction']=answer
                    self.log({'event':'prediction','question_id':question['id'],'prediction':answer})
                    if not answer.get('answer_allowed'):
                        reason='abstained';row['abstained']=True
                        self.sleep(min(31.,max(0.,served.remaining(self.clock)+.35)))
                        expiry,_=self.call('GET','/api/challenge/status');row['status_after_expiry']=expiry
                        if expiry.get('pending'):
                            self.sleep(1.5);expiry,_=self.call('GET','/api/challenge/status');row['status_after_expiry']=expiry
                    else:
                        choice=answer['option_id']
                        if type(choice) is not int or choice not in {o['id'] for o in question['options']}:raise ValueError('Invalid mapped option')
                        feedback,_=self.call('POST',f"/api/challenge/questions/{question['id']}/answer",body={'optionId':choice},deadline=served.deadline)
                        row.update(submitted=True,option_id=choice,server_outcome=feedback)
                        correct=self.feedback_correct(feedback);row['server_correct']=correct
                        if correct is not True:reason='wrong_answer' if correct is False else 'unrecognized_feedback'
                except Exception as error:
                    row['error']=f'{type(error).__name__}: {error}';row['trace']=self.solver.last_trace;reason='solver_or_submission_error'
                row['elapsed_seconds']=self.clock()-solve_start;self.log({'event':'result',**row},team=True)
                if reason!='schedule_complete':break
        except Exception as error:
            reason='preflight_or_request_error';self.log({'event':'stopped','error':f'{type(error).__name__}: {error}'})
        try:final,_=self.call('GET','/api/challenge/status')
        except Exception as error:final={'status_error':f'{type(error).__name__}: {error}'}
        report={'initial_status':initial,'final_status':final,'stop_reason':reason,'results':results,
          'question_posts_attempted':question_posts,'uncertain_question_request':question_posts>len(results),'served_count':len(results),'submitted_count':sum(r['submitted'] for r in results),'correct_count':sum(r.get('server_correct') is True for r in results),
          'typed_activation_count':sum(any(t.get('phase')=='typed' for t in r.get('prediction',{}).get('trace',[])) for r in results),
          'limits':'Small exploratory practice check; no claim of unseen accuracy or component benefit without activation.'}
        self.log({'event':'complete',**report});return report
