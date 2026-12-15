"""Balanced practice baseline: continue ordinary abstentions and graded mistakes."""
import re
from mtq.typed_practice import TypedPracticeBatch

CATEGORIES=['high_school_science','science_nature','philosophy_psychology',
            'entertainment','university_knowledge','ancient_history']


def metrics(rows):
    served=len(rows);submitted=sum(r['submitted'] for r in rows)
    correct=sum(r.get('server_correct') is True for r in rows)
    return {'served':served,'submitted':submitted,'correct':correct,
            'wrong':sum(r.get('server_correct') is False for r in rows),
            'abstained':sum(r.get('abstained',False) for r in rows),
            'operational_errors':sum('error' in r for r in rows),
            'correct_yield':correct/served if served else None,
            'submission_accuracy':correct/submitted if submitted else None,
            'abstention_rate':sum(r.get('abstained',False) for r in rows)/served if served else None}


class LargeTextBatch(TypedPracticeBatch):
    def run(self,per_category=10,*,checkpoint=lambda report:None):
        if type(per_category) is not int or not 1<=per_category<=50:
            raise ValueError('Use1–50 per category, with a hard200-question cap')
        rows=[];initial=None;posts=0;schedule=[];reason='schedule_complete';failure=None
        def snapshot(final=None):
            return {'status':'complete' if final is not None else 'running','initial_status':initial,
                'final_status':final,'stop_reason':reason,'error':failure,'schedule':schedule,
                'question_posts_attempted':posts,'uncertain_question_request':posts>len(rows),
                'results':rows,'summary':metrics(rows),
                'by_category':{cat:metrics([r for r in rows if r['category']==cat]) for cat in CATEGORIES}}
        def expire_owned(served):
            self.sleep(min(31.,max(0.,served.remaining(self.clock)+.35)))
            status,_=self.call('GET','/api/challenge/status')
            if status.get('pending'):
                self.sleep(1.5);status,_=self.call('GET','/api/challenge/status')
            self.check_status(status,round_id)
            return status
        try:
            initial,_=self.call('GET','/api/challenge/status');round_id=self.check_status(initial)
            catalog,_=self.call('GET','/api/challenge/categories')
            remaining={c['id']:c.get('remaining',0) for c in catalog['categories']}
            available=[cat for cat in CATEGORIES if remaining.get(cat,0)>0]
            if not available:raise RuntimeError('No available practice categories')
            if any(remaining[cat]<per_category for cat in available):
                raise RuntimeError('A nonempty category cannot supply the balanced target; stop before serving')
            schedule=[cat for _ in range(per_category) for cat in available]
            if len(schedule)>200:raise RuntimeError('Hard200-question cap exceeded before serving')
            self.log({'event':'run','round':initial['round'],'remaining':remaining,
                      'schedule':schedule,'maximum_questions':len(schedule),'per_category':per_category})
            checkpoint(snapshot())
            for index,category in enumerate(schedule):
                current,_=self.call('GET','/api/challenge/status');self.check_status(current,round_id)
                self.log({'event':'request_intent','index':index,'category':category,'mode':'text'})
                posts+=1
                envelope,started=self.call('POST','/api/challenge/questions',body={'category':category,'mode':'text'})
                self.log({'event':'served_envelope','envelope':envelope})
                served=self.client._served(envelope,started);q=served.question
                self.log({'event':'served','question':q,'envelope':envelope},team=True)
                row={'question_id':q['id'],'category':q.get('category'),'requested_category':category,
                     'submitted':False,'submission_attempted':False};rows.append(row);start=self.clock()
                checkpoint(snapshot())
                try:
                    if q.get('category')!=category or q.get('mode','text')!='text' or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',str(q['id'])):
                        raise ValueError('Unexpected question category/mode/identifier')
                    budget=min(28.5,served.remaining(self.clock)-1.5)
                    if budget<=0:raise TimeoutError('No safe solver budget remains')
                    prediction=self.solver.solve(q,budget);row['prediction']=prediction
                    row['solver_seconds']=self.clock()-start
                    self.log({'event':'prediction','question_id':q['id'],'prediction':prediction})
                    if prediction.get('status')=='invalid':raise ValueError('Invalid model output; operational stop')
                    if not prediction.get('answer_allowed'):
                        row['abstained']=True;row['status_after_expiry']=expire_owned(served)
                    else:
                        choice=prediction['option_id']
                        if type(choice) is not int or choice not in {o['id'] for o in q['options']}:
                            raise ValueError('Invalid mapped choice')
                        row['submission_attempted']=True
                        feedback,_=self.call('POST',f"/api/challenge/questions/{q['id']}/answer",
                                             body={'optionId':choice},deadline=served.deadline)
                        row.update(submitted=True,option_id=choice,server_outcome=feedback)
                        if feedback.get('outcome') in {'late','expired'}:
                            raise RuntimeError('Late/expired submission; operational stop')
                        grade=self.feedback_correct(feedback)
                        if grade is None:raise RuntimeError('Unknown feedback; operational stop')
                        row['server_correct']=grade  # False is retained and does not stop this baseline.
                except Exception as error:
                    row['error']=f'{type(error).__name__}: {error}'
                    row['trace']=self.solver.last_trace;reason='operational_error'
                    # Never resubmit. Only allow this owned question to expire if still pending.
                    try:
                        status,_=self.call('GET','/api/challenge/status')
                        if status.get('pending'):row['status_after_error']=expire_owned(served)
                    except Exception as cleanup:row['cleanup_error']=f'{type(cleanup).__name__}: {cleanup}'
                row['controller_seconds']=self.clock()-start
                self.log({'event':'result',**row},team=True);checkpoint(snapshot())
                print(f"{len(rows)}/{len(schedule)} {category}: "+('error' if 'error' in row else 'abstained' if row.get('abstained') else 'correct' if row.get('server_correct') else 'wrong'),flush=True)
                if reason!='schedule_complete':break
        except Exception as error:
            reason='preflight_or_request_error';failure=f'{type(error).__name__}: {error}'
            self.log({'event':'stopped','error':failure});checkpoint(snapshot())
        try:final,_=self.call('GET','/api/challenge/status')
        except Exception as error:final={'status_error':f'{type(error).__name__}: {error}'}
        report=snapshot(final);checkpoint(report);self.log({'event':'complete',**report})
        return report
