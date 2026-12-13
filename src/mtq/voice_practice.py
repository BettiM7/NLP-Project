"""Practice-only voice batch using existing paced API and grading primitives."""
from mtq.typed_practice import TypedPracticeBatch
from mtq.text_baseline_batch import CATEGORIES, metrics
from mtq.voice_pipeline import validate_voice


class VoicePracticeBatch(TypedPracticeBatch):
    def run(self, per_category=1, *, categories=None, checkpoint=lambda r: None):
        if type(per_category) is not int or not 1 <= per_category <= 10:
            raise ValueError('Use1–10 voice questions per category, at most60 total')
        rows, schedule = [], []
        initial = None
        reason, failure, posts = 'schedule_complete', None, 0

        def snapshot(final=None):
            return {'status': 'complete' if final is not None else 'running',
                    'initial_status': initial, 'final_status': final, 'stop_reason': reason,
                    'error': failure, 'schedule': schedule, 'question_posts_attempted': posts,
                    'uncertain_question_request': posts > len(rows), 'results': rows,
                    'summary': metrics(rows),
                    'by_category': {c: metrics([r for r in rows if r['category'] == c]) for c in CATEGORIES}}

        def expire(served):
            self.sleep(min(61., max(0., served.remaining(self.clock)+.35)))
            status, _ = self.call('GET', '/api/challenge/status')
            if status.get('pending'):
                self.sleep(1.5); status, _ = self.call('GET', '/api/challenge/status')
            self.check_status(status, round_id)
            return status

        try:
            initial, _ = self.call('GET', '/api/challenge/status')
            round_id = self.check_status(initial)
            catalog, _ = self.call('GET', '/api/challenge/categories')
            remaining = {c['id']: c.get('remaining', 0) for c in catalog['categories']}
            selected = list(categories) if categories is not None else [c for c in CATEGORIES if remaining.get(c, 0)>0]
            if not selected or len(set(selected)) != len(selected) or any(c not in CATEGORIES for c in selected):
                raise ValueError('Select unique available voice categories')
            if any(remaining.get(c, 0) < per_category for c in selected):
                raise ValueError('Insufficient voice questions for requested balanced batch')
            schedule = [c for _ in range(per_category) for c in selected]
            self.log({'event': 'run', 'mode': 'voice', 'schedule': schedule, 'remaining': remaining})
            checkpoint(snapshot())
            for category in schedule:
                status, _ = self.call('GET', '/api/challenge/status'); self.check_status(status, round_id)
                self.log({'event': 'request_intent', 'category': category, 'mode': 'voice'})
                posts += 1
                envelope, started = self.call('POST', '/api/challenge/questions', body={'category': category, 'mode': 'voice'})
                served = self.client._served(envelope, started); q = served.question
                self.log({'event': 'served', 'question': q, 'envelope': envelope}, team=True)
                row = {'question_id': q['id'], 'category': q.get('category'), 'submitted': False,
                       'submission_attempted': False}; rows.append(row)
                start = self.clock(); checkpoint(snapshot())
                try:
                    validate_voice(q)
                    if q['category'] != category:
                        raise ValueError('Unexpected voice category')
                    prediction = self.solver.solve_served(self.client, served)
                    row['prediction'] = prediction; row['solver_seconds'] = self.clock()-start
                    self.log({'event': 'prediction', 'question_id': q['id'], 'prediction': prediction})
                    if prediction.get('status') == 'invalid':
                        raise ValueError('Invalid voice/text decision; stop without repair')
                    if not prediction.get('answer_allowed'):
                        row['abstained'] = True; row['status_after_expiry'] = expire(served)
                    else:
                        choice = prediction['option_id']
                        if type(choice) is not int or choice not in {o['id'] for o in q['options']}:
                            raise ValueError('Invalid mapped voice option ID')
                        row['submission_attempted'] = True
                        feedback, _ = self.call('POST', f"/api/challenge/questions/{q['id']}/answer",
                                                body={'optionId': choice}, deadline=served.deadline)
                        row.update(submitted=True, option_id=choice, server_outcome=feedback)
                        if feedback.get('outcome') in {'late', 'expired'}:
                            raise RuntimeError('Voice submission arrived late')
                        correct = self.feedback_correct(feedback)
                        if correct is None:
                            raise RuntimeError('Unrecognized voice feedback')
                        row['server_correct'] = correct
                except Exception as error:
                    row.update(error=f'{type(error).__name__}: {error}', trace=self.solver.last_trace)
                    reason = 'operational_error'
                    try:
                        status, _ = self.call('GET', '/api/challenge/status')
                        if status.get('pending'): row['status_after_error'] = expire(served)
                    except Exception as cleanup: row['cleanup_error'] = str(cleanup)
                row['controller_seconds'] = self.clock()-start
                self.log({'event': 'result', **row}, team=True); checkpoint(snapshot())
                print(f"voice {len(rows)}/{len(schedule)} {category}: "+('error' if 'error' in row else 'abstained' if row.get('abstained') else 'correct' if row.get('server_correct') else 'wrong'), flush=True)
                if reason != 'schedule_complete': break
        except Exception as error:
            reason, failure = 'preflight_or_request_error', f'{type(error).__name__}: {error}'
            self.log({'event': 'stopped', 'error': failure})
        try: final, _ = self.call('GET', '/api/challenge/status')
        except Exception as error: final = {'status_error': str(error)}
        report = snapshot(final); checkpoint(report); self.log({'event': 'complete', **report})
        return report
