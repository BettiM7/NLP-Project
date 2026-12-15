"""Run a fixed mixed-mode schedule against a confirmed Competition round."""
import re

from mtq.challenge import ChallengeError
from mtq.text_baseline_batch import CATEGORIES, metrics
from mtq.typed_practice import TypedPracticeBatch


class CompetitionBatch(TypedPracticeBatch):
    @staticmethod
    def check_status(status, round_id=None):
        round_info = status.get('round') or {}
        if (status.get('open') is not True or round_info.get('practice') is not False
                or round_info.get('id') != round_id or round_info.get('status') != 'open'):
            raise RuntimeError('The selected Competition round is not open')
        if status.get('pending'):
            raise RuntimeError('Team has a pending question')
        return round_id

    def run(self, round_id, text_count, voice_count, voice, *, checkpoint):
        if type(round_id) is not int or round_id < 1:
            raise ValueError('Supply the confirmed Competition round ID')
        if any(type(n) is not int or n < 1 for n in (text_count, voice_count)):
            raise ValueError('Both modes need a positive count per category')
        schedule = [
            {'category': category, 'mode': mode}
            for mode, count in [('text', text_count), ('voice', voice_count)]
            for _ in range(count)
            for category in CATEGORIES
        ]
        rows = []
        report = {'round_id': round_id, 'schedule': schedule, 'results': rows,
                  'status': 'running', 'question_posts_attempted': 0}

        def save():
            report['summary'] = metrics(rows)
            report['by_category'] = {
                category: metrics([row for row in rows if row['category'] == category])
                for category in CATEGORIES
            }
            checkpoint(report)

        def status():
            value, _ = self.call('GET', '/api/challenge/status')
            return value

        save()
        try:
            initial = status()
            self.check_status(initial, round_id)
            report['initial_status'] = initial
            catalog, _ = self.call('GET', '/api/challenge/categories')
            available = {item['id']: item['remaining'] for item in catalog['categories']}
            if any(available.get(category, 0) < text_count + voice_count for category in CATEGORIES):
                raise RuntimeError('The pool cannot supply the full six-category schedule')
            seen = set()
            for slot in schedule:
                self.check_status(status(), round_id)
                report['question_posts_attempted'] += 1
                self.log({'event': 'request_intent', **slot})
                save()
                envelope, started = self.call('POST', '/api/challenge/questions', body=slot)
                served = self.client._served(envelope, started)
                question = served.question
                qid = str(question['id'])
                row = {**slot, 'question_id': question['id'], 'question': question,
                       'submitted': False}
                rows.append(row)
                save()
                try:
                    if (qid in seen or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', qid)
                            or any(question.get(key) != value for key, value in slot.items())):
                        raise ValueError('Unexpected question identity, category or mode')
                    seen.add(qid)
                    if slot['mode'] == 'voice':
                        prediction = voice.solve_served(self.client, served)
                    else:
                        budget = min(28.5, served.remaining(self.clock) - 1.5)
                        if budget <= 0:
                            raise TimeoutError('No safe inference budget')
                        prediction = self.solver.solve(question, budget)
                    row['selected_option_id'] = prediction.get('option_id')
                    row['answer_source'] = prediction.get('answer_source') or prediction.get('strategy')
                    row['solver_seconds'] = self.clock() - started
                    if slot['mode'] == 'voice':
                        row['transcribed_question'] = prediction.get('text_question')
                    if prediction.get('status') == 'invalid':
                        raise ValueError('Solver produced invalid output')
                    if not prediction.get('answer_allowed'):
                        row['abstained'] = True
                        save()
                        self.sleep(served.remaining(self.clock) + .35)
                        self.check_status(status(), round_id)
                    else:
                        choice = prediction['option_id']
                        if type(choice) is not int or choice not in {o['id'] for o in question['options']}:
                            raise ValueError('Invalid option ID')
                        row['submission_attempted'] = True
                        save()
                        feedback, _ = self.call('POST', f'/api/challenge/questions/{qid}/answer',
                                                body={'optionId': choice}, deadline=served.deadline)
                        row.update(submitted=True, server_outcome=feedback)
                        if (str(feedback.get('questionId')) != qid
                                or feedback.get('outcome') not in {'correct', 'wrong'}):
                            raise RuntimeError('Unexpected or late server feedback')
                        row['server_correct'] = feedback['outcome'] == 'correct'
                except Exception as error:
                    row['error'] = type(error).__name__
                    if isinstance(error, ChallengeError):
                        row['api_error'] = {'status': error.status, 'code': error.code}
                        if error.code == 'already_answered':
                            # The team may have answered from another session. Preserve
                            # the error and a read-only status snapshot for the operator.
                            try:
                                report['status_at_conflict'] = status()
                            except (RuntimeError, TimeoutError, OSError) as status_error:
                                report['status_lookup_error'] = type(status_error).__name__
                    raise
                finally:
                    save()
            final = status()
            report['final_status'] = final
            self.check_status(final, round_id)
            report['status'] = 'complete'
        except Exception as error:
            report.update(status='stopped', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save()
        return report
