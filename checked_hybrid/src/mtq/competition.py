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

    def run(self, round_id, text_count, voice_count, voice, *, checkpoint,
            previous=None, continue_voice_timeouts=False):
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

        if previous is not None:
            rows.extend(previous['results'])
            last = rows[-1] if rows else {}
            accounted_pause = previous['status'] == 'paused' and (
                last.get('submitted') or last.get('abstained') or last.get('unanswered_after_error'))
            accounted_timeout = (previous['status'] == 'stopped'
                                 and last.get('error') == 'TimeoutError'
                                 and not last.get('submission_attempted'))
            if (previous['round_id'] != round_id or not (accounted_pause or accounted_timeout)
                    or previous['schedule'] != schedule or not 0 < len(rows) < len(schedule)
                    or previous['question_posts_attempted'] != len(rows)
                    or any(any(row[k] != slot[k] for k in ('category', 'mode'))
                           for row, slot in zip(rows, schedule))):
                raise ValueError('Resume requires a checkpoint with every served slot accounted for')
            report['question_posts_attempted'] = len(rows)
            report['initial_status'] = previous['initial_status']
            if accounted_timeout:
                rows[-1] = {**rows[-1], 'unanswered_after_error': True}

        save()
        try:
            initial = status()
            self.check_status(initial, round_id)
            if previous is None:
                report['initial_status'] = initial
            else:
                points = sum(row.get('server_outcome', {}).get('points', 0) for row in rows)
                if initial['score']['total'] != report['initial_status']['score']['total'] + points:
                    raise RuntimeError('Team score changed outside the recorded run')
                report['resumed_status'] = initial
            catalog, _ = self.call('GET', '/api/challenge/categories')
            available = {item['id']: item['remaining'] for item in catalog['categories']}
            remaining_slots = schedule[len(rows):]
            needed = {c: sum(slot['category'] == c for slot in remaining_slots) for c in CATEGORIES}
            if any(available.get(category, 0) < count for category, count in needed.items()):
                raise RuntimeError('The pool cannot supply the full six-category schedule')
            seen = {str(row['question_id']) for row in rows}
            if len(seen) != len(rows):
                raise ValueError('Duplicate recorded question IDs')
            for slot in remaining_slots:
                warm = getattr(voice, 'warm', None)
                if slot['mode'] == 'voice' and warm is not None:
                    warm()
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
                        row['audio_archive'] = prediction.get('audio_archive')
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
                    if (continue_voice_timeouts and slot['mode'] == 'voice'
                            and isinstance(error, TimeoutError) and not row.get('submission_attempted')):
                        row['unanswered_after_error'] = True
                        save()
                        self.sleep(served.remaining(self.clock) + .35)
                        self.check_status(status(), round_id)
                        continue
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
