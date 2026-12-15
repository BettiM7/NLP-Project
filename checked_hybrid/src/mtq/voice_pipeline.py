"""Archive five recordings, transcribe them, then call an unchanged text solver."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import time
import wave


def validate_voice(question):
    qid = str(question.get('id', ''))
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', qid) or question.get('mode') != 'voice':
        raise ValueError('Expected a voice question with a safe identifier')
    options = question.get('options', [])
    if (len(options) != 4 or any(type(o.get('id')) is not int for o in options)
            or {o['id'] for o in options} != {0, 1, 2, 3}):
        raise ValueError('Voice needs four unique original option IDs0–3')
    prefix = f'/api/challenge/questions/{qid}'
    if question.get('audio') != prefix + '/audio' or any(
            o.get('audio') != f"{prefix}/options/{o['id']}/audio" for o in options):
        raise ValueError('Recording routes must belong to this question/option')


def wav_info(data):
    if not isinstance(data, bytes) or not data or len(data) > 10_000_000:
        raise ValueError('Empty or excessive audio recording')
    try:
        with wave.open(io.BytesIO(data), 'rb') as recording:
            channels, width, rate, frames = (recording.getnchannels(), recording.getsampwidth(),
                                            recording.getframerate(), recording.getnframes())
            if (channels not in {1, 2} or width not in {1, 2, 3, 4}
                    or not 8000 <= rate <= 48000 or not 0 < frames / rate <= 120):
                raise ValueError('Unsupported or empty WAV recording')
            if len(recording.readframes(frames)) != frames * channels * width:
                raise ValueError('Truncated WAV samples')
    except (wave.Error, EOFError) as error:
        raise ValueError('Invalid PCM WAV recording') from error
    return {'channels': channels, 'sample_width': width, 'sample_rate': rate,
            'duration_seconds': frames / rate, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}


class RecordingClient:
    def __init__(self, client, question, directory):
        self.client = client
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.routes = {question['audio']: 'question.wav',
                       **{o['audio']: f"option_{o['id']}.wav" for o in question['options']}}
        self.files = {}

    def download_audio(self, route, *, deadline):
        if route not in self.routes:
            raise ValueError('Unexpected recording route')
        data = self.client.download_audio(route, deadline=deadline)
        info = wav_info(data)
        path = self.directory / self.routes[route]
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('Refuse replacing an archived recording with different bytes')
        path.write_bytes(data)
        self.files[path.stem] = {**info, 'path': str(path)}
        return data


class VoiceQuestionSolver:
    def __init__(self, transcriber, text_solver, archive_root, *, clock=time.monotonic,
                 margin=2., max_asr_seconds=40., minimum_text_seconds=8.):
        self.transcriber, self.text_solver = transcriber, text_solver
        self.archive_root, self.clock = Path(archive_root), clock
        self.margin, self.max_asr = margin, max_asr_seconds
        self.minimum_text = minimum_text_seconds
        if min(margin, max_asr_seconds, minimum_text_seconds) <= 0:
            raise ValueError('Positive voice budgets required')
        self.last_trace = []

    def solve_served(self, client, served):
        validate_voice(served.question)
        start = self.clock()
        self.last_trace = []
        deadline = served.deadline - self.margin
        remaining = deadline - start
        asr_budget = min(self.max_asr, remaining - self.minimum_text)
        if asr_budget <= 0:
            raise TimeoutError('No safe transcription and answer budget remains')
        directory = self.archive_root / str(served.question['id'])
        archive = RecordingClient(client, served.question, directory)
        self.last_trace.append({'phase': 'voice_start', 'directory': str(directory),
                                'asr_budget_seconds': asr_budget, 'total_budget_seconds': remaining})
        try:
            question = self.transcriber.transcribe_question(archive, served,
                                                            deadline=start + asr_budget)
        finally:
            self.last_trace.append({'phase': 'audio_archive', 'files': deepcopy(archive.files),
                                    'elapsed_seconds': self.clock() - start})
            (directory/'recordings.json').write_text(json.dumps(archive.files, indent=2)+'\n')
        if self.clock() >= start + asr_budget:
            raise TimeoutError('Transcription exceeded its reserved budget')
        if [o['id'] for o in question['options']] != [o['id'] for o in served.question['options']]:
            raise ValueError('Transcription changed original option identities/order')
        if not question.get('text', '').strip() or any(not o.get('text', '').strip() for o in question['options']):
            raise ValueError('Empty question/option transcript')
        # Save the actual ASR text before answering; no gold transcript or answer-key access.
        (directory/'transcript.json').write_text(json.dumps(question, ensure_ascii=False, indent=2)+'\n')
        asr_seconds = self.clock() - start
        self.last_trace.append({'phase': 'voice_transcription', 'text_question': deepcopy(question),
                                'elapsed_seconds': asr_seconds})
        budget = min(28.5, deadline - self.clock())
        if budget <= 0:
            raise TimeoutError('Transcription left no answer budget')
        try:
            result = self.text_solver.solve(question, timeout=budget)
        finally:
            self.last_trace.append({'phase': 'text_solver', 'trace': list(self.text_solver.last_trace),
                                    'elapsed_seconds': self.clock() - start})
        if self.clock() >= deadline:
            raise TimeoutError('Voice answer exceeded the safe submission deadline')
        return {**result, 'voice_trace': list(self.last_trace), 'text_question': question,
                'audio_archive': str(directory),
                'voice_timing': {'asr_seconds': asr_seconds, 'solver_seconds': self.clock()-start-asr_seconds,
                                 'total_seconds': self.clock()-start, 'text_budget_seconds': budget}}
