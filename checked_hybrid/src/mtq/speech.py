"""Deadline-bounded speech recognition on CPU or CUDA in a persistent worker."""

from copy import deepcopy
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
from threading import Thread
import time


class WhisperTranscriber:
    def __init__(self, model_dir, *, device='cpu', compute_type='int8', threads=4,
                 startup_timeout=120, clock=time.monotonic):
        path = Path(model_dir).resolve()
        if not (path / 'model.bin').is_file():
            raise ValueError('Download Whisper weights first; model_dir must contain model.bin')
        if device not in {'cpu', 'cuda'} or threads < 1:
            raise ValueError('Use cpu/cuda and a positive thread count')
        self.clock, self.model_dir = clock, path
        self.config = {'model_dir': str(path), 'device': device,
                       'compute_type': compute_type, 'threads': threads}
        self._responses = Queue()
        self._stderr = tempfile.TemporaryFile(mode='w+')
        env = {**os.environ, 'HF_HUB_OFFLINE': '1'}
        self._process = subprocess.Popen([sys.executable, '-m', 'mtq.speech_worker'],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self._stderr, text=True, bufsize=1, env=env)

        def read_lines():
            for line in self._process.stdout:
                self._responses.put(line)
            self._responses.put(None)
        self._reader = Thread(target=read_lines, daemon=True)
        self._reader.start()
        try:
            self._send(self.config)
            self.startup = self._receive(startup_timeout)
            if not self.startup.get('ready'):
                raise RuntimeError('Speech worker did not warm up')
        except Exception:
            self.close()
            raise

    def _send(self, payload):
        if self._process.poll() is not None:
            raise RuntimeError('Speech worker is stopped; initialize it again before playing')
        self._process.stdin.write(json.dumps(payload) + '\n')
        self._process.stdin.flush()

    def _receive(self, timeout):
        try:
            if timeout <= 0:
                raise Empty
            line = self._responses.get(timeout=timeout)
        except Empty:
            self.close()  # Stop the inference itself, not just the caller's wait.
            raise TimeoutError('Speech worker exceeded its wall-clock budget') from None
        if line is None:
            raise RuntimeError('Speech worker exited; check audio dependencies/model files')
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def transcribe_files(self, files, *, timeout):
        if timeout <= 0:
            raise TimeoutError('No transcription budget remains')
        self._send({'files': {name: str(Path(path).resolve()) for name, path in files.items()}})
        return self._receive(timeout)

    def transcribe_question(self, client, served, *, deadline):
        started = self.clock()
        question = deepcopy(served.question)
        with tempfile.TemporaryDirectory(prefix='mtq-audio-') as temp:
            files = {}
            clips = [('question', question['audio'])] + [
                (f"option_{o['id']}", o['audio']) for o in question['options']]
            for name, route in clips:
                path = Path(temp) / (name + '.wav')
                path.write_bytes(client.download_audio(route, deadline=deadline))
                files[name] = path
            download_seconds = self.clock() - started
            result = self.transcribe_files(files, timeout=deadline - self.clock())
        texts = result['texts']
        if any(not texts.get(name, '').strip() for name, _ in clips):
            raise ValueError('Empty transcript; question/options cannot be safely mapped')
        question['text'] = texts['question']
        question['options'] = [{'id': option['id'], 'text': texts[f"option_{option['id']}"]}
                               for option in question['options']]
        question['transcription'] = {'config': self.config, 'download_seconds': download_seconds,
                                      'recognition_seconds': result['elapsed_seconds'],
                                      'total_seconds': self.clock() - started}
        return question

    def close(self):
        process = getattr(self, '_process', None)
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in [process.stdin, process.stdout]:
                if stream:
                    stream.close()
        stderr = getattr(self, '_stderr', None)
        if stderr and not stderr.closed:
            stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
