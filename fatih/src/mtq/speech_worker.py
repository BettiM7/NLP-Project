"""Persistent, isolated Whisper worker. Load/warm once before quiz requests."""

import json
import sys
import time


def main():
    try:
        import numpy as np
        from faster_whisper import WhisperModel
        from importlib.metadata import version
        config = json.loads(sys.stdin.readline())
        started = time.monotonic()
        model = WhisperModel(config['model_dir'], device=config['device'],
                             compute_type=config['compute_type'], cpu_threads=config['threads'],
                             local_files_only=True)
        # Warm inference on silence; this is outside the quiz clock.
        segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language='en',
                                       beam_size=1, condition_on_previous_text=False)
        list(segments)
        print(json.dumps({'ready': True, 'load_warm_seconds': time.monotonic() - started,
                          'faster_whisper_version': version('faster-whisper')}), flush=True)
    except Exception as error:
        print(json.dumps({'error': f'{type(error).__name__}: {error}'}), flush=True)
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            started = time.monotonic()
            texts = {}
            for name, path in request['files'].items():
                segments, _ = model.transcribe(path, language='en', beam_size=1,
                                               temperature=0, condition_on_previous_text=False,
                                               without_timestamps=True)
                texts[name] = ' '.join(segment.text.strip() for segment in segments).strip()
            print(json.dumps({'texts': texts, 'elapsed_seconds': time.monotonic() - started}), flush=True)
        except Exception as error:
            print(json.dumps({'error': f'{type(error).__name__}: {error}'}), flush=True)


if __name__ == '__main__':
    main()
