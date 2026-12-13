"""Versioned deterministic re-decoding candidate for repetitive/noisy recordings."""
from pathlib import Path
import sys,time
from mtq.speech_process import WorkerTranscriber


class RobustWhisperTranscriber(WorkerTranscriber):
 def __init__(self,model_dir,*,startup_timeout=120,clock=time.monotonic):
  path=Path(model_dir).resolve()
  if not (path/'model.bin').is_file():raise ValueError('Local Whisper weights required')
  config={'model_dir':str(path),'device':'cpu','compute_type':'int8','threads':4,
          'beam_size':5,'repetition_penalty':1.2,'no_repeat_ngram_size':4}
  super().__init__(config,'mtq.robust_speech_worker',python_executable=sys.executable,
    startup_timeout=startup_timeout,clock=clock)
