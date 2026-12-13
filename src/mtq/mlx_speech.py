"""Optional isolated Apple-Silicon worker using the shared bounded speech RPC."""
from pathlib import Path
import time
from mtq.speech_process import WorkerTranscriber

class MLXTranscriber(WorkerTranscriber):
 def __init__(self,model_dir,python_executable,*,startup_timeout=120,clock=time.monotonic):
  path=Path(model_dir).resolve()
  if not (path/'weights.safetensors').is_file() or not (path/'config.json').is_file():
   raise ValueError('Local MLX safe weights/config required')
  super().__init__({'model_dir':str(path),'backend':'mlx-whisper-turbo','language':'en'},
    'mtq.mlx_speech_worker',python_executable=python_executable,startup_timeout=startup_timeout,clock=clock)
