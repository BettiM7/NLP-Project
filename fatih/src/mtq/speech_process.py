"""Bootstrap for optional local speech workers; existing bounded RPC is reused."""
import os
from pathlib import Path
from queue import Queue
import subprocess,tempfile,time
from threading import Thread
from mtq.speech import WhisperTranscriber


class WorkerTranscriber(WhisperTranscriber):
 def __init__(self,config,worker_module,*,python_executable,startup_timeout=120,clock=time.monotonic):
  exe=Path(python_executable).absolute()
  if not exe.is_file():raise ValueError('Speech interpreter missing')
  self.clock=clock;self.config=dict(config);self.model_dir=Path(config['model_dir']).resolve()
  self._responses=Queue();self._stderr=tempfile.TemporaryFile(mode='w+')
  root=Path(__file__).resolve().parents[2]
  env={**os.environ,'HF_HUB_OFFLINE':'1','PYTHONPATH':str(root/'src')}
  self._process=subprocess.Popen([str(exe),'-m',worker_module],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
    stderr=self._stderr,text=True,bufsize=1,env=env)
  def read_lines():
   for line in self._process.stdout:self._responses.put(line)
   self._responses.put(None)
  self._reader=Thread(target=read_lines,daemon=True);self._reader.start()
  try:
   self._send(self.config);self.startup=self._receive(startup_timeout)
   if not self.startup.get('ready'):raise RuntimeError('Speech worker not warmed')
  except Exception:self.close();raise
