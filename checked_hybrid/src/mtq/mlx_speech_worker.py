"""Offline MLX Whisper model, same persistent JSON-line protocol as CPU worker."""
import json,sys,time


def main():
 try:
  import numpy as np
  import mlx.core as mx
  import mlx_whisper
  from importlib.metadata import version
  config=json.loads(sys.stdin.readline());start=time.monotonic()
  def transcribe(audio):
   return mlx_whisper.transcribe(audio,path_or_hf_repo=config['model_dir'],language='en',
     temperature=0,condition_on_previous_text=False,word_timestamps=False,verbose=False)['text'].strip()
  transcribe(np.zeros(16000,dtype=np.float32))
  print(json.dumps({'ready':True,'load_warm_seconds':time.monotonic()-start,
    'mlx_whisper_version':version('mlx-whisper'),'mlx_version':version('mlx'),
    'peak_memory_bytes':int(mx.get_peak_memory())}),flush=True)
 except Exception as e:
  print(json.dumps({'error':f'{type(e).__name__}: {e}'}),flush=True);return
 for line in sys.stdin:
  try:
   req=json.loads(line);start=time.monotonic()
   texts={name:transcribe(path) for name,path in req['files'].items()}
   print(json.dumps({'texts':texts,'elapsed_seconds':time.monotonic()-start,
     'peak_memory_bytes':int(mx.get_peak_memory())}),flush=True)
  except Exception as e:print(json.dumps({'error':f'{type(e).__name__}: {e}'}),flush=True)

if __name__=='__main__':main()
