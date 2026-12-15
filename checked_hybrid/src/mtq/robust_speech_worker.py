"""No-repetition decoding hypothesis; no options, answer keys or LLM rewriting."""
import json,sys,time


def main():
 try:
  import numpy as np
  from faster_whisper import WhisperModel
  config=json.loads(sys.stdin.readline());start=time.monotonic()
  model=WhisperModel(config['model_dir'],device='cpu',compute_type='int8',cpu_threads=config['threads'],local_files_only=True)
  def decode(path):
   segments,_=model.transcribe(path,language='en',beam_size=config['beam_size'],temperature=0,
     repetition_penalty=config['repetition_penalty'],no_repeat_ngram_size=config['no_repeat_ngram_size'],
     condition_on_previous_text=False,without_timestamps=True)
   return ' '.join(s.text.strip() for s in segments).strip()
  decode(np.zeros(16000,dtype=np.float32))
  print(json.dumps({'ready':True,'load_warm_seconds':time.monotonic()-start,'config':config}),flush=True)
 except Exception as e:
  print(json.dumps({'error':f'{type(e).__name__}: {e}'}),flush=True);return
 for line in sys.stdin:
  try:
   r=json.loads(line);start=time.monotonic();texts={k:decode(v) for k,v in r['files'].items()}
   print(json.dumps({'texts':texts,'elapsed_seconds':time.monotonic()-start}),flush=True)
  except Exception as e:print(json.dumps({'error':f'{type(e).__name__}: {e}'}),flush=True)

if __name__=='__main__':main()
