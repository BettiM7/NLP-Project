"""Conservative noise detection: ambiguous short symbols are not lost audio.

Versioned separately to preserve every completed v1 experiment. Repetition,
not a single interjection or chemical symbol, is the laughter signal.
"""
from copy import deepcopy
import math,re,time

LAUGH=re.compile(r'^(?:ha)+h?$|^(?:he)+h?$|^(?:ho)+h?$|^(?:hah|heh)$',re.I)
PREFIX=re.compile(r'^\s*((?:(?:ha|heh|hah|ho)[\s,!?.-]*){3,})([\s\S]*)$',re.I)


def is_laugh(word):return bool(LAUGH.fullmatch(word)) and word.casefold()!='he'


def quality(text):
 words=re.findall(r'\w+',text.casefold(),flags=re.UNICODE)
 laughs=sum(is_laugh(w) for w in words)
 pure=bool(words) and laughs==len(words) and (len(words)>=3 or any(len(w)>=4 for w in words))
 # Long fused laughter is one token; surface length also identifies degeneration.
 repeated=len(words)>=20 and len(set(words))/len(words)<.2
 bad=not words or pure or repeated
 return {'bad':bad,'laughter_fraction':laughs/max(1,len(words)),
         'content_words':len(words)-laughs,'repetition':repeated}


def strip_repeated_laughter_prefix(text):
 match=PREFIX.match(text)
 if not match:return text
 tail=match[2].lstrip(' ,.!?-')
 # Never silently replace a wholly unintelligible option with an empty string.
 return tail if tail and quality(tail)['content_words'] else text


class QualityTriggeredTranscriber:
 """Baseline ASR, one bounded re-decode of suspect clips, raw versions preserved."""
 def __init__(self,primary,secondary,*,clock=time.monotonic,max_retry_seconds=15.):
  self.primary,self.secondary=primary,secondary;self.clock=clock;self.max_retry=max_retry_seconds
  if not math.isfinite(max_retry_seconds) or max_retry_seconds<=0:
   raise ValueError('Positive finite ASR retry budget required')
  self.secondary_available=True
 def transcribe_question(self,client,served,*,deadline):
  out=deepcopy(self.primary.transcribe_question(client,served,deadline=deadline))
  texts={'question':out['text'],**{f"option_{o['id']}":o['text'] for o in out['options']}}
  raw=dict(texts);suspicious={k:v for k,v in texts.items() if quality(v)['bad']}
  audit={'version':'quality-triggered-asr-v2','raw_texts':raw,'flagged_clips':list(suspicious),
         'secondary_texts':{},'replaced_clips':[],'secondary_status':'not_needed'}
  files=getattr(client,'files',{})
  available={k:files[k]['path'] for k in suspicious if k in files}
  left=deadline-self.clock()
  if available and self.secondary_available and left>1.:
   start=self.clock()
   try:
    retry=self.secondary.transcribe_files(available,timeout=min(self.max_retry,left))
    if (not isinstance(retry,dict) or not isinstance(retry.get('texts'),dict)
        or set(retry['texts'])!=set(available)
        or any(not isinstance(v,str) for v in retry['texts'].values())):
     raise ValueError('Secondary ASR must return exactly the requested clips as text')
    audit['secondary_status']='complete';audit['secondary_texts']=retry['texts']
    for k,candidate in retry['texts'].items():
     original_quality,new_quality=quality(texts[k]),quality(candidate)
     if (not new_quality['bad'] and new_quality['content_words']>0 and
         (original_quality['bad'] or new_quality['laughter_fraction']<original_quality['laughter_fraction'])):
      texts[k]=candidate;audit['replaced_clips'].append(k)
   except (TimeoutError,RuntimeError,ValueError) as error:
    self.secondary_available=False;audit['secondary_status']='failed';audit['error']=str(error)
   audit['secondary_seconds']=self.clock()-start
  for k,v in texts.items():texts[k]=strip_repeated_laughter_prefix(v)
  out['text']=texts['question']
  out['options']=[{**o,'text':texts[f"option_{o['id']}"]} for o in out['options']]
  out['asr_quality']=audit
  out['unresolved_asr_clips']=[k for k,v in texts.items() if quality(v)['bad']]
  return out
