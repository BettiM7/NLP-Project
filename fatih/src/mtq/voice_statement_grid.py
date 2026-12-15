"""Restore explicit two-statement boundaries only for a complete truth-value grid."""
from copy import deepcopy
import re

FIRST=re.compile(r'\bstatement\s+(?:one|1|I)\b\s*[:,.;]?\s*',re.I)
SECOND=re.compile(r'\bstatement\s+(?:two|2|II)\b\s*[:,.;]?\s*|\bstatement\s+to(?=\s+(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b)\s*',re.I)
THIRD=re.compile(r'\bstatement\s+(?:three|3|III)\b',re.I)


def truth_grid(question):
 pairs=[]
 for o in question['options']:
  words=re.findall(r'[a-z]+',o['text'].casefold())
  if len(words)!=2 or any(w not in {'true','false'} for w in words):return False
  pairs.append(tuple(words))
 return len(pairs)==4 and set(pairs)=={('true','true'),('true','false'),('false','true'),('false','false')}


def normalize_grid_labels(question):
 out=deepcopy(question);text=question['text']
 if not truth_grid(question) or THIRD.search(text):return out
 a,b=FIRST.search(text),SECOND.search(text)
 if not a or not b or a.end()>=b.start():return out
 one=text[a.end():b.start()].strip();two=text[b.end():].strip()
 if not one or not two:return out
 out['text']=text[:a.start()]+'Statement 1: '+one+' Statement 2: '+two
 out['truth_grid_normalization']={'version':'truth-grid-boundaries-v1','changed':out['text']!=text,'options_changed':False,'input_question':text}
 return out


class TruthGridLabelTranscriber:
 def __init__(self,transcriber):self.transcriber=transcriber
 def transcribe_question(self,*args,**kwargs):return normalize_grid_labels(self.transcriber.transcribe_question(*args,**kwargs))
