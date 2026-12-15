"""Lossless statement-label boundary cleanup and evaluation-only number rendering."""
from copy import deepcopy
import re

LABEL=re.compile(r'\b(statement|assertion)\s+(one|two|three|four|[1-4]|I{1,3}|IV)\s*[,.:;]\s*',re.I)


def normalize_statement_labels(text):
    return LABEL.sub(lambda m:f'{m[1]} {m[2]}: ',text)


class LabelBoundaryTranscriber:
    """Changes only question-label punctuation; raw ASR is retained, options untouched."""
    def __init__(self,transcriber):self.transcriber=transcriber
    def transcribe_question(self,*args,**kwargs):
        raw=self.transcriber.transcribe_question(*args,**kwargs)
        out=deepcopy(raw);clean=normalize_statement_labels(raw['text'])
        out['raw_asr_question']=raw['text'];out['text']=clean
        out['transcript_normalization']={'version':'statement-boundaries-v1','changed':clean!=raw['text'],
                                        'options_changed':False}
        return out


ONES='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()


def integer_words(n):
    if n<20:return ONES[n]
    if n<100:return TENS[n//10]+(' '+ONES[n%10] if n%10 else '')
    if n<1000:return ONES[n//100]+' hundred'+(' '+integer_words(n%100) if n%100 else '')
    if n<1_000_000:return integer_words(n//1000)+' thousand'+(' '+integer_words(n%1000) if n%1000 else '')
    return str(n)


def metric_tokens(text):
    """Evaluation only. Not used for model inputs or option-ID binding."""
    text=re.sub(r'\b\d+\b',lambda m:integer_words(int(m[0])),text.lower())
    text=re.sub(r'\bmillilitres?\b',lambda m:'milliliter' if m[0]=='millilitre' else 'milliliters',text)
    text=re.sub(r'\blitres?\b',lambda m:'liter' if m[0]=='litre' else 'liters',text)
    words=re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text)
    # Optional conjunction inside a rendered cardinal, never remove general 'and'.
    return [w for i,w in enumerate(words) if not (w=='and' and i>0 and words[i-1] in {'hundred','thousand'})]
