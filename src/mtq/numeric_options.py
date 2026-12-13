"""Conservative matching of computed values to unambiguous scalar answer options."""

from fractions import Fraction
import math
import re


NUMBER=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'


def scalar(text):
    if not isinstance(text,str) or len(text)>100:return None
    value=text.strip().strip('$').strip()
    match=re.fullmatch(r'([+-]?)\\(?:d?frac)\{('+NUMBER+r')\}\{('+NUMBER+r')\}',value)
    if match:
        value=('-' if match[1]=='-' else '')+match[2]+'/'+match[3]
    if not re.fullmatch('(?:'+NUMBER+')(?:\s*/\s*(?:'+NUMBER+'))?',value):return None
    if any(abs(int(e))>100 for e in re.findall(r'[eE]([+-]?\d+)',value)):return None
    try:
        parts=value.split('/')
        result=Fraction(parts[0].strip())
        if len(parts)==2:result/=Fraction(parts[1].strip())
        number=float(result)
        return number if math.isfinite(number) else None
    except (ValueError,ZeroDivisionError,OverflowError):return None


def match_numeric_options(question,value):
    if type(value) not in {int,float} or not math.isfinite(value):return None
    parsed=[scalar(o['text']) for o in question['options']]
    # No unit, direction, percentage or ambiguous wording interpretation is attempted.
    if any(v is None for v in parsed):return None
    def equivalent(v):
        if value==v:return True
        if value==0 or v==0:return False
        return abs(value-v)<=8*max(math.ulp(value),math.ulp(v))
    hits=[o['id'] for o,v in zip(question['options'],parsed) if equivalent(v)]
    return hits[0] if len(hits)==1 else None
