"""Two bounded domain tools: raw observations in, mathematical transformation in code."""

import math
import re

from mtq.calculator import log_base


FIELDS={'decay_time':['initial','after','elapsed','target'],
        'logarithm_base':['value','numerator','denominator']}


def family(question):
    text=question['text']
    if re.search(r'radioactive|isotope',text,re.I) and re.search(
        r'how many\s+(?:days|hours|years|minutes|seconds)|how long',text,re.I) and re.search(
        r'(?:later|after)\b.{0,80}\bremain',text,re.I) and not re.search(r'half[- ]life',text,re.I):
        return 'decay_time'
    log=re.search(r'\\log_\{?([a-z])\}?',text,re.I)
    if log and re.search(r'\b(?:find|determine|solve for)\s+(?:the\s+base\s+)?'+re.escape(log[1])+r'\b',text.replace('$',''),re.I):
        return 'logarithm_base'
    return None


def parameter_schema(kind):
    return {'type':'object','properties':{k:{'type':'number'} for k in FIELDS[kind]},
            'required':FIELDS[kind],'additionalProperties':False}


def instruction(kind):
    if kind=='decay_time':
        return ('Copy the observations from the QUESTION into parameters: initial=starting amount; '
                'after=amount remaining at the measured observation; elapsed=time between start and that '
                'observation; target=desired remaining amount. Use consistent amount units and the question\'s '
                'time unit. Do not invent an equation; the decay_time tool constructs it.')
    return ('Copy the logarithm equation from the QUESTION into parameters: value=the logarithm argument; '
            'numerator and denominator=the stated logarithm VALUE, including its sign, as a fraction. '
            'For a decimal use denominator 1. Do not invert the fraction or derive a power; '
            'the logarithm_base tool solves for the base.')


def evaluate(kind,parameters,*,round_integer=False):
    if kind not in FIELDS or not isinstance(parameters,dict) or set(parameters)!=set(FIELDS[kind]):
        raise ValueError('Unexpected typed-tool parameters')
    if any(type(v) not in {int,float} or not math.isfinite(v) or abs(v)>1e100 for v in parameters.values()):
        raise ValueError('Typed-tool arguments must be bounded finite numbers')
    if kind=='decay_time':
        initial,after,elapsed,target=(parameters[k] for k in FIELDS[kind])
        if not (initial>after>0 and elapsed>0 and 0<target<=initial):
            raise ValueError('Future decay time needs decreasing positive amounts and positive elapsed time')
        value=elapsed*math.log(target/initial)/math.log(after/initial)
    else:
        if parameters['denominator']==0:raise ValueError('Zero logarithm-value denominator')
        value=log_base(parameters['value'],parameters['numerator']/parameters['denominator'])
        if value<=0 or value==1:raise ValueError('Invalid real logarithm base')
    if not math.isfinite(value) or abs(value)>1e100:raise ValueError('Unbounded typed-tool result')
    result={'tool':kind,'arguments':dict(parameters),'unrounded_result':value,
            'expression':kind+'('+','.join(f'{k}={v}' for k,v in parameters.items())+')','result':value}
    if kind=='decay_time' and round_integer:
        result.update(result=round(value),rounding='nearest integer requested by question')
    return result
