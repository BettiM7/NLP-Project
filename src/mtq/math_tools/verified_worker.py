"""Source-bound mathematical request executed under the parent's process deadline."""
import json
import sys
from mtq.math_tools.verified import execute

if __name__=='__main__':
    try:
        raw=sys.stdin.read(16385)
        if len(raw)>16384:raise ValueError('Request too large')
        print(json.dumps({'ok':True,'result':execute(json.loads(raw))},allow_nan=False))
    except Exception as error:print(json.dumps({'ok':False,'error':f'{type(error).__name__}: {error}'}))
