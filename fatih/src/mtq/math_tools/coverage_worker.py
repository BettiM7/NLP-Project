import json
import sys
from mtq.math_tools.coverage import execute


def main():
    try:
        raw=sys.stdin.read(16385)
        if len(raw)>16384:raise ValueError('Request too large')
        output=json.dumps({'ok':True,'result':execute(json.loads(raw))},allow_nan=False)
        if len(output)>16384:raise ValueError('Result too large')
        print(output)
    except Exception as error:print(json.dumps({'ok':False,'error':f'{type(error).__name__}: {error}'}))


if __name__=='__main__':main()
