import json
import sys
from mtq.math_tools.formulation import execute_formulation


def main():
    try:
        raw=sys.stdin.read(16385)
        if len(raw)>16384:raise ValueError('Request too large')
        result=execute_formulation(json.loads(raw))
        output=json.dumps({'ok':True,'result':result},allow_nan=False)
        if len(output)>16384:raise ValueError('Result too large')
        print(output)
    except Exception as error:print(json.dumps({'ok':False,'error':f'{type(error).__name__}: {error}'}))


if __name__=='__main__':main()
