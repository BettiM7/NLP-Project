"""One bounded mathematical operation in a process controlled by the parent timeout."""

import json
import sys

from mtq.math_tools.engine import execute


def main():
    try:
        raw=sys.stdin.read(16385)
        if len(raw)>16384:raise ValueError('Tool request too large')
        result=execute(json.loads(raw))
        output=json.dumps({'ok':True,'result':result},allow_nan=False)
        if len(output)>16384:raise ValueError('Mathematical output exceeds limit')
        print(output)
    except Exception as error:
        print(json.dumps({'ok':False,'error':f'{type(error).__name__}: {error}'}))


if __name__=='__main__':main()
