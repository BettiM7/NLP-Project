"""Bounded raw-source worker. No answers, model calls or quiz connection."""
import json
import sys
from mtq.source_discovery import WikimediaSourceClient

if __name__=='__main__':
    try:
        text=sys.stdin.read(12001)
        if len(text)>12000:raise ValueError('Request exceeds source-worker input limit')
        request=json.loads(text)
        result=WikimediaSourceClient(request['cache_dir']).discover(request['text'],timeout=request['budget'])
        print(json.dumps({'ok':True,'result':result},ensure_ascii=False))
    except Exception as error:print(json.dumps({'ok':False,'error':f'{type(error).__name__}: {error}'}))
