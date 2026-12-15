"""Question-only Wikimedia raw-document discovery, with bounded worker execution."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata

import requests
from mtq.improved_retrieval import terms

VERSION='wikimedia-discovery-v1'
API='https://en.wikipedia.org/w/api.php'
AGENT='AttentionFindsMoneyResearch/0.3 (+https://github.com/BettiM7/NLP-Project; USI NLP academic prototype)'
MAX_BYTES=2_000_000
MAX_SECONDS=10.
STOP=set(('a an the of in on to for from and or is are was were as by with which what how why when where '
          'this that these those following best describes describe primary fundamental principle term '
          'according article context find calculate compute evaluate simplify solve does do did would be has have had can could will most some all '
          'its their his her whom who into than between during through explain explains statement '
          'correct true false respectively generally typically mainly explore explored under').split())
ENTITY_STOP=STOP|{'find','calculate','compute','evaluate','express','suppose','given','let','statement','i','ii','iii'}


def sha(text):return hashlib.sha256(text.encode()).hexdigest()


def plan_queries(text):
    if not isinstance(text,str) or not text.strip() or len(text)>4000:raise ValueError('Question text needs1–4000 characters')
    quotes=[]
    for pattern in [r'"([^"\n]{2,100})"',r'“([^”\n]{2,100})”',r"(?<!\w)'([^'\n]{2,100})'(?!\w)"]:
        for match in re.finditer(pattern,text):quotes.append(match[1].strip())
    words=list(re.finditer(r"[^\W\d_][\w’'\-–]*",text,flags=re.UNICODE));entities=[];current=[];end=-2
    for m in words:
        word=m[0];proper=word[0].isupper() and word.casefold() not in ENTITY_STOP and len(word)>1
        if proper and (not current or not text[end:m.start()].strip()):current.append(word)
        elif proper:
            if current:entities.append(' '.join(current))
            current=[word]
        else:
            if current:entities.append(' '.join(current));current=[]
        end=m.end()
    if current:entities.append(' '.join(current))
    entities=list(dict.fromkeys(e for e in entities if not any(e in q for q in quotes)))[:4]
    quotes=list(dict.fromkeys(quotes))[:2]
    lexical=[w for w in re.findall(r"[^\W_]+(?:[’'\-–][^\W_]+)*",text,flags=re.UNICODE)
             if w.casefold() not in STOP and len(w)>1]
    entity_words=set(' '.join(entities+quotes).casefold().split())
    relations=list(dict.fromkeys(w for w in lexical if w.casefold() not in entity_words and not w.isdigit()))[:5]
    anchor=' '.join(['"'+q.replace('"','')+'"' for q in quotes]+entities[:2])
    if not anchor:anchor=' '.join(lexical[:7])
    queries=[anchor,anchor+' '+' '.join(relations[:3])]
    queries=list(dict.fromkeys(' '.join(q.split())[:220] for q in queries if q.strip()))[:2]
    if not queries:raise ValueError('No usable query terms')
    return {'version':VERSION,'question_text':text,'entities':entities,'quoted_works':quotes,'relation_terms':relations,'queries':queries}


class ArticleHTML(HTMLParser):
    """Extract rendered paragraphs/headings; no execution or following HTML links."""
    def __init__(self):
        super().__init__(convert_charrefs=True);self.stack=[];self.ignore=0;self.active=None;self.parts=[];self.heading='Introduction';self.paragraphs=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs);classes=set(attrs.get('class','').split())
        skip=tag in {'script','style','table','sup','figure','nav','math'} or bool(classes&{'reference','references','reflist','mw-editsection','navbox','infobox','hatnote','metadata','ambox','toc'})
        self.stack.append((tag,skip))
        if skip:self.ignore+=1
        if self.ignore:return
        if tag in {'p','li','h2','h3','h4','h5'} and self.active is None:self.active=tag;self.parts=[]
        if tag=='br' and self.active:self.parts.append(' ')
        if tag=='img' and self.active and 'mwe-math-fallback-image-inline' in classes:self.parts.append(attrs.get('alt',''))
    def handle_endtag(self,tag):
        if self.active==tag and not self.ignore:
            text=' '.join(''.join(self.parts).split()).strip()
            if tag.startswith('h'):
                if text:self.heading=text
            elif len(text)>=45 and self.heading.casefold() not in {'references','notes','external links','bibliography','further reading','sources'}:
                self.paragraphs.append({'heading':self.heading,'text':text})
            self.active=None;self.parts=[]
        # HTMLParser is not a browser DOM; tolerate void/mismatched tags while
        # unwinding the nearest matching tag instead of allowing ignored state leaks.
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:
                self.ignore-=sum(1 for _,skip in self.stack[i:] if skip);self.stack=self.stack[:i];break
    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs);self.handle_endtag(tag)
    def handle_data(self,data):
        if self.active and not self.ignore:self.parts.append(data)


def chunks(article,max_chars=1700):
    result=[]
    for index,p in enumerate(article['paragraphs']):
        text=p['text'];start=0
        while start<len(text):
            end=min(len(text),start+max_chars)
            if end<len(text):
                boundaries=[m.end() for m in re.finditer(r'[.!?]\s+',text[start:end])]
                if boundaries:end=start+boundaries[-1]
                else:
                    cut=text.rfind(' ',start,end)
                    if cut>start:end=cut
            while end>start and text[end-1].isspace():end-=1
            if end<=start:raise ValueError('Unchunkable paragraph')
            fragment=text[start:end]
            result.append({'id':f"wiki-live-{article['page_id']}-{article['revision_id']}-p{index}-{start}",
              'document_id':f"wiki-{article['page_id']}-{article['revision_id']}",'title':article['title'],
              'heading':p['heading'],'text':fragment,'paragraph_index':index,'source_start':start,'source_end':end,
              'source_url':article['source_url'],'license':article['license'],'article_text_sha256':article['text_sha256']})
            start=end
            while start<len(text) and text[start].isspace():start+=1
    return result


def rank_passages(plan,passages,top_k=5):
    if not 1<=top_k<=5:raise ValueError('At most five reader passages')
    q=set(terms(plan['question_text']));anchors=plan['entities']+plan['quoted_works']
    counts=[Counter(terms(p['text'])) for p in passages];df=Counter(t for c in counts for t in c)
    n=len(passages);average=sum(sum(c.values()) for c in counts)/max(1,n)
    scored=[]
    for p,c in zip(passages,counts):
        score=0.;length=sum(c.values())
        for t in q&c.keys():
            idf=math.log(1+(n-df[t]+.5)/(df[t]+.5))
            score+=idf*c[t]*2.2/(c[t]+1.2*(.25+.75*length/max(1,average)))
        title=set(terms(p.get('title','')));heading=set(terms(p.get('heading','')))
        score+=1.4*len(q&title)+.5*len(q&heading)
        body=' '.join(p['text'].casefold().split());name=' '.join(p.get('title','').casefold().split())
        for a in anchors:
            if a.casefold() in name:score+=3
            if a.casefold() in body:score+=2
        if score>0:scored.append((score,p))
    scored.sort(key=lambda x:(-x[0],x[1]['id']))
    selected=[];docs=Counter();seen=set()
    for score,p in scored:
        page_key=re.sub(r'-\d+$','',p['document_id'])
        if p['text'] in seen or docs[page_key]>=2:continue
        if sum(len(r['text']) for r in selected)+len(p['text'])>9000:continue
        selected.append({**p,'discovery_score':score});docs[page_key]+=1;seen.add(p['text'])
        if len(selected)==top_k:break
    return selected


class WikimediaSourceClient:
    def __init__(self,cache_dir,*,clock=time.monotonic,session=None):
        self.cache=Path(cache_dir);self.cache.mkdir(parents=True,exist_ok=True)
        self.clock=clock;self.session=session or requests.Session();self.session.headers.update({'User-Agent':AGENT,'Accept-Encoding':'gzip'})
        self.calls=[];self.last_request=None
    def request(self,params,deadline):
        if len(self.calls)>=5:raise ValueError('Request cap reached')
        if self.last_request is not None:
            delay=max(0.,.15-(self.clock()-self.last_request))
            if delay:
                if self.clock()+delay>=deadline:raise TimeoutError('Source deadline before spacing')
                time.sleep(delay)
        left=deadline-self.clock()
        if left<=.05:raise TimeoutError('Source deadline exhausted')
        self.last_request=self.clock();record={'parameters':params,'started_seconds':self.last_request};self.calls.append(record)
        with self.session.get(API,params={'format':'json','formatversion':2,'maxlag':5,**params},timeout=(min(2.,left/2),min(3.,left/2)),stream=True,allow_redirects=False) as response:
            record['status']=response.status_code
            if response.status_code in {403,429,503}:
                record['retry_after']=response.headers.get('Retry-After');raise RuntimeError('Wikimedia throttled; stop without retry')
            response.raise_for_status();raw=bytearray()
            for block in response.iter_content(32768):
                if self.clock()>=deadline:raise TimeoutError('Source download deadline')
                raw.extend(block)
                if len(raw)>MAX_BYTES:raise ValueError('Raw document exceeds byte cap')
        data=json.loads(raw)
        if 'error' in data:raise RuntimeError('Wikimedia API error: '+str(data['error'].get('code')))
        record['response_bytes']=len(raw);return data
    def article(self,page_id,deadline):
        if type(page_id) is not int or page_id<=0:raise ValueError('Invalid page ID')
        target=self.cache/f'page-{page_id}.json'
        if target.exists():
            article=json.loads(target.read_text())
            if article.get('extractor_version')==VERSION and article.get('snapshot_path') and Path(article['snapshot_path']).is_file() and article['page_id']==page_id and 0<=time.time()-article['accessed_epoch']<86400:
                if sha(json.dumps(article['paragraphs'],ensure_ascii=False))!=article['text_sha256'] or sha(article['html'])!=article['html_sha256']:
                    raise ValueError('Source document cache hash mismatch')
                return article,True
        data=self.request({'action':'parse','pageid':page_id,'prop':'text|revid|properties','redirects':1,'disableeditsection':1},deadline)['parse']
        properties=data.get('properties',{})
        names=set(properties) if isinstance(properties,dict) else {p.get('name') for p in properties}
        if 'disambiguation' in names:raise ValueError('Disambiguation page is not evidence')
        html=data['text'] if isinstance(data['text'],str) else data['text']['*']
        parser=ArticleHTML();parser.feed(html);parser.close()
        if not parser.paragraphs:raise ValueError('No usable article paragraphs')
        revision=data['revid'];actual=data['pageid']
        if type(revision) is not int or revision<=0 or actual!=page_id:raise ValueError('Page/revision identity mismatch')
        article={'page_id':page_id,'revision_id':revision,'title':data['title'],'html':html,'html_sha256':sha(html),
                 'paragraphs':parser.paragraphs,'text_sha256':sha(json.dumps(parser.paragraphs,ensure_ascii=False)),
                 'source_url':f'https://en.wikipedia.org/w/index.php?oldid={revision}',
                 'license':'Wikipedia text CC BY-SA; preserve page attribution and exceptions',
                 'accessed':datetime.now(timezone.utc).isoformat(),'accessed_epoch':time.time(),'extractor_version':VERSION}
        snapshot=self.cache/f"page-{page_id}-revision-{revision}-{article['html_sha256'][:12]}.json"
        article['snapshot_path']=str(snapshot)
        if not snapshot.exists():snapshot.write_text(json.dumps(article,ensure_ascii=False)+'\n')
        temp=target.with_suffix('.tmp');temp.write_text(json.dumps(article,ensure_ascii=False)+'\n');temp.replace(target)
        return article,False
    def discover(self,text,*,timeout=10.):
        start=self.clock();deadline=start+min(timeout,MAX_SECONDS);plan=plan_queries(text);self.calls=[];errors=[];candidates=[];seen=set()
        for query_index,query in enumerate(plan['queries']):
            try:
                data=self.request({'action':'query','list':'search','srsearch':query,'srlimit':3,'srnamespace':0},deadline)
                for query_rank,hit in enumerate(data['query']['search']):
                    candidates.append({'page_id':hit['pageid'],'title':hit['title'],'query':query,'query_index':query_index,'query_rank':query_rank})
            except Exception as error:
                errors.append({'stage':'search','query':query,'error':f'{type(error).__name__}: {error}'})
                if any(c.get('retry_after') is not None or c.get('status') in {403,429,503} for c in self.calls):break
        candidates.sort(key=lambda c:(c['query_rank'],c['query_index']))
        unique_candidates={}
        for candidate in candidates:unique_candidates.setdefault(candidate['page_id'],candidate)
        candidates=list(unique_candidates.values())
        documents=[];pool=[]
        throttled=any(c.get('status') in {403,429,503} for c in self.calls)
        for candidate in candidates[:3] if not throttled else []:
            if self.clock()>=deadline:break
            try:
                article,cached=self.article(candidate['page_id'],deadline);pool.extend(chunks(article))
                documents.append({k:article[k] for k in ['page_id','revision_id','title','source_url','text_sha256','html_sha256']}|
                                 {'cache_hit':cached,'cache_path':article['snapshot_path']})
            except Exception as error:
                errors.append({'stage':'article','page_id':candidate['page_id'],'error':f'{type(error).__name__}: {error}'})
                if any(c.get('retry_after') is not None or c.get('status') in {403,429,503} for c in self.calls):break
        return {'version':VERSION,'plan':plan,'candidates':candidates,'documents':documents,
                'passages':rank_passages(plan,pool),'requests':self.calls,'errors':errors,'elapsed_seconds':self.clock()-start}


class SourceDiscovery:
    def __init__(self,cache_dir):self.cache_dir=str(Path(cache_dir).resolve())
    def discover(self,question,*,timeout=10.):
        text=question['text'];plan_queries(text)
        budget=min(float(timeout),MAX_SECONDS)
        if budget<=0:raise TimeoutError('No discovery budget remains')
        request={'text':text,'cache_dir':self.cache_dir,'budget':max(.01,budget-.2)}
        start=time.monotonic()
        try:
            process=subprocess.run([sys.executable,'-m','mtq.source_discovery_worker'],input=json.dumps(request),text=True,capture_output=True,timeout=budget,check=True)
        except subprocess.TimeoutExpired as error:raise TimeoutError('Raw-source discovery hard deadline exceeded') from error
        data=json.loads(process.stdout)
        if not data['ok']:raise RuntimeError(data['error'])
        result=data['result'];result['wall_seconds']=time.monotonic()-start
        return result
