"""Option-aware content ranking and fixed baseline-preserving evidence allocation."""
from collections import Counter
import math
import re
from mtq.improved_retrieval import terms
from mtq.solving import answer_schema

VERSION='claim-selection-v1'
ARMS=('static_original','static_reranked','discovered_only','balanced')


def ranked(question,passages):
    answer_schema(question)
    unique={}
    for p in passages:unique.setdefault(p['text'],p)
    pool=list(unique.values());q=set(terms(question['text']))
    # Each option contributes equally; duplicate/reordered choices do not add weight.
    choices=[set(terms(o['text']))-q for o in question['options']]
    common=set.intersection(*choices) if choices else set()
    option_terms=set.union(*choices) if choices else set()
    counts=[Counter(terms(p['text'])) for p in pool]
    df=Counter(t for c in counts for t in c);n=len(pool);avg=sum(sum(c.values()) for c in counts)/max(n,1)
    result=[]
    for p,c in zip(pool,counts):
        length=sum(c.values());score=0.
        # Bounded term frequency, no question repetition or option order effect.
        for term in (q|option_terms)&c.keys():
            weight=1. if term in q or term in common else .75
            idf=math.log(1+(n-df[term]+.5)/(df[term]+.5))
            score+=weight*idf*2.2/(1+1.2*(.25+.75*length/max(avg,1)))
        # Content, not repeated article name, must establish the relation.
        title=set(terms(p.get('title','')))
        score+=min(.5,.1*len(q&title))
        result.append({**p,'claim_selection_score':score})
    return sorted(result,key=lambda p:(-p['claim_selection_score'],p['id']))


def select(question,static,discovered,arm='balanced'):
    if arm not in ARMS:raise ValueError('Unknown selection arm')
    if arm=='static_original':return list(static)
    old=ranked(question,static);new=ranked(question,discovered)
    if arm=='static_reranked':return old[:5]
    def take(pool,limit,selected):
        key=lambda p:re.sub(r'-\d+$','',p['document_id'])
        docs=Counter(key(p) for p in selected);seen={p['text'] for p in selected};added=0
        for p in pool:
            if p['text'] in seen or docs[key(p)]>=2:continue
            if sum(len(x['text']) for x in selected)+len(p['text'])>9000:continue
            selected.append(p);seen.add(p['text']);docs[key(p)]+=1;added+=1
            if added==limit:break
    result=[]
    if arm=='balanced':take(old,2,result);take(new,5-len(result),result)
    else:take(new,5,result)
    if len(result)<5 and arm=='balanced':take(old,5-len(result),result)
    return result
