"""Versioned admission checks for complete named-subject and literal-polarity binding.

Same extraction prompt as typed-v1; this layer does not repair invalid model output.
"""
import re
import unicodedata
from mtq.improved_retrieval import terms
from mtq.typed_answers import TypedSourceReader,normalize
from mtq.evidence_sentences import number_sentences

VERSION='typed-answers-bound-v2'


def name_groups(claim):
    text=unicodedata.normalize('NFKC',claim)
    groups=[];skip={'The','An','If','Every','All','No','It'}
    for m in re.finditer(r'\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*',text):
        words=m[0].split()
        while words and words[0] in skip:words.pop(0)
        if words==['A'] and not re.match(r'\s+(?:is|has|equals)\b',text[m.end():],re.I):continue
        if words:groups.append(' '.join(words))
    return groups


def contains_name(group,text):
    if len(group)==1 and group.isupper():return bool(re.search(r'(?<!\w)'+re.escape(group)+r'(?!\w)',unicodedata.normalize('NFKC',text)))
    return ' '+normalize(group)+' ' in ' '+normalize(text)+' '


def literal_key(text):
    text=text.strip().rstrip('.').strip();negative=False
    while True:
        m=re.match(r'^It is (?:not true|false) that\s+(.+)$',text,re.I)
        if not m:break
        negative=not negative;text=m[1]
    m=re.fullmatch(r'(.+?\bis)\s+not\s+(.+)',text,re.I)
    if m:negative=not negative;text=m[1]+' '+m[2]
    return ' '.join(re.findall(r'\w+|[^\w\s]',unicodedata.normalize('NFKC',text).casefold())),negative


def co_bound(groups,predicate,claim,text):
    if not all(contains_name(g,text) for g in groups):return False
    if len(groups)>1:
        # A bag of names/properties cannot establish their roles. Nonliteral
        # multi-entity relations need a richer verifier; fail closed here.
        return literal_key(text)[0]==literal_key(claim)[0]
    if not groups:return True
    group=groups[0];source=unicodedata.normalize('NFKC',text)
    pattern=r'(?<!\w)'+re.escape(group)+r'(?!\w)'
    match=re.search(pattern,source,0 if len(group)==1 and group.isupper() else re.I)
    if not match:return False
    end=len(source)
    for other in re.finditer(r'\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*',source[match.end():]):
        if normalize(other[0])!=normalize(group):end=match.end()+other.start();break
    local=source[match.start():end]
    return bool(predicate and len(predicate & set(terms(local)))>=min(2,len(predicate))) or (not predicate and literal_key(text)[0]==literal_key(claim)[0])


def attribute_polarities(claim,lookup):
    target=re.fullmatch(r'(.+?) is (not )?([A-Za-z-]+)[.]?',claim,re.I)
    if not target:return None,set()
    subject,negated,attribute=target.groups();values=set()
    pattern=r'(?<!\w)'+re.escape(subject)+r'\s+(?:is|was|as)\s+(not\s+)?'+re.escape(attribute)+r'(?=[.,;]|$|\s+and\s)'
    for record in lookup.values():
        text=record['quote']
        for match in re.finditer(pattern,text,re.I):
            if re.search(r'\b(?:not|false|denied|no|may|might|could)\b',text[:match.start()],re.I):continue
            values.add(bool(match[1]))
    return bool(negated),values


def admit(question,passages,result):
    output={**result,'strategy':VERSION,'base_strategy':result.get('strategy')}
    if not result.get('answer_allowed') or result.get('task_kind')!='statements':return output
    _,lookup=number_sentences(passages);p=result['plan'];failures=[]
    for key,claim in p['claims'].items():
        verdict=result['witness'][key]['verdict'];evidence=[lookup[sid]['quote'] for sid in result['witness'][key]['source_ids']]
        groups=name_groups(claim)
        ignored=set('true false not that it only every all one if then following assertion'.split())
        entity_terms=set(t for group in groups for t in terms(group));predicate=set(terms(claim))-entity_terms-ignored
        if groups and not any(co_bound(groups,predicate,claim,text) for text in evidence):
            failures.append({'assertion':key,'reason':'Named subject and predicate do not bind in one source unit'})
        attribute_polarity,stated_attributes=attribute_polarities(claim,lookup)
        if stated_attributes and ((verdict=='true' and any(v!=attribute_polarity for v in stated_attributes)) or
                                  (verdict=='false' and attribute_polarity in stated_attributes)):
            failures.append({'assertion':key,'reason':'Explicit bound attribute polarity contradicts judgment'})
        target,polarity=literal_key(claim)
        source_polarities={literal_key(record['quote'])[1] for record in lookup.values() if literal_key(record['quote'])[0]==target}
        if (verdict=='true' and any(value!=polarity for value in source_polarities)) or (verdict=='false' and polarity in source_polarities):
            failures.append({'assertion':key,'reason':'Other supplied source explicitly contradicts judged assertion'})
        if len(source_polarities)>1:failures.append({'assertion':key,'reason':'Explicit literal contradiction in supplied source units'})
        selected={literal_key(text)[1] for text in evidence if literal_key(text)[0]==target}
        if selected and ((verdict=='true' and polarity not in selected) or (verdict=='false' and polarity in selected)):
            failures.append({'assertion':key,'reason':'Verdict contradicts cited literal polarity'})
    output['binding_checks']={'version':VERSION,'passed':not failures,'failures':failures}
    if failures:output.update(status='related_insufficient',answer_allowed=False,base_mapping_option_id=result['option_id'],option_id=None,veto='Complete source binding or literal polarity failed')
    return output


class BoundTypedSourceReader:
    def __init__(self,client):self.reader=TypedSourceReader(client)
    def assess(self,question,passages,*,timeout):
        return admit(question,passages,self.reader.assess(question,passages,timeout=timeout))
