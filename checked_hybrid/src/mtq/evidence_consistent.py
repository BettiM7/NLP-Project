"""Versioned sentence reader with status-dependent output grammar; v2 untouched."""
from mtq.evidence_sentences import number_sentences,prompt as old_prompt,validate

VERSION='evidence-consistent-v1'


def schema(lookup):
    branches=[]
    for status,minimum,maximum,choice in [
        ('sufficient',1,4,{'enum':[0,1,2,3]}),
        ('related_insufficient',1,4,{'type':'null'}),
        ('conflicting',2,4,{'type':'null'}),
        ('irrelevant',0,0,{'type':'null'}),
    ]:
        branches.append({'type':'object','properties':{
            'status':{'const':status},'option_id':choice,
            'evidence_ids':{'type':'array','minItems':minimum,'maxItems':maximum,
                            'uniqueItems':True,'items':{'type':'string','enum':list(lookup)}},
            'reason':{'type':'string','maxLength':240}},
            'required':['status','option_id','evidence_ids','reason'],'additionalProperties':False})
    return {'oneOf':branches}


def prompt(question,numbered):
    return ('Output consistency: sufficient requires a real option ID and at least one '
            'supporting source unit. related_insufficient requires null option_id and '
            'at least one related unit. conflicting requires null option_id and units '
            'from at least two passages. irrelevant requires null option_id and no units. '
            'Choose the verdict from the supplied evidence; these format requirements '
            'never authorize inventing support or answering from memory.\n'+old_prompt(question,numbered))


class ConsistentSentenceReader:
    def __init__(self,client):self.client=client

    def assess(self,question,passages,*,timeout):
        numbered,lookup=number_sentences(passages);text=prompt(question,numbered)
        if timeout<=0:raise TimeoutError('No assessment budget remains')
        if not passages:
            return {'status':'irrelevant','option_id':None,'evidence_ids':[],
                    'citations':[],'reason':'No evidence supplied.','citation_valid':True,
                    'answer_allowed':False,'model_called':False,'reader_version':VERSION}
        raw=self.client.generate(text,timeout=timeout,format_schema=schema(lookup))
        try:result=validate(raw,lookup)
        except (ValueError,TypeError,KeyError) as error:
            result={'status':'invalid','option_id':None,'evidence_ids':[],
                    'citations':[],'reason':str(error),'citation_valid':False,'answer_allowed':False}
        return {**result,'model_called':True,'reader_version':VERSION,'raw_response':raw,'prompt':text}
