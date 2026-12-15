"""Status-bound grammar with the original v2 reasoning prompt and validator."""
from mtq.evidence_sentences import number_sentences,prompt,validate
from mtq.evidence_consistent import schema

VERSION='evidence-schema-only-v1'


class SchemaSentenceReader:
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
