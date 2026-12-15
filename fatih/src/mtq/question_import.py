"""Normalize review archives without promoting curated answers into server grades."""

import hashlib
import json
import unicodedata


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def content_key(text,options):
    payload=[normalized(text),sorted(normalized(o) for o in options)]
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def manually_edited(question):
    answer=question.get('answer') or {}
    original=question.get('live_answer')
    return bool(question.get('correction_note') or answer.get('source') in {'curated','manual','claimed','reviewed'}
                or (original is not None and answer!=original))


class QuestionCatalog:
    def __init__(self):self.rows={}

    def question(self,text,options,category,origin):
        if not isinstance(text,str) or not text.strip() or len(options)!=4 or not all(isinstance(o,str) and o.strip() for o in options):
            raise ValueError('Text imports require a complete question and four text options')
        if len({normalized(o) for o in options})!=4:raise ValueError('Duplicate normalized options')
        key=content_key(text,options)
        if key not in self.rows:
            self.rows[key]={'question_key':key,'mode':'text','text':text,'options':list(options),
                            'categories':[],'sources':[],'servings':[],'reviews':[],
                            'upstream_answer_claims':[],'flags':[]}
        row=self.rows[key]
        if category not in row['categories']:row['categories'].append(category)
        if origin not in row['sources']:row['sources'].append(origin)
        return row

    def option(self,row,text):
        if text is None:return None
        if not isinstance(text,str):raise ValueError('Answer text must be text or null')
        return next((o for o in row['options'] if normalized(o)==normalized(text)),None)

    def attempt(self,row,*,round_id,served_id,text,outcome,points,origin,local=False,manual=False,timestamp=None):
        selected=self.option(row,text)
        if text is not None and selected is None:
            if 'answer_text_not_an_option' not in row['flags']:row['flags'].append('answer_text_not_an_option')
        evidence='unverified_report'
        if not manual and selected is not None and outcome in {'correct','wrong'}:
            if local or (outcome=='correct' and type(points) is int and points in {1,3,5}) or (outcome=='wrong' and type(points) is int and points==-1):
                evidence='recorded_server_grade'
        if manual:evidence='manual_claim'
        record={'round_id':round_id,'served_id':served_id,'selected_text':selected if selected is not None else text,
                'reported_outcome':outcome,'points':points,'evidence_kind':evidence,'timestamp':timestamp,'sources':[origin]}
        # Deduplicate the same serving even when it appears in a merged store and legacy log.
        identity=lambda x:(x['round_id'],x['served_id'],normalized(x['selected_text']) if x['selected_text'] else None,
                           x['reported_outcome'],x['points'],x['evidence_kind'],x['timestamp'] if x['served_id'] is None else None)
        previous=next((s for s in row['servings'] if identity(s)==identity(record)),None)
        if previous:
            if origin not in previous['sources']:previous['sources'].append(origin)
        else:row['servings'].append(record)

    def review(self,row,review,origin):
        public={k:review[k] for k in ['status','text','note','url','source_url'] if k in review and isinstance(review[k],(str,type(None)))}
        public['origin']=origin
        if public not in row['reviews']:row['reviews'].append(public)

    def add_local(self,records):
        for q in records:
            origin='local:seen_questions.jsonl#'+str(q['round_id'])+'/'+str(q['question_id'])
            row=self.question(q['text'],[o['text'] for o in q['options']],q['category'],origin)
            if q.get('answer_status')=='quarantined' and 'local_quarantine' not in row['flags']:row['flags'].append('local_quarantine')
            for attempt in q['attempts']:
                self.attempt(row,round_id=q['round_id'],served_id=q['question_id'],text=attempt.get('selected_text'),
                             outcome=attempt.get('server_outcome'),points=attempt.get('points'),origin=origin,
                             local=True,manual=False)

    def add_store(self,records,manual_serving_ids=()):
        for q in records:
            if q.get('mode')!='text':continue
            origin='drive:questions.zip/questions/questions.jsonl#'+q['qkey']
            row=self.question(q['text'],q['options'],q['category'],origin)
            for serving in q['servings']:
                self.attempt(row,round_id=serving.get('round_id'),served_id=serving.get('served_id'),
                             text=serving.get('chosen_text'),outcome=serving.get('outcome'),points=serving.get('points'),
                             timestamp=serving.get('ts'),origin=origin,
                             manual=(serving.get('round_id'),serving.get('served_id')) in manual_serving_ids)
            upstream=q.get('answer',{})
            row['upstream_answer_claims'].append({'source':origin,'status':upstream.get('status'),'text':upstream.get('text')})
            for review in q.get('reviews',[]):self.review(row,review,origin)

    def add_logs(self,files):
        for filename,records in files:
            for line,q in enumerate(records,1):
                if q.get('mode')!='text':continue
                origin='drive:'+filename+'#line-'+str(line)
                row=self.question(q['text'],[o['text'] for o in q['options']],q['category'],origin)
                manual=manually_edited(q)
                for field in ['live_answer','answer']:
                    answer=q.get(field)
                    if not answer:continue
                    choice=answer.get('option_text')
                    if choice is None:
                        choice=next((o['text'] for o in q['options'] if o['id']==answer.get('option_id')),None)
                    self.attempt(row,round_id=q.get('round_id'),served_id=q.get('question_id'),text=choice,
                                 outcome=answer.get('outcome'),points=answer.get('points'),timestamp=q.get('served_at'),
                                 origin=origin+':'+field,manual=manual if field=='answer' else False)
                if q.get('correction_note'):
                    self.review(row,{'status':'claimed','text':q.get('answer',{}).get('option_text'),
                                     'note':q['correction_note']},origin)
                if q.get('reference_review'):
                    self.review(row,{**q['reference_review'],'text':q.get('answer',{}).get('option_text')},origin)

    def finalize(self):
        output=[]
        for row in self.rows.values():
            positive={s['selected_text'] for s in row['servings'] if s['evidence_kind']=='recorded_server_grade' and s['reported_outcome']=='correct'}
            negative={s['selected_text'] for s in row['servings'] if s['evidence_kind']=='recorded_server_grade' and s['reported_outcome']=='wrong'}
            unverified={s['selected_text'] for s in row['servings'] if s['evidence_kind']!='recorded_server_grade' and s['reported_outcome']=='correct' and s['selected_text'] is not None}
            reviewed={self.option(row,r.get('text')) for r in row['reviews'] if r.get('text') is not None}
            reviewed.discard(None)
            if 'local_quarantine' in row['flags']:status='quarantined'
            elif len(positive)>1 or positive&negative:status='conflicting_server_grades'
            elif positive:status='server_recorded'
            elif unverified or reviewed or any(c.get('text') for c in row['upstream_answer_claims']):status='review_or_unverified_only'
            else:status='unknown'
            disputes=bool((reviewed-positive if positive else reviewed&negative) or reviewed&negative)
            result={**row,'answer_status':status,'server_correct_texts':sorted(positive),
                    'server_wrong_texts':sorted(negative),'unverified_correct_texts':sorted(unverified),
                    'review_answer_texts':sorted(reviewed),'review_disagrees_with_recorded_grade':disputes,
                    'evaluation_use':'Seen/team development data, not a fresh independent evaluation set'}
            if len(row['categories'])>1 and 'category_disagreement' not in result['flags']:result['flags'].append('category_disagreement')
            output.append(result)
        return sorted(output,key=lambda r:r['question_key'])
