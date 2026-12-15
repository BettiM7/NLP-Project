"""Let the quality layer rescue empty ASR while preserving explicit missingness.

Missing speech is represented as missing speech, never reconstructed from quiz
knowledge. The original model output remains in asr_quality.raw_texts.
"""
from copy import deepcopy
from pathlib import Path
import tempfile,time


class PartialTranscriptAdapter:
    """Reuse bounded worker inference, but allow genuine empty-string outputs.

    Malformed responses, downloads, and worker failures still raise. Empty
    strings reach the versioned quality layer for one bounded rescue attempt.
    """
    def __init__(self,asr,*,clock=time.monotonic):self.asr=asr;self.clock=clock

    def transcribe_question(self,client,served,*,deadline):
        start=self.clock();question=deepcopy(served.question)
        clips=[('question',question['audio'])]+[(f"option_{o['id']}",o['audio']) for o in question['options']]
        with tempfile.TemporaryDirectory(prefix='mtq-partial-audio-') as temp:
            files={}
            for key,route in clips:
                if self.clock()>=deadline:raise TimeoutError('No audio download budget')
                path=Path(temp)/(key+'.wav');path.write_bytes(client.download_audio(route,deadline=deadline));files[key]=path
            download_seconds=self.clock()-start
            left=deadline-self.clock()
            if left<=0:raise TimeoutError('No ASR budget')
            result=self.asr.transcribe_files(files,timeout=left)
        if (not isinstance(result,dict) or not isinstance(result.get('texts'),dict)
                or set(result['texts'])!=set(files) or any(not isinstance(v,str) for v in result['texts'].values())):
            raise ValueError('Primary ASR must return exactly the requested clips as text')
        if self.clock()>=deadline:raise TimeoutError('Primary ASR exceeded deadline')
        texts=result['texts'];question['text']=texts['question']
        question['options']=[{'id':o['id'],'text':texts[f"option_{o['id']}"]} for o in question['options']]
        question['transcription']={'config':dict(self.asr.config),'download_seconds':download_seconds,
            'recognition_seconds':result['elapsed_seconds'],'total_seconds':self.clock()-start,
            'partial_adapter':'empty-ASR-rescue-v1','empty_clips':[k for k,v in texts.items() if not v.strip()]}
        return question


class UnintelligiblePlaceholderTranscriber:
    """Give unresolved recordings unique structural markers, never guessed text.

    This prevents duplicate/empty ASR strings from breaking option identity.
    The quality gate must still withhold a selected marked option or question.
    """
    def __init__(self,transcriber):self.transcriber=transcriber

    def transcribe_question(self,*args,**kwargs):
        out=deepcopy(self.transcriber.transcribe_question(*args,**kwargs))
        unresolved=out.get('unresolved_asr_clips',[])
        valid={'question',*(f"option_{o['id']}" for o in out['options'])}
        if not isinstance(unresolved,list) or any(not isinstance(k,str) or k not in valid for k in unresolved):
            raise ValueError('Unresolved ASR keys must identify original clips')
        raw={}
        if 'question' in unresolved:
            raw['question']=out['text'];out['text']='[Unintelligible question recording]'
        for option in out['options']:
            key=f"option_{option['id']}"
            if key in unresolved:
                raw[key]=option['text'];option['text']=f"[Unintelligible recording: option {option['id']}]"
        out['asr_placeholders']={'version':'explicit-missing-recordings-v1','original_texts':raw,
                                 'content_inferred':False}
        return out
