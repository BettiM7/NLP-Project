"""Offline prototype integration of semantic retrieval and bounded evidence use."""

import hashlib
import json
import time

import numpy as np

from mtq.embeddings import EmbeddingClient
from mtq.evidence_solver import EvidenceSolver
from mtq.improved_retrieval import ImprovedIndex, query_text
from mtq.retrieval import PassageIndex, context_prompt
from mtq.solving import answer_schema, build_prompt, validate_choice


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_index(root):
    config=json.loads((root/'knowledge/retrieval-v2-config.json').read_text())
    folder=root/config['cache_path']
    metadata=json.loads((folder/'manifest.json').read_text())
    corpus=root/config['corpus_path']
    if digest(corpus)!=config['corpus_sha256'] or metadata['corpus_sha256']!=config['corpus_sha256']:
        raise ValueError('Semantic corpus changed')
    if digest(folder/'documents.npy')!=metadata['documents_sha256']:
        raise ValueError('Embedding matrix changed')
    raw=PassageIndex(corpus)
    index=ImprovedIndex(raw.passages,np.load(folder/'documents.npy',allow_pickle=False))
    if [p['id'] for p in index.passages]!=metadata['passage_ids']:
        raise ValueError('Embedding passage order mismatch')
    return config,metadata,index


class SemanticRetriever:
    def __init__(self,index,client,*,method='dense',clock=time.monotonic):
        self.index,self.client,self.method,self.clock=index,client,method,clock
        self.last_metadata={}

    def search(self,question,*,timeout,top_k=5):
        start=self.clock()
        self.last_metadata={}
        vector=self.client.embed(['search_query: '+query_text(question)],timeout=timeout)[0]
        elapsed=self.clock()-start
        if elapsed>=timeout:
            raise TimeoutError('Query embedding exhausted retrieval budget')
        hits=self.index.search(question,method=self.method,vector=vector,top_k=top_k)
        self.last_metadata={'query_embedding_seconds':elapsed,'total_retrieval_seconds':self.clock()-start,
                            'method':self.method,'passages':hits}
        return hits


class ImprovedRAGSolver:
    def __init__(self,client,retriever,*,mode='single',planner=None,selection='menu',clock=time.monotonic):
        if mode not in {'single','evidence','tools'}:
            raise ValueError('Unknown evidence mode')
        self.client,self.retriever,self.mode,self.clock=client,retriever,mode,clock
        self.evidence=EvidenceSolver(client,planner,allow_calculator=mode=='tools',selection=selection,
                                     numeric_mapping=mode=='tools',typed_math=mode=='tools',clock=clock)
        self.last_trace=[]

    def solve(self,question,timeout):
        deadline=self.clock()+timeout
        self.last_trace=[]
        remaining=deadline-self.clock()
        if remaining<=0:
            raise TimeoutError('No retrieval time remains')
        hits=self.retriever.search(question,timeout=min(5.,remaining*.25))
        self.last_trace.append({'stage':'retrieval',**self.retriever.last_metadata})
        remaining=deadline-self.clock()
        if remaining<=0:
            raise TimeoutError('Retrieval exhausted the shared question budget')
        if self.mode!='single':
            try:
                result=self.evidence.solve(question,remaining,passages=hits)
            finally:
                self.last_trace.extend(self.evidence.last_trace)
        else:
            prompt=context_prompt(question,hits) if hits else build_prompt(question)
            schema=answer_schema(question)
            raw=self.client.generate(prompt,timeout=remaining,format_schema=schema)
            result={'option_id':validate_choice(raw,question),'raw_response':raw,'prompt':prompt,
                    'format_schema':schema,'generation_metadata':dict(self.client.last_metadata)}
        return {**result,'strategy':'rag-v2-'+self.mode,'retrieval_trace':self.last_trace,
                'used_retrieval':bool(hits),'evidence_selection':self.evidence.selection}
