"""Cleaned lexical and local semantic retrieval; no answer references are used."""

from collections import Counter
import hashlib
import math
import re
import unicodedata

import numpy as np


VERSION = 'clean-hybrid-v1'
STOP = set('a an the of in on to for from and or is are was were it its as by with '
           'which what how this that best describes following primary fundamental '
           'does do did would be has have had can could will most these'.split())
BACKMATTER = {'references', 'further reading', 'external links', 'bibliography', 'notes',
              'citations', 'sources', 'publications', 'selected publications'}


def eligible(passage):
    if passage.get('heading', '').casefold().strip() in BACKMATTER:
        return False
    text = passage['text']
    if len(text) < 70 or len(text.split()) < 9:
        return False
    # Citation-shaped author/year entries contain names but rarely explanatory evidence.
    if re.match(r'^[A-Z][\w-]+,.*?\((?:18|19|20)\d{2}\)', text[:100]):
        return False
    return True


def terms(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', text.lower()) if not unicodedata.combining(c))
    result = []
    for token in re.findall(r'[a-z]+|\d+', text):
        if token in STOP or (len(token) < 2 and not token.isdigit()):
            continue
        if token.endswith('ies') and len(token) > 4:
            token = token[:-3] + 'y'
        elif token.endswith('s') and not token.endswith('ss') and len(token) > 3:
            token = token[:-1]
        result.append(token)
    return result


def query_text(question):
    """Generic concept expansion for notation/vocabulary, never case IDs or answers."""
    text = question['text']
    extra = []
    if re.search(r'log[_\\{]|logarithm', text, re.I):
        extra.append('logarithm exponentiation inverse base rational exponent')
    if re.search(r'\bZ[_\\{]|\bmod(?:ulo)?\b|\bgiven ring\b', text, re.I):
        extra.append('modular arithmetic multiplication remainder integer ring')
    if re.search(r'percentile|normally distributed|approximately normal', text, re.I):
        extra.append('normal distribution quantile cumulative probability standard deviation')
    if re.search(r'radioactive|isotope', text, re.I):
        extra.append('radioactive decay exponential time amount')
    if re.search(r'abiotic', text, re.I):
        extra.append('abiotic nonliving physical environmental component')
    if re.search(r'sunlight', text, re.I):
        extra.append('solar light')
    if re.search(r'product', text, re.I):
        extra.append('multiplication multiply')
    return text + '\n' + ' '.join(extra)


def query_key(question):
    return hashlib.sha256(query_text(question).encode()).hexdigest()


class ImprovedIndex:
    def __init__(self, passages, vectors=None):
        self.passages = [p for p in passages if eligible(p)]
        if not self.passages:
            raise ValueError('No eligible passages')
        self.counts = [Counter(terms(p['text'])) for p in self.passages]
        self.title_terms = [set(terms(p['title'])) for p in self.passages]
        self.df = Counter(t for count in self.counts for t in count)
        self.average = sum(sum(c.values()) for c in self.counts) / len(self.counts)
        self.vectors = None if vectors is None else np.asarray(vectors, dtype=np.float32)
        if self.vectors is not None and (self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.passages)
                                         or not np.isfinite(self.vectors).all()):
            raise ValueError('Embedding rows must match eligible passage order')

    def search(self, question, *, method='hybrid', vector=None, top_k=5):
        if method not in {'clean_lexical', 'dense', 'hybrid'} or not 1 <= top_k <= 5:
            raise ValueError('Unknown method or invalid top_k')
        qterms = set(terms(query_text(question)))
        options = set(terms(' '.join(sorted(o['text'] for o in question['options'])))) - qterms
        lex = []
        for i, (p, counts, title) in enumerate(zip(self.passages, self.counts, self.title_terms)):
            score = 0.
            for t in (qterms | options) & counts.keys():
                tf = counts[t]
                score += (3 if t in qterms else .5) * math.log(1 + (len(self.passages)-self.df[t]+.5)/(self.df[t]+.5)) * tf*2.2/(tf+1.2*(.25+.75*sum(counts.values())/self.average))
            score += .15 * len(qterms & title)
            if p['category'] == question['category']:
                score *= 1.1
            if score > 0:
                lex.append((i, score))
        lex.sort(key=lambda x: (-x[1], self.passages[x[0]]['id']))
        dense = []
        if method != 'clean_lexical':
            if self.vectors is None or vector is None:
                raise ValueError('Semantic retrieval needs document and query vectors')
            v = np.asarray(vector, dtype=np.float32)
            if v.ndim != 1 or v.shape[0] != self.vectors.shape[1] or not np.isfinite(v).all():
                raise ValueError('Invalid query vector')
            # Explicit accumulation avoids spurious Accelerate matmul floating-point
            # warnings observed on the target Mac; also validate the resulting cosines.
            scores = np.einsum('ij,j->i',self.vectors,v,dtype=np.float64,optimize=False)
            if not np.isfinite(scores).all() or (np.abs(scores)>1.0001).any():
                raise ValueError('Invalid cosine scores; expected normalized finite vectors')
            dense = sorted([(i, float(score)) for i, score in enumerate(scores) if score >= .30],
                           key=lambda x: (-x[1], self.passages[x[0]]['id']))
        if method == 'clean_lexical':
            ranked = lex
        elif method == 'dense':
            ranked = dense
        else:
            fusion = Counter()
            for ranking in [lex[:100], dense[:100]]:
                for rank, (i, _) in enumerate(ranking, 1):
                    fusion[i] += 1/(60+rank)
            ranked = sorted(fusion.items(), key=lambda x: (-x[1], self.passages[x[0]]['id']))
        return [{**self.passages[i], 'score': float(score)} for i, score in ranked[:top_k]]
