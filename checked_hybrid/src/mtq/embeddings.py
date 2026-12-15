"""Local embeddings with a subprocess wall-clock timeout and strict numeric validation."""

import json
import subprocess
import sys

import numpy as np
import requests


class EmbeddingClient:
    def __init__(self, model='nomic-embed-text', base_url='http://127.0.0.1:11434'):
        self.model, self.base_url = model, base_url.rstrip('/')

    def validate_identity(self,expected_digest):
        response=requests.get(self.base_url+'/api/tags',timeout=5)
        response.raise_for_status()
        identity=next((m for m in response.json()['models'] if m['name'] in {self.model,self.model+':latest'}),None)
        if identity is None or identity['digest']!=expected_digest:
            raise ValueError('Installed embedding model does not match cached document vectors')
        return identity

    def embed(self, texts, *, timeout=30):
        if timeout <= 0 or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Positive timeout and nonempty text inputs required')
        request = {'model': self.model, 'base_url': self.base_url, 'input': texts}
        try:
            process = subprocess.run([sys.executable, '-m', 'mtq.embedding_worker'],
                                     input=json.dumps(request), text=True, capture_output=True,
                                     timeout=timeout, check=True)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError('Local embedding deadline exceeded') from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError('Local embedding request failed: ' + error.stderr.strip()) from error
        matrix = np.asarray(json.loads(process.stdout)['embeddings'], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts) or not np.isfinite(matrix).all():
            raise ValueError('Invalid embedding shape or nonfinite values')
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if (norms <= 0).any():
            raise ValueError('Zero-length embedding')
        return matrix / norms
