"""Load prepared public experience; retain existing retrieval/guidance behavior."""
import json
from pathlib import Path
import pickle

import numpy as np
from algorithms.base import PlanningAlgorithm
from algorithms.baselines.bm25 import BM25, validate_corpus
from algorithms.baselines.dense_static import BGEEncoder
from algorithms.baselines.hotpot_v2.adaptive_trajectory import AdaptiveTrajectory, Reference


class PreparedExperience(PlanningAlgorithm):
    def __init__(self, domain, options):
        if domain != 'hotpotqa':
            raise ValueError('This prepared library is HotpotQA only')
        self.options = options
        self.root = Path(options.get('experience_path', '/cache/hotpotqa_public_20261211'))
        self.mode = options.get('mode', 'adaptive')
        if self.mode not in ('adaptive', 'bm25'):
            raise ValueError('mode must be adaptive or bm25')
        self.inner = None
        self.corpus = None

    def prepare(self, corpus):
        validate_corpus(corpus)
        cached = [json.loads(s) for s in (self.root / 'normalized_corpus.jsonl').read_text().splitlines() if s.strip()]
        expected = {r['task_id']: r for r in cached}
        if len(cached) != len(expected) or len(corpus) != len(cached):
            raise ValueError('Experience cache does not match the public corpus')
        for row in corpus:
            ref = expected.get(row['task_id'])
            if ref is None or any(row[field] != ref[field] for field in ('goal', 'actions', 'observations')):
                raise ValueError('Experience cache content differs from the supplied public corpus')
        order = json.loads((self.root / 'index_order.json').read_text())
        if self.mode == 'bm25':
            # Baseline indices refer to original corpus positions, not sorted IDs.
            if [r['task_id'] for r in corpus] != order['official_bm25']:
                raise ValueError('Official BM25 cache corpus order differs')
            self.inner = BM25(top_k=self.options.get('top_k', 1),
                              max_guidance_chars=self.options.get('max_guidance_chars', 8000))
            with (self.root / 'official_bm25.pkl').open('rb') as stream:
                self.inner.index = pickle.load(stream)
        else:
            options = {'dense': True, 'threads': 4, 'model_path': '/models/bge',
                       'examples': 1, 'max_guidance_chars': 1100, 'evidence_hints': False,
                       **self.options}
            self.inner = AdaptiveTrajectory('hotpotqa', options)
            with (self.root / 'adaptive_bm25.pkl').open('rb') as stream:
                self.inner.index = pickle.load(stream)
            routes = json.loads((self.root / 'adaptive_routes.json').read_text())
            self.inner.rows = [Reference(r['task_id'], r['kind'], tuple(r['steps']),
                              tuple(frozenset(words) for words in r['before'])) for r in routes]
            if [r.task_id for r in self.inner.rows] != order['adaptive']:
                raise ValueError('Adaptive row order mismatch')
            self.inner.vectors = np.load(self.root / 'adaptive_vectors.npy', allow_pickle=False)
            if self.inner.vectors.shape != (len(corpus), 384):
                raise ValueError('Dense cache dimension mismatch')
            if self.inner.use_dense:
                self.inner.encoder = BGEEncoder(model_path=options['model_path'],
                                               threads=self.inner.threads, batch_size=24)
        self.inner.corpus = corpus
        self.corpus = corpus

    def reset(self, initial, corpus):
        if self.corpus is not corpus:
            self.prepare(corpus)
        self.inner.reset(initial, corpus)

    def get_guidance(self, state):
        if self.inner is None:
            raise ValueError('Prepare the public experience library first')
        return self.inner.get_guidance(state)


def create_algorithm(config):
    return PreparedExperience(config['domain'], config.get('options', {}))
