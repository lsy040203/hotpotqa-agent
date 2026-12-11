"""Diagnostic BM25 with the same advisory controls as article_twohop v2."""
from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.baselines.bm25 import create_algorithm as original_bm25
from algorithms.baselines.hotpot_v2.hotpot_control import control_guidance


class GuardedBM25(PlanningAlgorithm):
    def __init__(self, config):
        if config['domain'] != 'hotpotqa':
            raise ValueError('This diagnostic wrapper supports HotpotQA only')
        self.baseline = original_bm25(config)

    def prepare(self, corpus):
        self.baseline.prepare(corpus)

    def reset(self, initial, corpus):
        self.baseline.reset(initial, corpus)

    def get_guidance(self, state):
        original = self.baseline.get_guidance(state)
        return Guidance(control_guidance(state) + '\n' + original.text,
                        original.retrieved_ids)


def create_algorithm(config):
    return GuardedBM25(config)
