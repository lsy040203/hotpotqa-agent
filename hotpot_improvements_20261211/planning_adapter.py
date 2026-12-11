"""Optional official PlanningAlgorithm adapter; deployment remains separate."""
from algorithms.base import Guidance, PlanningAlgorithm
from .experience_retrieval import ExperienceIndex
from .short_guidance import ShortGuidance
from .evidence_state import DynamicState


class DynamicHotpot(PlanningAlgorithm):
    def prepare(self, corpus):
        # Official prepare receives the organizer's public expert library.
        self.index = ExperienceIndex(corpus, {r['task_id'] for r in corpus})
        self.corpus = corpus

    def reset(self, initial, corpus):
        if initial.domain != 'hotpotqa':
            raise ValueError('This algorithm only supports HotpotQA')
        if getattr(self,'corpus',None) is not corpus:
            self.prepare(corpus)
        self.runtime = DynamicState(initial.task_id,initial.goal)
        self.advisor = ShortGuidance(self.index)

    def get_guidance(self, state):
        if state.task_id != self.runtime.data['task_id'] or state.goal != self.runtime.data['question'] or state.domain != 'hotpotqa':
            raise ValueError('Reset with current task before obtaining guidance')
        self.runtime.sync(state.history)
        result = self.advisor.render(self.runtime)
        return Guidance(result['text'], tuple(result['retrieved_ids']))


def create_algorithm(config):
    if config.get('domain') != 'hotpotqa':
        raise ValueError('Expected HotpotQA domain')
    return DynamicHotpot()
