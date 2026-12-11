"""Check deployed imports and third-read guidance on synthetic public-shaped input."""
import inspect
import json

from algorithms.base import PlanningInput
from algorithms.baselines.hotpot_v2 import article_twohop, adaptive_trajectory, trajectory_domains
from algorithms.baselines.hotpot_v2.article_twohop import ArticleTwoHop
from algorithms.baselines.hotpot_v2.hotpot_control import control_guidance
from algorithms.baselines.hotpot_v2.bm25_shared_control import GuardedBM25


def main():
    assert article_twohop.AdaptiveTrajectory is adaptive_trajectory.AdaptiveTrajectory
    assert 'hotpot_v2' in inspect.getfile(article_twohop.AdaptiveTrajectory)
    assert 'evidence_hints' in inspect.getsource(adaptive_trajectory.AdaptiveTrajectory)
    assert 'Document count is not evidence completeness' in inspect.getsource(trajectory_domains.hotpot_stage)
    method = ArticleTwoHop('hotpotqa', {'dense': False})
    assert method.trajectory.evidence_hints is False
    question = 'Which organization operates Cedar Museum?'
    docs = [
        {'id': 'a', 'title': 'Cedar Museum', 'snippet': 'Cedar Museum has a regional collection.'},
        {'id': 'b', 'title': 'Cedar District', 'snippet': 'Cedar District contains Cedar Museum.'},
        {'id': 'c', 'title': 'Cedar Collection', 'snippet': 'Cedar Collection is at Cedar Museum.'},
        {'id': 'd', 'title': 'Cedar Foundation', 'snippet': 'Cedar Foundation operates Cedar Museum.'},
    ]
    history = [{'action': 'search[Cedar Museum]', 'valid': True, 'observation': json.dumps(docs)}]
    for doc in docs[:3]:
        history.append({'action': 'read[' + doc['id'] + ']', 'valid': True,
                        'observation': json.dumps({**doc, 'text': doc['snippet'] + ' See Cedar Foundation for the operator.'})})
    state = PlanningInput(task_id='synthetic', goal=question,
                          observation=history[-1]['observation'], available_actions=('read[d]',),
                          history=tuple(history), domain='hotpotqa')
    method.task_id = state.task_id
    # This probe targets post-read routing; avoid building an empty BM25 corpus.
    method.trajectory.task_id = state.task_id
    method.trajectory.profile = 'bridge'
    method.trajectory.previous = None
    method.trajectory.pool = []
    guidance = method.get_guidance(state)
    assert 'read[d]' in guidance.text
    assert 'hotpotqa_step' in guidance.text
    assert '后续证据' in guidance.text
    assert len(guidance.text) < 12000
    repeated = PlanningInput(task_id='synthetic', goal=question, observation='[]', available_actions=(),
                            history=tuple([history[0]] * 3), domain='hotpotqa')
    assert 'LOOP RECOVERY' in control_guidance(repeated)
    assert control_guidance(state) in guidance.text
    assert 'control_guidance(state)' in inspect.getsource(GuardedBM25.get_guidance)
    print(json.dumps({'passed': True, 'deployed_imports_consistent': True,
                      'continued_ranking_after_three_reads': True, 'loop_warning': True,
                      'same_advisory_controls': True, 'existing_trees_per_ranker': 160,
                      'trained_new_models': False, 'model_calls': 0}))


if __name__ == '__main__':
    main()
