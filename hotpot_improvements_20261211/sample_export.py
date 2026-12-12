"""Runtime-only export and independent oracle-sidecar construction.

Oracle annotations never enter DynamicState, retrieval, features or guidance.
Unannotated candidates remain masked unless an independent review is supplied.
"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from .dynamic_features import VERSION as FEATURE_VERSION, extract
from .semantic_rules import VERSION as SEMANTIC_VERSION

VERSION = 'runtime-export-v3'
LABEL_VERSION = 'oracle-sidecar-policy-v1'
ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def validator(kind):
    from jsonschema import Draft202012Validator
    path = ROOT/f'experiments/hotpot_state_design_20261211/{kind}.schema.json'
    return Draft202012Validator(json.loads(path.read_text(encoding='utf-8')))


def export_state(runtime):
    from .offline_replay import check_invariants
    check_invariants(runtime)
    validator('state').validate(runtime.snapshot())
    available = [True]*40
    for i,key in ((35,'actions_remaining'),(36,'model_calls_remaining'),(37,'seconds_remaining')):
        available[i] = key in runtime.budget_known
    if not runtime.plan.supported:
        for i in (25,26,30): available[i] = False
    return dict(export_version=VERSION,feature_version=FEATURE_VERSION,semantic_version=SEMANTIC_VERSION,
        state=runtime.snapshot(),budget_known=sorted(runtime.budget_known),
        semantic_audit=deepcopy(runtime.semantic_audit),evidence_config=runtime.evidence_index.config(),
        candidates=[dict(doc_id=c['doc_id'],features=extract(runtime,c['doc_id']),
                         feature_available=list(available)) for c in runtime.unread])


def build_sidecars(exported, annotation, *, question_split, allowed_ids,
                   state_source='observed_rollout', reviews=None):
    if question_split not in ('train','internal_validation'):
        raise ValueError('Labels require an explicit frozen train/validation split')
    if state_source not in ('observed_rollout','counterfactual_replay','synthetic_fixture'):
        raise ValueError('Unknown sample source')
    if (exported.get('feature_version')!=FEATURE_VERSION or exported.get('export_version')!=VERSION
            or exported.get('semantic_version')!=SEMANTIC_VERSION):
        raise ValueError('Export version mismatch')
    s = exported['state']
    if s['task_id'] not in set(allowed_ids) or annotation.get('task_id')!=s['task_id']:
        raise ValueError('Task annotation/split mismatch')
    validator('state').validate(s)
    if not isinstance(annotation.get('answer'),str): raise ValueError('Missing oracle answer')
    titles = annotation.get('support_titles')
    if not isinstance(titles,list) or not titles or not all(isinstance(t,str) and t for t in titles):
        raise ValueError('Missing annotated support titles')
    title_key = lambda t: ' '.join(t.casefold().split())
    supports = {title_key(t) for t in titles}
    read_ids = {r['doc_id'] for r in s['reads']}
    candidates = {c['doc_id']:c for c in s['candidates'] if c['doc_id'] not in read_ids}
    if len(candidates)!=len(exported['candidates']) or {c['doc_id'] for c in exported['candidates']}!=set(candidates):
        raise ValueError('Exported group is not the full discovered unread candidate set')
    reviews = reviews or {}
    if set(reviews)-set(candidates): raise ValueError('Review refers to an unavailable candidate')
    rows = []
    for candidate in exported['candidates']:
        cid = candidate['doc_id']
        annotated = title_key(candidates[cid]['title']) in supports
        rank = dict(annotation_class='unread_support' if annotated else 'nonannotated',
            target=2 if annotated else None,mask=not annotated,
            confidence='annotated' if annotated else 'unknown',
            reason='Exact normalized annotated support title' if annotated else 'Not annotated; relevance unknown')
        if cid in reviews:
            review = reviews[cid]
            if review.get('target') not in (0,1) or not review.get('reason') or not review.get('source'):
                raise ValueError('Independent review needs target 0/1, reason and provenance')
            if annotated: raise ValueError('Independent candidate review cannot override annotated support')
            rank.update(annotation_class='verified_negative' if review['target']==0 else 'nonannotated',
                        target=review['target'],mask=False,confidence='verified' if review['target']==0 else 'weak',
                        reason=review['reason']+'; source='+review['source'])
        row = dict(schema_version='hotpot-supervision-v1',task_id=s['task_id'],state_id=s['state_id'],
            candidate_doc_id=cid,question_split=question_split,state_source=state_source,
            oracle=dict(gold_answer=annotation['answer'],support_titles=list(titles),
                        unread_annotated_support=annotated,annotated_sentence_coverage=None),
            rank=rank,relation_entailment='unknown',readiness_target='unknown',submission_target='unknown',
            sample_weight=1.0,annotation_source=LABEL_VERSION+'; annotation source='+annotation.get('source','unspecified'))
        validator('supervision').validate(row)
        rows.append(row)
    targets = {r['rank']['target'] for r in rows if not r['rank']['mask']}
    read_supports = {title_key(r['title']) for r in s['reads']} & supports
    if not rows: reason='empty_candidate_group'
    elif not any(t and t>0 for t in targets):
        reason='all_annotated_support_already_read' if supports<=read_supports else 'no_annotated_support_retrieved'
    elif len(targets)<2: reason='no_verified_comparison_label'
    else: reason='eligible'
    group = dict(task_id=s['task_id'],state_id=s['state_id'],label_version=LABEL_VERSION,
        candidate_count=len(rows),masked_count=sum(r['rank']['mask'] for r in rows),
        eligible=reason=='eligible',reason=reason,
        support_candidate_count=sum(r['rank']['annotation_class']=='unread_support' for r in rows))
    return rows,group


def assign_question_weights(groups,sidecars):
    from collections import Counter
    eligible = {(g['task_id'],g['state_id']) for g in groups if g['eligible']}
    counts = Counter(task for task,_ in eligible)
    result = deepcopy(sidecars)
    for row in result:
        key = (row['task_id'],row['state_id'])
        if key in eligible: row['sample_weight'] = 1/counts[row['task_id']]
    return result
