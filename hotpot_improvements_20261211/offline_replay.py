"""Replay existing public trajectories without model calls, training or gold access."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

from .experience_retrieval import ExperienceIndex
from .dynamic_features import extract
from .short_guidance import ShortGuidance
from .evidence_state import ACK, ACTION, DynamicState

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'official-source/wsdm2027-cup.github.io-main/starter-kit/data/hotpotqa/trajectories.jsonl'


def normalize_step(row):
    # Explicit projection: evaluator score/success/answers are never passed through.
    result = dict(action=row['action'],observation=row['observation'])
    if 'valid' in row:
        if type(row['valid']) is not bool:
            raise ValueError('Non-Boolean historical validity')
        result['valid'] = row['valid']
        return result, False
    match = ACTION.fullmatch(row['action'].strip())
    valid = bool(match and match[2].strip())
    if valid:
        if match[1] == 'finish':
            valid = row['observation'] == ACK
        else:
            try:
                payload = json.loads(row['observation'])
                valid = isinstance(payload,list if match[1]=='search' else dict)
            except (ValueError,TypeError):
                valid = False
    result['valid'] = valid
    return result, True


def check_invariants(runtime):
    s = runtime.data
    seen, reads = set(), {}
    events = {e['event_id']:e for e in s['events']}
    assert len(events)==len(s['events'])
    assert [e['index'] for e in s['events']]==list(range(1,s['event_cursor']+1))
    for e in s['events']:
        if e['operation']=='search' and e['outcome']=='ok':
            seen.update(e['result_doc_ids'])
        elif e['operation']=='read' and e['outcome']=='ok':
            assert e['argument'] in seen, 'Illegal historical read accepted'
            reads.setdefault(e['argument'],e['event_id'])
    assert seen=={c['doc_id'] for c in s['candidates']}
    assert len(seen)==len(s['candidates'])
    assert len(s['reads'])==len(reads)
    by_read={r['doc_id']:r for r in s['reads']}
    for r in s['reads']:
        assert reads[r['doc_id']]==r['event_id']
    for c in s['candidates']:
        assert set(c)=={'doc_id','title','snippet','first_search_event','last_search_event','best_rank','last_rank','search_count'}
        for key in ('first_search_event','last_search_event'):
            e=events[c[key]]
            assert e['operation']=='search' and c['doc_id'] in e['result_doc_ids']
    relation_ids={r['relation_id'] for r in s['relations']}
    assert len(relation_ids)==len(s['relations'])
    for entry in s['entities']+s['relations']:
        if entry['status']=='observed': assert entry['sources']
        for span in entry['sources']:
            r=by_read[span['doc_id']]
            assert span['event_id']==r['event_id']
            assert 0<=span['start']<span['end']<=len(r['text'])
            assert r['text'][span['start']:span['end']]==span['quote']
    for req in s['requirements']:
        assert set(req['evidence_ids'])<=relation_ids
    assert set(s['answer_candidate']['evidence_ids'])<=relation_ids
    if s['submission']=='submitted':
        assert any(e['operation']=='finish' and e['outcome']=='ok' for e in s['events'])
    if s['readiness']=='candidate_ready':
        assert s['answer_candidate']['evidence_ids'] and all(r['status']=='supported' for r in s['requirements'])
    assert set(runtime.evidence_index.reads)==set(by_read)
    for chunk in runtime.evidence_index.chunks:
        r=by_read[chunk.doc_id]
        assert chunk.event_id==r['event_id'] and r['text'][chunk.start:chunk.end]==chunk.quote
        assert 0<=chunk.start<chunk.end<=len(r['text'])


def run(path,output,limit=None):
    from jsonschema import Draft202012Validator
    start=time.perf_counter()
    rows=[]
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            source=json.loads(line)
            # Do not retain or use any extra labels if a caller supplies them.
            rows.append({k:source[k] for k in ('task_id','goal','initial_observation','steps')})
    # Freeze the public experience index once; current replay task is always excluded.
    allowed={r['task_id'] for r in rows}
    index=ExperienceIndex(rows,allowed)
    schema=json.loads((ROOT/'experiments/hotpot_state_design_20261211/state.schema.json').read_text())
    validator=Draft202012Validator(schema)
    counts=Counter(); failures=[]; examples=[]
    feature_nonzero=[0]*40
    for task_no,row in enumerate(rows[:limit] if limit else rows,1):
        runtime=DynamicState(row['task_id'],row['goal'])
        advisor=ShortGuidance(index)
        history=[]
        try:
            advisor.render(runtime)
            for step_no,step in enumerate(row['steps'],1):
                normalized,inferred=normalize_step(step)
                counts['inferred_validity_steps']+=inferred
                history.append(normalized)
                runtime.sync(history)
                check_invariants(runtime)
                result=advisor.render(runtime)
                if result['next_action'] and result['next_action'].startswith('read['):
                    assert result['next_action'][5:-1] in {c['doc_id'] for c in runtime.unread}
                assert len(result['text'])<=advisor.max_chars
                for ref in result['retrieved_ids']:
                    assert ref!=row['task_id'] and ref in allowed
                before=runtime.snapshot(); refresh_count=len(advisor.refresh.audit)
                runtime.sync(history)
                assert advisor.render(runtime)==result
                assert runtime.snapshot()==before and len(advisor.refresh.audit)==refresh_count
                vectors=[extract(runtime,c['doc_id']) for c in runtime.unread]
                counts['feature_vectors']+=len(vectors)
                for vector in vectors:
                    for i,value in enumerate(vector): feature_nonzero[i]+=bool(value)
                assert all(len(v)==40 and all(0<=x<=1 for x in v) for v in vectors)
                counts['steps']+=1
                counts['unaccepted_records']+=runtime.data['events'][-1]['outcome']=='error'
                counts.update(runtime.diagnostics[-1]['flags'])
            validator.validate(runtime.snapshot())
            counts['trajectories']+=1
            counts['acknowledged_submissions']+=runtime.data['submission']=='submitted'
            counts['read_documents']+=len(runtime.data['reads'])
            counts['surface_entities']+=len(runtime.data['entities'])
            counts['observed_or_conflicted_relations']+=len(runtime.data['relations'])
            counts['refreshes']+=len(advisor.refresh.audit)
            counts['tasks_without_reads']+=not bool(runtime.data['reads'])
            counts['candidate_ready_tasks']+=runtime.data['readiness']=='candidate_ready'
            counts['supported_question_templates']+=runtime.plan.supported
            counts['semantic_slots']+=len(runtime.data['requirements'])
            counts['supported_semantic_slots']+=sum(r['status']=='supported' for r in runtime.data['requirements'])
            counts['semantic_relations']+=sum(r['predicate']!='mentions' for r in runtime.data['relations'])
            counts['evidence_chunks']+=len(runtime.evidence_index.chunks)
            if len(examples)<3:
                examples.append(dict(task_id=row['task_id'],steps=len(history),read_count=len(runtime.data['reads']),
                    submission=runtime.data['submission'],readiness=runtime.data['readiness']))
        except Exception as exc:
            failures.append(dict(task_id=row['task_id'],step=len(history),error=type(exc).__name__+': '+str(exc)))
        if task_no%100==0:
            print(json.dumps(dict(completed=task_no,failures=len(failures))),flush=True)
    from .dynamic_features import VERSION as feature_version
    from .semantic_rules import VERSION as semantic_version
    from .experience_retrieval import VERSION as retrieval_version
    report=dict(status='passed' if not failures and not counts['unaccepted_records'] else 'needs_review',
        feature_version=feature_version,semantic_version=semantic_version,retrieval_version=retrieval_version,
        feature_nonzero_counts=feature_nonzero,
        input_scope='existing public expert trajectories; development replay, not blind validation',
        input_path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        counts=dict(counts),failures=failures,examples=examples,
        seconds=round(time.perf_counter()-start,3),
        checks=['Every prefix has legal discovered/read IDs and source spans',
                'All unread candidate vectors have 40 bounded features',
                'Incremental sync and guidance calls are idempotent',
                'Recommendations use only current-task unread IDs',
                'Historical references exclude the current task',
                'Final states pass design JSON Schema',
                'Only acknowledged valid finish records mark submission'],
        limitations=['Historical traces omit validity: inferred from action/response shape, not original runtime confirmation',
                     'No labels, accuracy, EM, model calls, rollout, training or server deployment',
                     'Public examples are not assumed successful; submission is not correctness',
                     'Historical future operations supply reference workflow advice only; no future current-task observations enter state',
                     'Call/time budgets unavailable: conservative zero features, not measured remaining budgets',
                     'Text-only assistant finish is not exposed in these trajectories; covered by explicit callback tests',
                     'Explicit semantic templates only; coverage and accuracy require independent train audit',
                     'Feature nonzero counts do not establish semantic correctness or informativeness',
                     'Dual lexical views with RRF; no dense model or neural controller'])
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectories',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'reports/public_1000_replay_v3_20261212.json')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    result=run(args.trajectories,args.output,args.limit)
    raise SystemExit(result['status']!='passed')
