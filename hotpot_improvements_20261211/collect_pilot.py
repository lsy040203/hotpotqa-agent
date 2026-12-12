"""Small CPU policy sampling through the unchanged official environment.

No LLM, no forced finish, no EM evaluation. Runtime exports are completed first;
oracle annotations are read only in a separate labeling pass afterward.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from .prepare_pilot import SPLITS, read_jsonl
from .sample_export import export_state, build_sidecars, assign_question_weights, VERSION as EXPORT_VERSION
from .evidence_state import DynamicState
from .experience_retrieval import ExperienceIndex
from .short_guidance import ShortGuidance
from .dynamic_features import VERSION as FEATURE_VERSION
from .semantic_rules import VERSION as SEMANTIC_VERSION

ROOT=Path(__file__).resolve().parents[1]
STARTER=ROOT/'official-source/wsdm2027-cup.github.io-main/starter-kit'


def run(pilot_path,output,starter=STARTER,max_actions=4):
    if type(max_actions) is not int or not 1<=max_actions<=8:
        raise ValueError('Small sampler allows 1..8 actions per task, below official 50-attempt budget')
    pilot=json.loads(pilot_path.read_text(encoding='utf-8'))
    train={r['task_id']:r for r in read_jsonl(SPLITS/'train.jsonl')}
    validation={r['task_id'] for r in read_jsonl(SPLITS/'internal_validation.jsonl')}
    if len(pilot['questions'])!=pilot['count'] or len({r['task_id'] for r in pilot['questions']})!=pilot['count']:
        raise ValueError('Pilot manifest size/identity mismatch')
    for row in pilot['questions']:
        if row['task_id'] in validation or train.get(row['task_id'])!=row:
            raise ValueError('Pilot is not an exact subset of frozen train')
    selected={}
    for row in pilot['questions']:
        selected.setdefault((row['type'],row['level']),row)
    questions=[selected[key] for key in sorted(selected)]
    if len(questions)>6: raise ValueError('Only six predefined strata are supported')
    resources=starter/'resources/hotpotqa'
    corpus=read_jsonl(starter/'data/hotpotqa/trajectories.jsonl')
    public_ids={r['task_id'] for r in corpus}
    if set(train)&public_ids: raise ValueError('Train/public experience overlap')
    index=ExperienceIndex(corpus,public_ids)
    sys.path.insert(0,str(starter))
    try:
        from environments.hotpotqa import Adapter
        output.mkdir(parents=True,exist_ok=False)
        exports=[]
        task_summaries=[]
        all_start=time.perf_counter()
        for number,question in enumerate(questions,1):
            tid=question['task_id']
            adapter=Adapter(resources,tid,max_actions=50)
            runtime=DynamicState(tid,question['question'])
            advisor=ShortGuidance(index)
            start=time.perf_counter()
            reason='small_sample_action_cap'
            try:
                adapter.reset()
                if adapter.goal!=question['question']: raise ValueError('Official/frozen question mismatch')
                exports.append(export_state(runtime))
                for _ in range(max_actions):
                    if time.perf_counter()-start>=300:
                        reason='sample_wall_time_cap'; break
                    result=advisor.render(runtime)
                    action=result['next_action']
                    if not action:
                        reason='no_untried_advisory_action'; break
                    if action.startswith('finish['):
                        reason='candidate_ready_no_submission_in_sampler'; break
                    adapter.step(action)
                    # PlanningInput removes the task oracle; runtime projects only observed fields.
                    runtime.sync(adapter.planning_input().history)
                    exports.append(export_state(runtime))
                task_summaries.append(dict(task_id=tid,type=question['type'],level=question['level'],
                    driver='cpu_guidance_policy',model_calls=0,actions=len(runtime.records),
                    read_count=len(runtime.data['reads']),readiness=runtime.data['readiness'],
                    semantic_audit=runtime.semantic_audit,stop_reason=reason,
                    seconds=round(time.perf_counter()-start,3)))
                print(json.dumps(dict(completed=number,total=len(questions),actions=len(runtime.records),
                                      read_count=len(runtime.data['reads']),stop_reason=reason)),flush=True)
            finally:
                adapter.close()
        # Persist runtime-only snapshots before opening oracle annotations for labels.
        with (output/'runtime_states.jsonl').open('w',encoding='utf-8') as stream:
            for row in exports: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        annotations={}
        selected_ids={r['task_id'] for r in questions}
        with (resources/'tasks.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['task_id'] in selected_ids:
                    if row['split']!='train': raise ValueError('Oracle annotation is outside train')
                    annotations[row['task_id']]=dict(task_id=row['task_id'],answer=row['answer'],
                        support_titles=list(dict.fromkeys(row['supporting_facts']['title'])),
                        source='official runtime train metadata; raw metadata audit documented separately')
        if set(annotations)!=selected_ids: raise ValueError('Missing selected train annotations')
        labels,groups=[],[]
        for exported in exports:
            rows,group=build_sidecars(exported,annotations[exported['state']['task_id']],
                question_split='train',allowed_ids=set(train),state_source='observed_rollout')
            labels.extend(rows); groups.append(group)
        labels=assign_question_weights(groups,labels)
        for filename,rows in [('supervision_sidecars.jsonl',labels),('ranking_groups.jsonl',groups)]:
            with (output/filename).open('w',encoding='utf-8') as stream:
                for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        unknown=sum(r['status']=='unknown' for e in exports for r in e['state']['requirements'])
        slots=sum(len(e['state']['requirements']) for e in exports)
        report=dict(status='structural_pilot_only',training_ready=False,
            driver='cpu_guidance_policy; actual official search/read, no LLM rollout or EM',
            export_version=EXPORT_VERSION,feature_version=FEATURE_VERSION,semantic_version=SEMANTIC_VERSION,
            pilot_seed=pilot['seed'],frozen_pilot_size=pilot['count'],sampled_questions=len(questions),
            runtime_states=len(exports),candidate_rows=len(labels),
            group_reasons=dict(Counter(g['reason'] for g in groups)),
            label_counts=dict(Counter(str(r['rank']['target']) for r in labels)),
            unknown_slot_fraction=unknown/max(1,slots),
            actions=sum(t['actions'] for t in task_summaries),model_calls=0,
            tasks=task_summaries,seconds=round(time.perf_counter()-all_start,3),
            limits=['At most one question per frozen stratum; no generalization claim',
                    'Policy-driven bounded sampling, not successful complete episodes',
                    'No automatically fabricated verified negative or readiness labels',
                    'Call/time budgets stay explicitly unavailable in runtime export',
                    'Batch training remains blocked until semantic and independent label review'])
        (output/'quality_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='tasks'},ensure_ascii=False,indent=2))
        return report
    finally:
        sys.path.remove(str(starter))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,default=Path(__file__).parent/'local_samples/pilot_2000.local.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--starter',type=Path,default=STARTER)
    parser.add_argument('--max-actions',type=int,default=4)
    args=parser.parse_args()
    run(args.pilot,args.output,args.starter.resolve(),args.max_actions)
