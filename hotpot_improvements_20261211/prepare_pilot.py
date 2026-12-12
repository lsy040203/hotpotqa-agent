"""Freeze a stratified pilot within the existing train manifest; no rollout."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT/'experiments/hotpot_state_design_20261211/splits'


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def freeze(rows,validation,public_ids,count=2000,seed=20261211):
    if type(count) is not int or not 1<=count<=len(rows): raise ValueError('Pilot count outside train')
    ids=[r['task_id'] for r in rows]
    original_ids=[r['original_id'] for r in rows]
    if len(ids)!=len(set(ids)) or len(original_ids)!=len(set(original_ids)):
        raise ValueError('Duplicate train IDs')
    if set(original_ids) & ({r['original_id'] for r in validation}|set(public_ids)):
        raise ValueError('Frozen train overlaps validation/public experience')
    if any(r['source_split']!='train' or r['experiment_split']!='train' for r in rows):
        raise ValueError('Pilot source must be frozen train')
    forbidden={'answer','gold_answer','supporting_facts','support_titles','context'}
    if any(set(r)&forbidden for r in rows): raise ValueError('Question manifest contains oracle fields')
    strata=defaultdict(list)
    for row in rows: strata[(row['type'],row['level'])].append(row)
    exact={key:len(group)*count/len(rows) for key,group in strata.items()}
    quota={key:int(n) for key,n in exact.items()}
    for key in sorted(strata,key=lambda key:(-(exact[key]-quota[key]),key))[:count-sum(quota.values())]:
        quota[key]+=1
    rng=random.Random(seed)
    selected=[]
    for key in sorted(strata):
        group=sorted(strata[key],key=lambda r:r['original_id'])
        rng.shuffle(group)
        selected.extend(group[:quota[key]])
    return dict(version='frozen-train-pilot-v1',seed=seed,count=count,source_train_count=len(rows),
                strata={f'{kind}/{level}':quota[(kind,level)] for kind,level in sorted(quota)},questions=selected)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261211)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'local_samples/pilot_2000.local.json')
    args=parser.parse_args()
    excluded=read_jsonl(SPLITS/'excluded.jsonl')
    # Every excluded ID is forbidden, regardless of the exclusion reason.
    public_ids={r['original_id'] for r in excluded if 'original_id' in r}
    result=freeze(read_jsonl(SPLITS/'train.jsonl'),read_jsonl(SPLITS/'internal_validation.jsonl'),public_ids,args.count,args.seed)
    content=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output.exists() and args.output.read_text(encoding='utf-8')!=content:
        raise RuntimeError('Existing pilot differs; use a new versioned output')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(content,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='questions'},ensure_ascii=False,indent=2))
