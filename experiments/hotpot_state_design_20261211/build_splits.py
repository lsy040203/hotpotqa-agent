"""Freeze question-level splits only. No fitting, inference, or file hashing.

Python 3.10+, standard library. Run from any directory; see README.md.
Runtime metadata was checked row-for-row against raw parquet with pyarrow 19.0.1.
The compatibility audit is evidence from that read, not a checksum guarantee.
"""
import argparse
from collections import Counter, defaultdict
import hashlib  # BLAKE2b ONLY to reconstruct the legacy question sampler.
import json
from pathlib import Path
import random
import re
import unicodedata

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DEFAULT_STARTER = WORKSPACE / 'official-source/wsdm2027-cup.github.io-main/starter-kit'
STRATA = [(kind, level) for kind in ('bridge', 'comparison')
          for level in ('easy', 'medium', 'hard')]


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fold(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold())
                   if not unicodedata.combining(c))


def question_key(text):
    # Lexical duplicate protection, not semantic paraphrase detection.
    return ' '.join(re.findall(r'[^\W_]+', fold(text), re.UNICODE))


def legacy_key(text):
    return ' '.join(fold(text).split())


def original_id(record):
    return record['task_id'].rsplit('/', 1)[-1]


def stratum(record):
    return record['task_id'].split('/')[2], record['level']


def allocate(total, counts):
    """Integer largest remainder, deterministic ties in STRATA order."""
    denominator = sum(counts.values())
    quotas = {s: total * counts[s] // denominator for s in STRATA}
    order = sorted(STRATA, key=lambda s: (-(total * counts[s] % denominator), STRATA.index(s)))
    for s in order[:total - sum(quotas.values())]:
        quotas[s] += 1
    return quotas


def legacy_training(train, eval_tasks):
    """Exact old selection algorithm, metadata only; does not import/train ranker.

    All raw rows passed Case.from_row's two-support test (raw_metadata_audit.json).
    BLAKE2b sets the *old sampling order*; no file digest/check is computed.
    """
    excluded_ids = {original_id(r) for r in eval_tasks}
    excluded_questions = {legacy_key(r['goal']) for r in eval_tasks}
    pool = []
    for r in train:
        if original_id(r) in excluded_ids or legacy_key(r['goal']) in excluded_questions:
            continue
        priority = int.from_bytes(hashlib.blake2b(original_id(r).encode(), digest_size=8).digest(), 'big')
        if priority / 2**64 <= 12000 * 1.12 / 90447:
            pool.append((priority, r))
    selected, seen = [], set()
    for _, r in sorted(pool, key=lambda x: x[0]):
        key = legacy_key(r['goal'])
        if key not in seen:
            selected.append(r)
            seen.add(key)
        if len(selected) == 12000:
            break
    assert len(selected) == 12000, 'Cannot reconstruct old exposure: stop, do not silently ignore it'
    return selected


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def build(starter, seed=20261211):
    resource = starter / 'resources/hotpotqa'
    audit = json.loads((HERE / 'raw_metadata_audit.json').read_text(encoding='utf-8'))
    assert audit['mismatched_metadata_rows'] == 0 and not audit['bad_support_ids']
    for shard in audit['shards']:
        assert (resource / 'raw' / shard['name']).stat().st_size == shard['bytes']
    records = read_jsonl(resource / 'tasks.jsonl')
    train = [r for r in records if r['split'] == 'train']
    dev = [r for r in records if r['split'] == 'dev']
    assert len(train) == audit['raw_train_count'] == 90447 and len(dev) == 7405
    experience = read_jsonl(starter / 'data/hotpotqa/trajectories.jsonl')
    public_dev = read_jsonl(starter / 'data/hotpotqa/tasks.jsonl')
    old_eval = json.loads((HERE / 'legacy_eval10.json').read_text(encoding='utf-8'))['tasks']
    old_training = legacy_training(train, old_eval)
    old_ids = {original_id(r) for r in old_training}
    old_questions = {question_key(r['goal']) for r in old_training}
    dev_ids = {original_id(r) for r in dev}
    dev_questions = {question_key(r['goal']) for r in dev}
    exp_ids = {original_id(r) for r in experience}
    exp_questions = {question_key(r['goal']) for r in experience}
    id_counts = Counter(original_id(r) for r in train)
    question_counts = Counter(question_key(r['goal']) for r in train)
    excluded, eligible = [], []
    for index, r in enumerate(train):
        rid, key = original_id(r), question_key(r['goal'])
        reasons = []
        for condition, reason in (
            (rid in dev_ids, 'dev_id'), (key in dev_questions, 'dev_question'),
            (rid in exp_ids, 'public_experience_id'), (key in exp_questions, 'public_experience_question'),
            (id_counts[rid] > 1, 'duplicate_train_id_all_copies'),
            (question_counts[key] > 1, 'duplicate_train_question_all_copies'),
            (not key, 'empty_question')):
            if condition:
                reasons.append(reason)
        if reasons:
            excluded.append({'original_id': rid, 'task_id': r['task_id'], 'reasons': reasons})
        else:
            eligible.append((index, r))
    counts = Counter(stratum(r) for _, r in eligible)
    train_quota, val_quota = allocate(12000, counts), allocate(3000, counts)
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for item in eligible:
        buckets[stratum(item[1])].append(item)
    selected_train, selected_val, unused = [], [], []
    for s in STRATA:
        pool = sorted(buckets[s], key=lambda x: original_id(x[1]))
        rng.shuffle(pool)
        safe_val = [x for x in pool if original_id(x[1]) not in old_ids
                    and question_key(x[1]['goal']) not in old_questions]
        assert len(safe_val) >= val_quota[s]
        val = safe_val[:val_quota[s]]
        val_ids = {original_id(r) for _, r in val}
        rest = [x for x in pool if original_id(x[1]) not in val_ids]
        assert len(rest) >= train_quota[s]
        selected_val.extend(val)
        selected_train.extend(rest[:train_quota[s]])
        unused.extend(rest[train_quota[s]:])

    def public_record(item, split):
        index, r = item
        first = index < 45224
        return {'task_id': r['task_id'], 'original_id': original_id(r), 'question': r['goal'],
                'type': stratum(r)[0], 'level': r['level'], 'source_split': 'train',
                'experiment_split': split,
                'source_shard': 'train-00000-of-00002.parquet' if first else 'train-00001-of-00002.parquet',
                'source_row': index if first else index - 45224}

    train_out = [public_record(x, 'train') for x in sorted(selected_train)]
    val_out = [public_record(x, 'internal_validation') for x in sorted(selected_val)]
    assert len(train_out) == 12000 and len(val_out) == 3000
    all_ids = {r['original_id'] for r in train_out + val_out}
    assert len(all_ids) == 15000 and not all_ids & (dev_ids | exp_ids)
    assert not {r['original_id'] for r in val_out} & old_ids
    all_questions = {question_key(r['question']) for r in train_out + val_out}
    assert len(all_questions) == 15000
    assert not all_questions & (dev_questions | exp_questions)
    assert not {question_key(r['question']) for r in val_out} & old_questions
    dev_pairs = {(r['task_id'], r['goal']) for r in dev}
    assert all((r['task_id'], r['goal']) in dev_pairs for r in public_dev + old_eval)
    stats = {
        'version': 'hotpot-state-split-v1', 'seed': seed,
        'source': 'hotpotqa/hotpot_qa', 'revision': '1908d6afbbead072334abe2965f91bd2709910ab',
        'reader': 'official runtime metadata; raw row-order equality audited remotely with pyarrow 19.0.1',
        'source_train': len(train), 'source_dev_excluded': len(dev),
        'public_experience_records_excluded': len(experience), 'public_dev_reserved': len(public_dev),
        'excluded_train_rows': len(excluded), 'eligible': len(eligible),
        'train': len(train_out), 'internal_validation': len(val_out), 'unused': len(unused),
        'exclusion_reasons_nonexclusive': dict(sorted(Counter(reason for x in excluded for reason in x['reasons']).items())),
        'legacy_training_reconstructed': len(old_training),
        'legacy_training_overlap_new_train': len({r['original_id'] for r in train_out} & old_ids),
        'legacy_training_overlap_validation': 0,
        'question_normalization': 'NFKD, casefold, drop combining marks, Unicode alphanumeric runs excluding underscore, join spaces',
        'strata': [{'type': s[0], 'level': s[1],
                    'raw': sum(stratum(r) == s for r in train), 'eligible': counts[s],
                    'train': train_quota[s], 'internal_validation': val_quota[s]} for s in STRATA],
        'limits': ['lexical overlap checks only; semantic paraphrases not resolved',
                   'legacy exposure reconstructed from historical code/metadata, not verified against a saved ID list',
                   'raw audit describes observed data; size checks do not prove byte identity',
                   'original train difficulty proportions differ from hard-only official dev',
                   'shared documents across question splits are allowed by corpus protocol; not document-disjoint']}
    return {'train': train_out, 'internal_validation': val_out,
            'unused_ids': [{'original_id': original_id(r), 'task_id': r['task_id']} for _, r in sorted(unused)],
            'excluded': excluded,
            'legacy_training_ids': [{'original_id': original_id(r)} for r in old_training],
            'public_dev50_reserved': [{'task_id': r['task_id'], 'question': r['goal'], 'usage': 'development_only'} for r in public_dev],
            'stats': stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starter', type=Path, default=DEFAULT_STARTER)
    parser.add_argument('--output', type=Path, default=HERE / 'splits')
    parser.add_argument('--seed', type=int, default=20261211)
    args = parser.parse_args()
    result = build(args.starter.resolve(), args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        if name != 'stats':
            write_jsonl(args.output / f'{name}.jsonl', rows)
    for name in ('train', 'internal_validation'):
        (args.output / f'{name}_ids.txt').write_text(''.join(r['original_id'] + '\n' for r in result[name]), encoding='utf-8')
    write_json(args.output / 'stats.json', result['stats'])
    print(json.dumps(result['stats'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
