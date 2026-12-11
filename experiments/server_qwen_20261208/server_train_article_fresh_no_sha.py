"""Retrain the article's two LambdaRank rankers from HotpotQA train shards.

No API calls and no SHA-256 file-integrity checks. Model artifacts are first
written to an isolated revision directory; deployment is a separate step.
"""
import hashlib
import importlib.metadata
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from server_runtime import BASE

sys.path.insert(0, str(BASE / 'article_sources'))
from public_hotpot_reranker import Case, fit, fold  # noqa: E402

SIZE = 12000
THREADS = 1
OUT = BASE / 'revisions/article_ranker_fresh_20261211'


def question_key(text):
    return ' '.join(fold(text).split())


def main():
    raw = BASE.parent / 'agentic-search/resources/hotpotqa/raw'
    files = [raw / 'train-00000-of-00002.parquet', raw / 'train-00001-of-00002.parquet']
    if not all(path.is_file() for path in files):
        raise FileNotFoundError('The two public HotpotQA training parquet shards are required')
    manifest = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8-sig'))
    eval_questions = {question_key(t['goal']) for t in manifest['datasets']['hotpotqa']['tasks']}
    eval_ids = {t['task_id'].rsplit('/', 1)[-1] for t in manifest['datasets']['hotpotqa']['tasks']}
    cases, counts = [], Counter()
    for path in files:
        for block in pq.ParquetFile(path).iter_batches(batch_size=768,
                columns=['id', 'question', 'type', 'level', 'supporting_facts', 'context']):
            for row in block.to_pylist():
                counts['train_rows_seen'] += 1
                query = question_key(row['question'])
                if row['id'] in eval_ids or query in eval_questions:
                    counts['train_excluded_eval_question'] += 1
                    continue
                priority = int.from_bytes(hashlib.blake2b(row['id'].encode(), digest_size=8).digest(), 'big')
                if priority / 2**64 > min(1, SIZE * 1.12 / 90447):
                    continue
                case = Case.from_row(row)
                if case:
                    cases.append((priority, case))
                else:
                    counts['train_excluded_missing_support'] += 1
    selected, questions = [], set()
    for _, case in sorted(cases, key=lambda item: item[0]):
        key = question_key(case.question)
        if key not in questions:
            questions.add(key)
            selected.append(case)
        if len(selected) == SIZE:
            break
    if len(selected) != SIZE:
        raise RuntimeError(f'Expected {SIZE} eligible public training cases, got {len(selected)}')

    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / 'training_ids.txt').write_text('\n'.join(c.index for c in selected) + '\n', encoding='utf-8')
    print(json.dumps({'event': 'fit_start', 'train_size': len(selected), 'threads': THREADS,
                      'counts': dict(counts), 'files': [p.name for p in files]}, ensure_ascii=False), flush=True)
    first, second, _snippet = fit(selected, threads=THREADS)
    first_path, second_path = OUT / 'article_first.json', OUT / 'article_second.json'
    first_path.write_text(json.dumps(first.dump_model(), separators=(',', ':')), encoding='utf-8')
    second_path.write_text(json.dumps(second.dump_model(), separators=(',', ':')), encoding='utf-8')
    metadata = {
        'state': 'trained', 'train_size': len(selected), 'threads': THREADS,
        'source_files': [{'name': p.name, 'bytes': p.stat().st_size, 'mtime': p.stat().st_mtime} for p in files],
        'training_filter': dict(counts), 'evaluation_questions_excluded': len(eval_questions),
        'first_trees': len(first.dump_model()['tree_info']),
        'second_trees': len(second.dump_model()['tree_info']),
        'training_id_list': 'training_ids.txt',
        'versions': {name: importlib.metadata.version(name) for name in ('pyarrow', 'lightgbm', 'rank-bm25')},
        'sha256_checks_performed': False,
        'reranker_source': 'article_sources/public_hotpot_reranker.py',
    }
    (OUT / 'training.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'event': 'fit_complete', **metadata}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
