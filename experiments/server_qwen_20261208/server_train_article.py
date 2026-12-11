"""Fit the article's two LambdaRank models on its public HotpotQA train sample."""
import hashlib
import importlib.metadata
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from server_runtime import BASE, BENCH_DATA

sys.path.insert(0, str(BASE / 'article_sources'))
from public_hotpot_reranker import Case, fit, fold  # noqa: E402

SIZE = 12000
THREADS = 1
EXPECTED = {
    'train-00000-of-00002.parquet': '76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68',
    'train-00001-of-00002.parquet': '713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f',
}


def question_key(text):
    return ' '.join(fold(text).split())


def main():
    raw = BASE.parent / 'agentic-search/resources/hotpotqa/raw'
    files = [raw / name for name in EXPECTED]
    hashes = {}
    for path in files:
        with path.open('rb') as stream:
            hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if hashes != EXPECTED:
        raise ValueError('Public HotpotQA train shard hash mismatch')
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
        raise ValueError(f'Expected {SIZE} eligible public training cases, got {len(selected)}')

    print(json.dumps({'event': 'fit_start', 'train_size': len(selected), 'threads': THREADS,
                      'counts': dict(counts)}, ensure_ascii=False), flush=True)
    first, second, _ = fit(selected, threads=THREADS)
    (BASE / 'article_first.json').write_text(json.dumps(first.dump_model(), separators=(',', ':')))
    (BASE / 'article_second.json').write_text(json.dumps(second.dump_model(), separators=(',', ':')))
    ready = {'state': 'trained', 'train_size': len(selected), 'threads': THREADS,
             'source_sha256': hashes, 'training_filter': dict(counts),
             'reranker_source_sha256': hashlib.sha256(
                 (BASE / 'article_sources/public_hotpot_reranker.py').read_bytes()).hexdigest(),
             'evaluation_questions_excluded': len(eval_questions),
             'first_trees': len(first.dump_model()['tree_info']),
             'second_trees': len(second.dump_model()['tree_info']),
             'versions': {name: importlib.metadata.version(name) for name in ('pyarrow', 'lightgbm', 'rank-bm25')},
             'training_question_ids_sha256': hashlib.sha256(
                 '\n'.join(case.index for case in selected).encode()).hexdigest()}
    (BASE / 'article-ranker-ready.json').write_text(json.dumps(ready, indent=2))
    print(json.dumps(ready, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
