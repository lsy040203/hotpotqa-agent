"""Optional full metadata audit; requires a compatible pyarrow, e.g. 19.0.1.

Reads all raw rows; no file digest, API, rollout or fitting. Run against the same
starter root used by build_splits.py. Output is an audit report, not a hash check.
"""
import argparse
import json
from pathlib import Path
from build_splits import read_jsonl


def main():
    import pyarrow
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--starter', type=Path, required=True)
    args = p.parse_args()
    resource = args.starter / 'resources/hotpotqa'
    runtime = [r for r in read_jsonl(resource / 'tasks.jsonl') if r['split'] == 'train']
    index, mismatches, bad, shards = 0, [], [], []
    for path in sorted((resource / 'raw').glob('train-*.parquet')):
        pf = pq.ParquetFile(path)
        shards.append({'name': path.name, 'bytes': path.stat().st_size, 'rows': pf.metadata.num_rows})
        for batch in pf.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                r = runtime[index]
                actual = (r['task_id'].rsplit('/', 1)[-1], r['goal'], r['task_id'].split('/')[2], r['level'])
                if actual != (row['id'], row['question'], row['type'], row['level']):
                    mismatches.append(index)
                gold = set(row['supporting_facts']['title'])
                if len(gold) != 2 or not gold <= set(row['context']['title']):
                    bad.append(row['id'])
                index += 1
    report = {'pyarrow': pyarrow.__version__, 'raw_train_count': index,
              'runtime_train_count': len(runtime), 'mismatched_metadata_rows': len(mismatches),
              'bad_support_ids': bad, 'shards': shards}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert index == len(runtime) and not mismatches and not bad


if __name__ == '__main__':
    main()
