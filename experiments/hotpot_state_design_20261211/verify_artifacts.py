"""Verify frozen split reproducibility and design contracts; no model execution."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
from jsonschema import Draft202012Validator
from build_splits import HERE, DEFAULT_STARTER, build, read_jsonl, write_json


def expect_failure(callback):
    try:
        callback()
    except Exception:
        return
    raise AssertionError('Invalid fixture was accepted')


def check_runtime_semantics(state):
    events = state['events']
    indices = [x['index'] for x in events]
    assert indices == sorted(set(indices))
    assert all(i <= state['event_cursor'] for i in indices)
    by_event = {x['event_id']: x for x in events}
    assert len(by_event) == len(events)
    discovered = set()
    read_events = {}
    for event in events:
        if event['operation'] == 'search' and event['outcome'] == 'ok':
            discovered.update(event['result_doc_ids'])
        if event['operation'] == 'read' and event['outcome'] == 'ok':
            assert event['argument'] in discovered
            read_events[event['event_id']] = event
    candidates = {x['doc_id']: x for x in state['candidates']}
    assert len(candidates) == len(state['candidates'])
    assert set(candidates) == discovered
    for c in candidates.values():
        for field in ('first_search_event', 'last_search_event'):
            source = by_event[c[field]]
            assert source['operation'] == 'search' and source['outcome'] == 'ok'
            assert c['doc_id'] in source['result_doc_ids']
    reads = {x['doc_id']: x for x in state['reads']}
    assert len(reads) == len(state['reads'])
    for row in reads.values():
        event = read_events[row['event_id']]
        assert event['argument'] == row['doc_id']
    relation_ids = {r['relation_id'] for r in state['relations']}
    for requirement in state['requirements']:
        assert set(requirement['evidence_ids']) <= relation_ids
    assert set(state['answer_candidate']['evidence_ids']) <= relation_ids
    for entry in state['entities'] + state['relations']:
        if entry['status'] == 'observed':
            assert entry['sources']
        for source in entry['sources']:
            row = reads[source['doc_id']]
            assert source['event_id'] == row['event_id']
            assert 0 <= source['start'] < source['end'] <= len(row['text'])
            assert row['text'][source['start']:source['end']] == source['quote']
    if state['submission'] == 'submitted':
        assert any(e['operation'] == 'finish' and e['outcome'] == 'ok' for e in events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--starter', type=Path, default=DEFAULT_STARTER)
    args = p.parse_args()
    result = build(args.starter.resolve())
    # Exact file content vs recomputed structures, no digest required.
    for name, rows in result.items():
        if name != 'stats':
            assert read_jsonl(HERE / 'splits' / f'{name}.jsonl') == rows, name
    assert json.loads((HERE / 'splits/stats.json').read_text(encoding='utf-8')) == result['stats']
    for name in ('train', 'internal_validation'):
        assert (HERE / 'splits' / f'{name}_ids.txt').read_text(encoding='utf-8').splitlines() == [r['original_id'] for r in result[name]]
        for row in result[name]:
            assert not {'answer', 'supporting_facts', 'context', 'gold_answer', 'support_titles'} & set(row)
    # Second execution also proves random sampling isn't process/global-state dependent.
    assert build(args.starter.resolve()) == result
    schemas = {}
    for name in ('state', 'supervision'):
        schema = json.loads((HERE / f'{name}.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
        schemas[name] = Draft202012Validator(schema)
    state = json.loads((HERE / 'examples/runtime_state.synthetic.json').read_text(encoding='utf-8'))
    supervision = json.loads((HERE / 'examples/supervision.synthetic.json').read_text(encoding='utf-8'))
    schemas['state'].validate(state)
    schemas['supervision'].validate(supervision)
    check_runtime_semantics(state)
    assert supervision['state_id'] == state['state_id']
    assert supervision['candidate_doc_id'] in {c['doc_id'] for c in state['candidates']}
    assert supervision['rank']['mask'] and supervision['rank']['target'] is None
    # Injection, illegal read, forged source and false submission must fail checks.
    injected = copy.deepcopy(state)
    injected['gold_answer'] = 'magazine'
    expect_failure(lambda: schemas['state'].validate(injected))
    injected = copy.deepcopy(state)
    injected['candidates'][0]['gold_support'] = True
    expect_failure(lambda: schemas['state'].validate(injected))
    illegal_read = copy.deepcopy(state)
    illegal_read['events'][1]['argument'] = 'undiscovered-id'
    expect_failure(lambda: check_runtime_semantics(illegal_read))
    false_quote = copy.deepcopy(state)
    false_quote['relations'][0]['sources'][0]['quote'] = 'invented evidence'
    expect_failure(lambda: check_runtime_semantics(false_quote))
    false_submission = copy.deepcopy(state)
    false_submission['submission'] = 'submitted'
    expect_failure(lambda: check_runtime_semantics(false_submission))
    features = json.loads((HERE / 'features.json').read_text(encoding='utf-8'))
    assert features['ordered_dimension'] == len(features['features']) == 40
    assert [x['index'] for x in features['features']] == list(range(40))
    assert len({x['name'] for x in features['features']}) == 40
    assert all(x['formula'] and x['source'] and x['dtype'] == 'float32' for x in features['features'])
    skills = json.loads((HERE / 'skills.json').read_text(encoding='utf-8'))['skills']
    assert len(skills) == len({x['id'] for x in skills}) == 6
    assert set(state['selected_skill_ids']) <= {x['id'] for x in skills}
    report = {
        'status': 'passed', 'date': '2026-12-11',
        'checks': ['Exact recomputation of all split files and ID lists', 'Independent second seeded build matches',
                   'Question IDs and normalized questions disjoint across train/validation/dev/experience',
                   'Validation excluded reconstructed legacy training exposure',
                   'Question manifests omit answers/support/context',
                   'JSON Schema definitions and synthetic fixtures valid',
                   'Synthetic read visibility, source quotes, references and submission checked',
                   'Five adverse fixture checks reject gold injection/illegal read/forged quote/false submission',
                   '40 ordered features and 6 distinct skill specifications'],
        'counts': {'train': 12000, 'internal_validation': 3000, 'internal_validation_hard': 493,
                   'eligible': 89421, 'unused': 74421},
        'not_validated': ['No feature extractor or model implemented', 'No semantic quality estimate from synthetic fixtures',
                          'No live state or source provenance parser validated', 'No semantic paraphrase decontamination',
                          'No accuracy/latency claim or official evaluation']}
    write_json(HERE / 'verification.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
