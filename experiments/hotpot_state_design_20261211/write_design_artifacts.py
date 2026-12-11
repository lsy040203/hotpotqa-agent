"""Generate versioned design contracts and synthetic fixtures, not a runtime agent."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def save(name, obj):
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def obj(properties, required=None):
    return {'type': 'object', 'additionalProperties': False, 'properties': properties,
            'required': list(properties) if required is None else required}


S = {'type': 'string'}
NONEMPTY = {'type': 'string', 'minLength': 1}
N = {'type': 'number', 'minimum': 0}
I = {'type': 'integer', 'minimum': 0}
B = {'type': 'boolean'}


def enum(*values):
    return {'enum': list(values)}


def arr(items):
    return {'type': 'array', 'items': items}


def ref(name):
    return {'$ref': '#/$defs/' + name}


def nullable(item):
    return {'anyOf': [item, {'type': 'null'}]}


def schemas():
    defs = {
        'span': obj({'doc_id': NONEMPTY, 'event_id': NONEMPTY, 'start': I, 'end': I, 'quote': NONEMPTY}),
        'result': obj({'doc_id': NONEMPTY, 'title': NONEMPTY, 'snippet': S,
                       'first_search_event': NONEMPTY, 'last_search_event': NONEMPTY,
                       'best_rank': {'type': 'integer', 'minimum': 1, 'maximum': 10},
                       'last_rank': {'type': 'integer', 'minimum': 1, 'maximum': 10},
                       'search_count': {'type': 'integer', 'minimum': 1}}),
        'read': obj({'doc_id': NONEMPTY, 'event_id': NONEMPTY, 'title': S, 'text': S}),
        'event': obj({'event_id': NONEMPTY, 'index': I,
                      'operation': enum('search', 'read', 'finish', 'invalid', 'model_text'),
                      'argument': S, 'outcome': enum('ok', 'error', 'no_result', 'not_submitted'),
                      'result_doc_ids': arr(NONEMPTY)}),
        'entity': obj({'entity_id': NONEMPTY, 'name': NONEMPTY, 'aliases': arr(NONEMPTY),
                       'status': enum('observed', 'hypothesis', 'rejected'), 'sources': arr(ref('span'))}),
        'relation': obj({'relation_id': NONEMPTY, 'subject': NONEMPTY, 'predicate': NONEMPTY,
                         'object': NONEMPTY, 'qualifier': S,
                         'status': enum('observed', 'hypothesis', 'conflicted', 'rejected'),
                         'sources': arr(ref('span'))}),
        'requirement': obj({'requirement_id': NONEMPTY, 'subject': NONEMPTY, 'predicate': NONEMPTY,
                            'expected_value_type': NONEMPTY,
                            'status': enum('unknown', 'supported', 'conflicted'),
                            'evidence_ids': arr(NONEMPTY)}),
        'answer': obj({'text': S, 'field_type': enum('person', 'organization', 'location', 'date',
                      'number', 'ordinal', 'category', 'work', 'boolean', 'unknown'),
                      'type_matches': nullable(B), 'evidence_ids': arr(NONEMPTY)}),
    }
    state = obj({
        'schema_version': {'const': 'hotpot-state-v1'}, 'state_id': NONEMPTY, 'task_id': NONEMPTY,
        'question': NONEMPTY, 'event_cursor': I, 'events': arr(ref('event')),
        'query': obj({'text': S, 'effective_terms': arr(S), 'signature': arr(S)}),
        'candidates': arr(ref('result')), 'reads': arr(ref('read')),
        'entities': arr(ref('entity')), 'relations': arr(ref('relation')),
        'requirements': arr(ref('requirement')), 'answer_candidate': ref('answer'),
        'readiness': enum('unknown', 'needs_evidence', 'candidate_ready', 'conflicted'),
        'budget': obj({'actions_remaining': {'type': 'integer', 'minimum': 0, 'maximum': 50},
                       'model_calls_remaining': {'type': 'integer', 'minimum': 0, 'maximum': 50},
                       'seconds_remaining': {'type': 'number', 'minimum': 0, 'maximum': 300}}),
        'submission': enum('not_submitted', 'submitted'),
        'selected_skill_ids': arr(NONEMPTY),
    })
    state.update({'$schema': 'https://json-schema.org/draft/2020-12/schema',
                  '$id': 'urn:hotpot:state:v1', '$defs': defs,
                  'description': 'Runtime-visible state only. Unknown relations stay unknown. IDs and inferred type/requirements carry no oracle annotations.'})
    save('state.schema.json', state)
    labels = obj({
        'schema_version': {'const': 'hotpot-supervision-v1'},
        'task_id': NONEMPTY, 'state_id': NONEMPTY, 'candidate_doc_id': NONEMPTY,
        'question_split': enum('train', 'internal_validation'),
        'state_source': enum('observed_rollout', 'counterfactual_replay', 'synthetic_fixture'),
        'oracle': obj({'gold_answer': S, 'support_titles': arr(S),
                       'unread_annotated_support': B, 'annotated_sentence_coverage': nullable(N)}),
        'rank': obj({'annotation_class': enum('unread_support', 'nonannotated', 'verified_negative', 'already_read'),
                     'target': enum(0, 1, 2, None),
                     'mask': B, 'confidence': enum('annotated', 'verified', 'weak', 'unknown'),
                     'reason': S}),
        'relation_entailment': enum('supported', 'refuted', 'unknown'),
        'readiness_target': enum('ready', 'not_ready', 'unknown'),
        'submission_target': enum('must_use_tool', 'continue', 'unknown'),
        'sample_weight': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1},
        'annotation_source': NONEMPTY,
    })
    labels.update({'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': 'urn:hotpot:supervision:v1',
                   'description': 'Offline oracle-only sidecar. Never pass to feature extractor, memory bank, retriever or guidance.'})
    save('supervision.schema.json', labels)


def features():
    # Every feature is a numeric design contract. No extractor is implemented here.
    rows = [
        ('query_title_jaccard', 'J(T(query),T(title))', 'query+candidate'),
        ('query_snippet_jaccard', 'J(T(query),T(snippet))', 'query+candidate'),
        ('question_title_jaccard', 'J(T(question),T(title))', 'question+candidate'),
        ('question_snippet_jaccard', 'J(T(question),T(snippet))', 'question+candidate'),
        ('query_title_coverage', '|T(query) intersect T(title)| / max(1,|T(query)|)', 'query+candidate'),
        ('query_snippet_coverage', '|T(query) intersect T(snippet)| / max(1,|T(query)|)', 'query+candidate'),
        ('question_title_coverage', '|T(question) intersect T(title)| / max(1,|T(question)|)', 'question+candidate'),
        ('question_snippet_coverage', '|T(question) intersect T(snippet)| / max(1,|T(question)|)', 'question+candidate'),
        ('title_phrase_in_question', '1 if nonempty phrase(T(title)) is contiguous in phrase(T(question)) else 0', 'question+candidate'),
        ('best_retrieval_rr', '1 / best_rank', 'candidate search history'),
        ('last_retrieval_rr', '1 / last_rank', 'candidate search history'),
        ('result_frequency', 'min(10,search_count)/10', 'candidate search history'),
        ('result_age', 'min(50,event_cursor-index(last_search_event))/50', 'events+candidate'),
        ('title_token_count', 'min(40,|sequence T(title)|)/40', 'candidate'),
        ('snippet_token_count', 'min(100,|sequence T(snippet)|)/100', 'candidate'),
        ('alias_mentioned_read_fraction', 'fraction of distinct read documents with contiguous candidate alias in T(text)', 'read text+candidate title'),
        ('alias_mentioned_read_max', 'max over reads of min(5,contiguous candidate alias count in T(text))/5', 'read text+candidate title'),
        ('read_title_mentioned_snippet_fraction', 'fraction of distinct reads whose nonempty alias is contiguous in T(snippet)', 'read titles+candidate'),
        ('read_title_similarity_max', 'max over reads J(T(read.title),T(title))', 'read titles+candidate'),
        ('read_title_similarity_mean', 'mean over distinct reads J(T(read.title),T(title))', 'read titles+candidate'),
        ('read_body_similarity_max', 'max over reads J(T(read.text),T(title)+T(snippet))', 'read text+candidate'),
        ('read_body_similarity_mean', 'mean over distinct reads J(T(read.text),T(title)+T(snippet))', 'read text+candidate'),
        ('uncovered_question_coverage', '|U intersect T(title+snippet)|/max(1,|U|); U=T(question) minus union T(read.text)', 'question+read text+candidate'),
        ('observed_entity_coverage', 'fraction of observed entity names/aliases matched contiguously in T(title+snippet)', 'observed entities+candidate'),
        ('rejected_entity_coverage', 'fraction of rejected entity names/aliases matched contiguously in T(title+snippet)', 'rejected entities+candidate'),
        ('gap_subject_coverage', 'fraction of unresolved requirement subjects matched contiguously in T(title+snippet)', 'requirements+candidate'),
        ('gap_predicate_coverage', 'mean over unresolved requirements |T(predicate) intersect T(snippet)|/max(1,|T(predicate)|)', 'requirements+candidate'),
        ('remaining_token_novelty', '|T(title+snippet) minus union T(read.text)|/max(1,|T(title+snippet)|)', 'reads+candidate'),
        ('read_count', 'min(50,number of distinct read doc_ids)/50', 'reads'),
        ('candidate_count', 'min(500,number of discovered unread candidates)/500', 'candidates+reads'),
        ('missing_requirement_fraction', 'number requirements with status!=supported / max(1,number requirements)', 'requirements'),
        ('conflict_fraction', 'number relations with status=conflicted / max(1,number relations)', 'relations'),
        ('repeat_query_fraction', 'number successful prior search events with current effective signature / max(1,number prior successful search events)', 'query+events'),
        ('consecutive_no_gain', 'min(10,consecutive search/read events adding no new doc or observed relation)/10', 'prefix state replay'),
        ('recent_invalid_fraction', 'number error events in last min(5,number events) / max(1,min(5,number events))', 'events'),
        ('action_budget_fraction', 'actions_remaining/50', 'budget'),
        ('call_budget_fraction', 'model_calls_remaining/50', 'budget'),
        ('time_budget_fraction', 'seconds_remaining/300', 'budget'),
        ('comparison_question_hint', '1 if casefold question contains whole-word both,either,same,earlier,later,older,younger,more,less OR has which...or pattern else 0', 'question'),
        ('answer_type_known', '1 if inferred answer_candidate.field_type != unknown else 0', 'question-derived answer type'),
    ]
    output = []
    for index, (name, formula, source) in enumerate(rows):
        output.append({'index': index, 'name': name, 'dtype': 'float32', 'range': [0, 1],
                       'formula': formula, 'source': source, 'empty_or_missing': 0,
                       'implementation_status': 'specified_not_implemented'})
    save('features.json', {
        'version': 'hotpot-dynamic-features-v1-draft', 'ordered_dimension': len(output),
        'status': 'Design contract. Extraction and training deferred to step4+.',
        'semantics': {
            'T': 'Unicode NFKD casefold, drop combining marks, Unicode alphanumeric runs excluding underscore; no stopword removal. A sequence for phrases, a set for set formulas.',
            'J': 'set intersection size / union size, zero for empty union',
            'alias': 'title with a trailing single parenthesized disambiguator removed; reject empty alias; keep full title separately',
            'aggregates': 'Distinct successfully read doc_ids, earliest complete read text per doc; empty max/mean/fraction is zero.',
            'unresolved': 'requirement.status in {unknown,conflicted}; inferred requirements may be absent and must not be invented from gold',
            'query_signature': 'Sorted distinct effective official query terms; first40 raw regex word tokens lowercased, stop filtered with official fallback. Equality does not prove FTS result equivalence.',
            'no_gain': 'Replay prefix incrementally; change in candidate ID union, distinct read ID set, or observed relation IDs counts as gain. Hypothesis text changes do not count.',
            'missing': 'Empty lists zero; unsupported extraction yields empty lists/unknown, not guessed facts. Complete state required by schema. No oracle fallback.',
        },
        'forbidden_inputs': ['gold_answer', 'support_titles', 'official difficulty/type labels', 'unread document bodies',
                             'future events', 'reward/success', 'counterfactual construction recipe', 'memorized evaluation task IDs'],
        'compatibility': 'Old 19/34 feature trees cannot accept this40-vector. Version check must fail closed; retrain with identical ordering.',
        'features': output})


def skills():
    specs = [
        ('track_entity_roles', 'new read or ambiguous alias', 'entities,relations,source spans',
         'Record subject/predicate/object and time qualifiers; distinguish employer, occupation, publication name and type; alias match alone does not establish identity.', 'memory semantics'),
        ('complete_comparison', 'question compares subjects', 'requirements and per-subject evidence IDs',
         'Create same-attribute slots for every compared subject; preserve values and units/dates. Mark unknown slots rather than copying another subject value.', 'memory semantics'),
        ('follow_missing_relation', 'requirements unknown after read', 'gap subjects/predicates and observed bridge entities',
         'Select one unresolved relation; search an observed entity plus that relation, then rank discovered unread documents across all existing anchors.', 'retrieval policy'),
        ('recover_wrong_branch', 'conflicting identity or two no-gain rounds', 'rejected hypotheses and last useful evidence',
         'Keep evidence provenance, demote contradicted hypothesis, return to last supported relation; suggest a distinct effective query or an unread result.', 'retrieval policy'),
        ('deduplicate_search_and_read', 'repeated effective search or read', 'event signatures and discovered/read IDs',
         'Detect equivalent keyword sets and already read IDs. Repeat only for a recorded reason (new information or retry of failed call); otherwise choose new action.', 'action hygiene'),
        ('answer_field_and_submit', 'supported answer candidate or text-only finish', 'answer type,evidence IDs,submission state',
         'Match requested field and output a concise value; request a real hotpotqa_step call with finish[value]. Text finish[...] alone never marks submission.', 'submission protocol'),
    ]
    save('skills.json', {'version': 'hotpot-memory-skills-v1-draft',
        'status': 'Handwritten specifications inspired by MemSkill; not learned skills and not a reproduced PPO controller.',
        'runtime': 'CPU rules first. No additional LLM call authorized or implemented by these files.',
        'update_policy': 'Train-only failures for editing; freeze before validation. Evidence bank resets per task; skill bank can be shared.',
        'skills': [{'id': a, 'trigger': b, 'outputs': c, 'instruction': d, 'scope': e,
                    'inputs': 'Runtime-visible state only', 'provenance': 'MemSkill concepts plus contest-specific design, 2026-12-11'}
                   for a,b,c,d,e in specs]})


def examples():
    text = 'Northstar Review is a quarterly arts magazine.'
    span = {'doc_id': 'demo-doc-A', 'event_id': 'e2', 'start': 0, 'end': len(text), 'quote': text}
    state = {
        'schema_version': 'hotpot-state-v1', 'state_id': 'synthetic-task:s2', 'task_id': 'synthetic-task',
        'question': 'What type of publication is Northstar Review?', 'event_cursor': 2,
        'events': [
            {'event_id': 'e1', 'index': 1, 'operation': 'search', 'argument': 'Northstar Review',
             'outcome': 'ok', 'result_doc_ids': ['demo-doc-A', 'demo-doc-B']},
            {'event_id': 'e2', 'index': 2, 'operation': 'read', 'argument': 'demo-doc-A',
             'outcome': 'ok', 'result_doc_ids': ['demo-doc-A']}],
        'query': {'text': 'Northstar Review', 'effective_terms': ['northstar', 'review'], 'signature': ['northstar', 'review']},
        'candidates': [
            {'doc_id': 'demo-doc-A', 'title': 'Northstar Review', 'snippet': text, 'first_search_event': 'e1',
             'last_search_event': 'e1', 'best_rank': 1, 'last_rank': 1, 'search_count': 1},
            {'doc_id': 'demo-doc-B', 'title': 'Northstar Press', 'snippet': 'A publisher of local books.', 'first_search_event': 'e1',
             'last_search_event': 'e1', 'best_rank': 2, 'last_rank': 2, 'search_count': 1}],
        'reads': [{'doc_id': 'demo-doc-A', 'event_id': 'e2', 'title': 'Northstar Review', 'text': text}],
        'entities': [{'entity_id': 'ent1', 'name': 'Northstar Review', 'aliases': [], 'status': 'observed', 'sources': [span]}],
        'relations': [{'relation_id': 'rel1', 'subject': 'Northstar Review', 'predicate': 'publication_type', 'object': 'magazine',
                       'qualifier': '', 'status': 'observed', 'sources': [span]}],
        'requirements': [{'requirement_id': 'req1', 'subject': 'Northstar Review', 'predicate': 'publication_type',
                          'expected_value_type': 'category', 'status': 'supported', 'evidence_ids': ['rel1']}],
        'answer_candidate': {'text': 'magazine', 'field_type': 'category', 'type_matches': True, 'evidence_ids': ['rel1']},
        'readiness': 'candidate_ready', 'budget': {'actions_remaining': 48, 'model_calls_remaining': 48, 'seconds_remaining': 290},
        'submission': 'not_submitted', 'selected_skill_ids': ['track_entity_roles', 'answer_field_and_submit'],
    }
    save('examples/runtime_state.synthetic.json', state)
    save('examples/supervision.synthetic.json', {
        'schema_version': 'hotpot-supervision-v1', 'task_id': 'synthetic-task', 'state_id': 'synthetic-task:s2',
        'candidate_doc_id': 'demo-doc-B', 'question_split': 'train', 'state_source': 'synthetic_fixture',
        'oracle': {'gold_answer': 'magazine', 'support_titles': ['Northstar Review'],
                   'unread_annotated_support': False, 'annotated_sentence_coverage': 1.0},
        'rank': {'annotation_class': 'nonannotated', 'target': None, 'mask': True, 'confidence': 'unknown',
                 'reason': 'Not an annotated support; this alone cannot establish irrelevance.'},
        'relation_entailment': 'supported', 'readiness_target': 'ready', 'submission_target': 'must_use_tool',
        'sample_weight': 1.0, 'annotation_source': 'handwritten synthetic fixture, not measured task outcome'})


if __name__ == '__main__':
    schemas()
    features()
    skills()
    examples()
    print('Wrote design contracts and synthetic fixtures. No training samples or weights produced.')
