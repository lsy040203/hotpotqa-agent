"""Incremental state from observed tool records only; no corpus/database access.

Semantic extraction is intentionally conservative. Entities denote surface mentions,
not resolved identities. Most requirements remain unknown without a semantic reader.
"""
from copy import deepcopy
import json
import re
import unicodedata

ACTION = re.compile(r'(search|read|finish)\[(.*)\]', re.S)
STOP = set('the a an of in on is are was were and or to which what who did does do'.split())
ACK = 'Answer submitted. Episode finished.'


def tokens(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    return re.findall(r'[^\W_]+', ''.join(c for c in text if not unicodedata.combining(c)))


def effective_terms(text):
    raw = re.findall(r'\w+', text.lower(), re.UNICODE)[:40]
    return list(dict.fromkeys(t for t in raw if t not in STOP)) or raw


def signature(text):
    return tuple(sorted(set(effective_terms(text))))


def alias(title):
    return re.sub(r'\s*\([^()]*\)\s*$', '', title).strip() or title


def field_type(question):
    q = question.casefold()
    patterns = [('category', r'\b(?:what|which) (?:type|kind|category)\b'),
                ('date', r'\b(?:when|what year|which year|what date)\b'),
                ('number', r'\b(?:how many|how much)\b'),
                ('location', r'^where\b'), ('person', r'^who\b'),
                ('boolean', r'^(?:are|is|did|do|does|were|was)\b')]
    return next((kind for kind, pattern in patterns if re.search(pattern, q)), 'unknown')


def comparison(question):
    return bool(re.search(r'\b(?:both|either|same|earlier|later|older|younger|more|less)\b|\bwhich\b.*\bor\b', question.casefold()))


def projected(row):
    # Strip evaluator labels, before-observations and unrelated metadata at entry.
    return {k: row[k] for k in ('action', 'valid', 'observation') if k in row}


class DynamicState:
    def __init__(self, task_id, question):
        self.records = []
        self.diagnostics = []
        self.no_gain = 0
        self.revision = 0
        self.budget_known = {'actions_remaining'}
        kind = field_type(question)
        self.data = dict(schema_version='hotpot-state-v1', state_id=f'{task_id}:s0',
                         task_id=task_id, question=question, event_cursor=0, events=[],
                         query=dict(text='', effective_terms=[], signature=[]), candidates=[],
                         reads=[], entities=[], relations=[], requirements=[],
                         answer_candidate=dict(text='', field_type=kind, type_matches=None, evidence_ids=[]),
                         readiness='needs_evidence',
                         budget=dict(actions_remaining=50, model_calls_remaining=0, seconds_remaining=0),
                         submission='not_submitted', selected_skill_ids=[])
        direct = re.fullmatch(r'What (?:type|kind) of publication is (.+?)\?', question, re.I)
        self.direct_subject = direct[1] if direct else None
        self.data['requirements'] = [dict(requirement_id='req1',
            subject=self.direct_subject or question, predicate='publication_type' if direct else 'requested relation',
            expected_value_type=kind, status='unknown', evidence_ids=[])]
        compared = re.fullmatch(r'Are (.+?) and (.+?) both (.+?)\?', question, re.I)
        if compared:
            self.data['requirements'] = [dict(requirement_id=f'req{i}', subject=subject,
                predicate=compared[3], expected_value_type='boolean', status='unknown', evidence_ids=[])
                for i,subject in enumerate(compared.groups()[:2],1)]

    @property
    def unread(self):
        read = {r['doc_id'] for r in self.data['reads']}
        return [c for c in self.data['candidates'] if c['doc_id'] not in read]

    def snapshot(self):
        return deepcopy(self.data)

    def set_budget(self, **values):
        limits = dict(actions_remaining=50, model_calls_remaining=50, seconds_remaining=300)
        for key, value in values.items():
            if key not in limits or isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= limits[key]:
                raise ValueError('Invalid explicit budget')
            if key != 'seconds_remaining' and not isinstance(value, int):
                raise ValueError('Action/call budgets must be integers')
        self.data['budget'].update(values)
        self.budget_known.update(values)

    def sync(self, history):
        rows = [projected(row) for row in history]
        if rows[:len(self.records)] != self.records or len(rows) < len(self.records):
            raise ValueError('History changed; reset task state before replaying a different prefix')
        for row in rows[len(self.records):]:
            self.append(row)

    def append(self, row):
        row = projected(row)
        if not isinstance(row.get('action'), str) or not isinstance(row.get('observation'), str):
            raise ValueError('Tool record needs string action and observation')
        # Public expert traces omit validity. Replay must normalize them explicitly.
        if type(row.get('valid')) is not bool:
            raise ValueError('Tool validity is required; use the trajectory replay adapter')
        if self.data['submission'] == 'submitted':
            raise ValueError('Cannot append after confirmed submission')
        self.records.append(deepcopy(row))
        index = len(self.data['events']) + 1
        eid = f'e{index}'
        match = ACTION.fullmatch(row['action'].strip()) if len(row['action']) <= 8000 else None
        op, arg = (match[1], match[2].strip()) if match else ('invalid', row['action'])
        event = dict(event_id=eid, index=index, operation=op, argument=arg,
                     outcome='error', result_doc_ids=[])
        before = (len(self.data['candidates']), len(self.data['reads']),
                  sum(r['status'] == 'observed' for r in self.data['relations']))
        flags = []
        if row['valid'] and match and arg:
            try:
                if op == 'search':
                    terms = effective_terms(arg)
                    self.data['query'] = dict(text=arg, effective_terms=terms, signature=sorted(set(terms)))
                    if not terms:
                        raise ValueError('Query has no searchable words')
                    payload = json.loads(row['observation'])
                    self._search(payload, eid, event)
                    prior = [e for e in self.data['events'] if e['operation'] == 'search' and e['outcome'] in ('ok', 'no_result')]
                    if any(signature(e['argument']) == signature(arg) for e in prior):
                        flags.append('repeat_query')
                elif op == 'read':
                    payload = json.loads(row['observation'])
                    if arg not in {c['doc_id'] for c in self.data['candidates']}:
                        raise ValueError('Read ID was not previously discovered')
                    if not isinstance(payload, dict) or payload.get('id') != arg or not all(isinstance(payload.get(k), str) for k in ('title', 'text')):
                        raise ValueError('Read response does not match requested ID/shape')
                    if any(r['doc_id'] == arg for r in self.data['reads']):
                        flags.append('repeat_read')
                    else:
                        read = dict(doc_id=arg, event_id=eid, title=payload['title'], text=payload['text'])
                        if any(tokens(alias(r['title'])) == tokens(alias(read['title'])) and
                               tokens(r['title']) != tokens(read['title']) for r in self.data['reads']):
                            flags.append('identity_ambiguity')
                        self.data['reads'].append(read)
                        self._extract(read)
                    event.update(outcome='ok', result_doc_ids=[arg])
                elif op == 'finish':
                    if row['observation'] != ACK:
                        raise ValueError('Finish lacks official submission acknowledgement')
                    event['outcome'] = 'ok'
                    self.data['submission'] = 'submitted'
            except (ValueError, TypeError, KeyError) as exc:
                flags.append('invalid_observation:' + str(exc))
        if event['outcome'] == 'error':
            flags.append('invalid_call')
        after = (len(self.data['candidates']), len(self.data['reads']),
                 sum(r['status'] == 'observed' for r in self.data['relations']))
        gain = after != before
        if op in ('search', 'read'):
            self.no_gain = 0 if gain else self.no_gain + 1
        if gain:
            self.revision += 1
        if self.no_gain >= 2:
            flags.append('stalled')
        self.data['events'].append(event)
        self.data.update(event_cursor=index, state_id=f"{self.data['task_id']}:s{index}")
        self.data['budget']['actions_remaining'] = max(0, 50 - len(self.records))
        self.diagnostics.append(dict(event_id=eid, gain=gain, flags=flags))
        return deepcopy(event)

    def model_text(self, text):
        # Separate explicit callback; PlanningInput does not expose assistant text.
        index = len(self.data['events']) + 1
        self.data['events'].append(dict(event_id=f'e{index}', index=index,
            operation='model_text', argument=text, outcome='not_submitted', result_doc_ids=[]))
        self.data.update(event_cursor=index, state_id=f"{self.data['task_id']}:s{index}")
        self.diagnostics.append(dict(event_id=f'e{index}', gain=False,
            flags=['text_finish_not_submitted'] if re.search(r'\bfinish\[.+?\]', text, re.S) else []))

    def _search(self, payload, eid, event):
        if not isinstance(payload, list) or len(payload) > 10:
            raise ValueError('Search response must contain at most ten results')
        seen = set()
        for item in payload:
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ('id', 'title', 'snippet')) or not item['id'] or not item['title'] or item['id'] in seen:
                raise ValueError('Invalid/duplicate search result')
            seen.add(item['id'])
        by_id = {c['doc_id']: c for c in self.data['candidates']}
        for rank, item in enumerate(payload, 1):
            cid = item['id']
            # Candidate bodies and any other unsolicited fields are ignored.
            if cid not in by_id:
                c = dict(doc_id=cid, title=item['title'], snippet=item['snippet'],
                         first_search_event=eid, last_search_event=eid, best_rank=rank,
                         last_rank=rank, search_count=1)
                self.data['candidates'].append(c)
            else:
                c = by_id[cid]
                c.update(title=item['title'], snippet=item['snippet'], last_search_event=eid,
                         best_rank=min(c['best_rank'], rank), last_rank=rank, search_count=c['search_count'] + 1)
        event.update(outcome='ok' if payload else 'no_result', result_doc_ids=[p['id'] for p in payload])

    def _source(self, read, start, end):
        return dict(doc_id=read['doc_id'], event_id=read['event_id'], start=start, end=end,
                    quote=read['text'][start:end])

    def _extract(self, read):
        text = read['text']
        names = [(m[0], m.start(), m.end()) for m in re.finditer(r'\b[A-Z][\w’\'-]*(?:\s+[A-Z][\w’\'-]*){1,4}\b', text)]
        for title in (read['title'], alias(read['title'])):
            m = re.search(re.escape(title), text, re.I) if title else None
            if m:
                names.append((m[0], m.start(), m.end()))
        for name, start, end in names:
            source = self._source(read, start, end)
            existing = next((e for e in self.data['entities'] if tokens(e['name']) == tokens(name)), None)
            if existing:
                if source not in existing['sources']:
                    existing['sources'].append(source)
            else:
                self.data['entities'].append(dict(entity_id=f"ent{len(self.data['entities'])+1}",
                    name=name, aliases=[], status='observed', sources=[source]))
        # Preserve grounded lexical relations without inventing semantic roles.
        for name, start, end in names:
            if tokens(name) != tokens(alias(read['title'])):
                relation = dict(relation_id=f"rel{len(self.data['relations'])+1}",
                    subject=read['title'], predicate='mentions', object=name, qualifier='surface mention only',
                    status='observed', sources=[self._source(read, start, end)])
                if not any((r['subject'], r['predicate'], r['object']) == (relation['subject'], 'mentions', name) for r in self.data['relations']):
                    self.data['relations'].append(relation)
        if self.direct_subject and tokens(read['title']) == tokens(self.direct_subject):
            pattern = re.escape(self.direct_subject) + r'\s+is\s+an?\s+((?:[\w-]+\s+){0,5})(magazine|newspaper|journal|newsletter)\b'
            match = re.search(pattern, text, re.I)
            if match and not re.search(r'\b(?:not|formerly|former|fictional)\b', match[1], re.I):
                rel = dict(relation_id=f"rel{len(self.data['relations'])+1}", subject=self.direct_subject,
                    predicate='publication_type', object=match[2].lower(), qualifier='explicit present-tense statement',
                    status='observed', sources=[self._source(read, match.start(), match.end())])
                self.data['relations'].append(rel)
                requirement = self.data['requirements'][0]
                requirement['evidence_ids'].append(rel['relation_id'])
                values = {r['object'] for r in self.data['relations'] if r['predicate'] == 'publication_type'}
                if len(values) == 1:
                    requirement['status'] = 'supported'
                    self.data['answer_candidate'].update(text=rel['object'], type_matches=True,
                        evidence_ids=list(requirement['evidence_ids']))
                    self.data['readiness'] = 'candidate_ready'
                else:
                    requirement['status'] = 'conflicted'
                    for r in self.data['relations']:
                        if r['predicate'] == 'publication_type':
                            r['status'] = 'conflicted'
                    self.data['answer_candidate'].update(text='', type_matches=None, evidence_ids=[])
                    self.data['readiness'] = 'conflicted'
