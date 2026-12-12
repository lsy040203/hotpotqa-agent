"""Versioned, abstaining English rules. No oracle, model or document access.

Only explicit subject/verb/object templates are supported. Mention extraction is
separate; unsupported language cannot certify a semantic relation or readiness.
"""
from dataclasses import dataclass
from datetime import date
import re

from .text_utils import alias, same, tokens

VERSION = 'hotpot-semantic-rules-v2'
CATEGORIES = {'museum', 'university', 'college', 'school', 'company', 'organization',
              'city', 'country', 'village', 'town', 'magazine', 'newspaper', 'journal',
              'newsletter', 'actor', 'actress', 'writer', 'director', 'singer', 'politician'}
UNSAFE = re.compile(r'\b(?:not|never|allegedly|reportedly|formerly|former|fictional|may|might|could)\b', re.I)
TEMPORAL = re.compile(r'\b(?:since|until|between|as of|from \d{4}|in \d{4})\b', re.I)


@dataclass
class QuestionPlan:
    requirements: list
    field_type: str = 'unknown'
    mode: str = 'unknown'
    value: str = ''
    answer_format: str = 'literal'
    supported: bool = False


def requirement(subject, predicate, kind, index):
    return dict(requirement_id=f'req{index}', subject=subject, predicate=predicate,
                expected_value_type=kind, status='unknown', evidence_ids=[])


def category(text):
    text = text.lower().strip()
    singular = text[:-1] if text.endswith('s') else text
    return singular if singular in CATEGORIES else None


def question_plan(question):
    q = question.strip().rstrip('?').strip()
    m = re.fullmatch(r'Are (.+?) and (.+?) both (.+)', q, re.I)
    if m and category(m[3]):
        return QuestionPlan([requirement(s, 'entity_type', 'category', i)
            for i, s in enumerate(m.groups()[:2], 1)], 'boolean', 'both', category(m[3]), supported=True)
    m = re.fullmatch(r'Are (.+?) and (.+?) (?:located )?in the same country', q, re.I)
    if m:
        return QuestionPlan([requirement(s, 'country', 'location', i)
            for i, s in enumerate(m.groups(), 1)], 'boolean', 'same', supported=True)
    comparisons = [
        (r'Which (?:was founded|was established) (earlier|later), (.+?) or (.+)', 'founding_year', 'date'),
        (r'(?:Which|Who) (?:is|was) (older|younger), (.+?) or (.+)', 'birth_date', 'date'),
        (r'(?:Which|Who) was born (earlier|later), (.+?) or (.+)', 'birth_date', 'date'),
        (r'Which (?:has|had) (?:a )?(larger|smaller) population, (.+?) or (.+)', 'population', 'number'),
        (r'Which is (taller|shorter), (.+?) or (.+)', 'height', 'number')]
    for pattern, predicate, kind in comparisons:
        m = re.fullmatch(pattern, q, re.I)
        if m:
            mode = 'minimum' if m[1].lower() in ('earlier', 'older', 'smaller', 'shorter') else 'maximum'
            return QuestionPlan([requirement(s, predicate, kind, i)
                for i, s in enumerate(m.groups()[1:], 1)], 'unknown', mode, supported=True)
    patterns = [
        (r'What (?:type|kind) of publication is (.+)', 'publication_type', 'category'),
        (r'Who (?:founded|established) (.+)', 'founder', 'person'),
        (r'Who is the founder of (.+)', 'founder', 'person'),
        (r'(?:Who|Which organization|What organization) (?:operates|runs) (.+)', 'operator', 'organization'),
        (r'(?:Who wrote|Who is the author of) (.+)', 'author', 'person'),
        (r'Where was (.+) born', 'birthplace', 'location'),
        (r'(?:When|What year) was (.+) born', 'birth_date', 'date'),
        (r'(?:Which|What) university did (.+) attend', 'education', 'organization'),
        (r'Where did (.+) (?:study|graduate)', 'education', 'organization'),
        (r'Where is (.+) located', 'location', 'location'),
        (r'(?:In which|In what|Which|What) country is (.+?)(?: located)?', 'country', 'location'),
        (r'(?:When|What year) was (.+) (?:founded|established)', 'founding_year', 'date'),
        (r'What is the population of (.+)', 'population', 'number'),
        (r'How tall is (.+)', 'height', 'number')]
    for pattern, predicate, kind in patterns:
        m = re.fullmatch(pattern, q, re.I)
        if not m:
            continue
        reqs = []
        def resolve(expression):
            # Nested explicit relational descriptions, not a fixed hop-count policy.
            bridge = re.fullmatch(r'the (author|founder|operator) of (.+)', expression, re.I)
            if not bridge:
                return expression
            subject = resolve(bridge[2])
            req = requirement(subject, bridge[1].lower(), 'person' if bridge[1].lower() != 'operator' else 'organization', len(reqs)+1)
            reqs.append(req)
            return '@'+req['requirement_id']
        subject = resolve(m[1])
        reqs.append(requirement(subject, predicate, kind, len(reqs)+1))
        return QuestionPlan(reqs, kind, 'direct', answer_format='year' if q.lower().startswith('what year') else 'literal', supported=True)
    # Unknown still has a traceable question-level requirement, never invented gold slots.
    kind = 'boolean' if re.match(r'^(?:are|is|did|do|does|were|was)\b', q, re.I) else 'unknown'
    return QuestionPlan([requirement(question, 'requested relation', kind, 1)], kind)


def sentences(text):
    for m in re.finditer(r'\S.*?(?:[.!?](?=\s+[A-Z\"“]|\s*$)|\n+|$)', text, re.S):
        start, end = m.span()
        while end > start and text[end-1].isspace():
            end -= 1
        if end > start:
            yield start, end, text[start:end]


def clean(value):
    return value.strip(' \t\r\n.\"“”')


def named(value):
    return bool(value and value[0].isupper() and value.lower() not in ('he', 'she', 'it', 'they', 'this', 'that', 'there'))


def extract_relations(read):
    relations = []
    def add(subject, predicate, obj, start, end, qualifier=''):
        subject, obj = clean(subject), clean(obj)
        if not named(subject) or not obj:
            return
        # Title qualifier is retained so a disambiguated identity is not erased.
        if same(subject, alias(read['title'])):
            subject = read['title']
        source = dict(doc_id=read['doc_id'], event_id=read['event_id'], start=start, end=end,
                      quote=read['text'][start:end])
        key = (subject, predicate, obj, qualifier)
        if not any((r['subject'], r['predicate'], r['object'], r['qualifier']) == key for r in relations):
            relations.append(dict(subject=subject, predicate=predicate, object=obj, qualifier=qualifier,
                                  status='observed', sources=[source]))
    for start, end, sentence in sentences(read['text']):
        line = clean(sentence)
        if UNSAFE.search(line):
            continue
        # Avoid mixed clauses, relative subjects and unresolved coreference.
        if re.search(r'\b(?:who|which|although|but|according to)\b|;', line, re.I):
            continue
        passive = [
            (r'(.+?) (?:is|was) (?:operated|run) by (.+)', 'operator'),
            (r'(.+?) was (?:founded|established) by (.+)', 'founder'),
            (r'(.+?) was written by (.+)', 'author'),
            (r'(.+?) (?:attended|studied at|graduated from) (.+)', 'education'),
            (r'(.+?) is (?:located|situated) in (.+)', 'location')]
        for pattern, predicate in passive:
            m = re.fullmatch(pattern, line, re.I)
            if m and named(clean(m[2])):
                add(m[1], predicate, m[2], start, end,
                    'time-qualified; requires explicit temporal reasoning' if TEMPORAL.search(line) else '')
        for pattern, predicate in [(r'(.+?) (?:operates|runs) (.+)', 'operator'),
                                   (r'(.+?) (?:founded|established) (.+)', 'founder'),
                                   (r'(.+?) wrote (.+)', 'author')]:
            m = re.fullmatch(pattern, line, re.I)
            if m and named(clean(m[1])):
                add(m[2], predicate, m[1], start, end,
                    'time-qualified; requires explicit temporal reasoning' if TEMPORAL.search(line) else '')
        m = re.fullmatch(r'(.+?) was born (?:on|in) (.+)', line, re.I)
        if m:
            subject, rest = m.groups()
            match = re.fullmatch(r'(.+?) in (.+)', rest)
            if match and date_interval(match[1]):
                add(subject, 'birth_date', match[1], start, end)
                add(subject, 'birthplace', match[2], start, end)
            else:
                match = re.fullmatch(r'(.+?) on (.+)', rest)
                if match and date_interval(match[2]):
                    add(subject, 'birthplace', match[1], start, end)
                    add(subject, 'birth_date', match[2], start, end)
                elif date_interval(rest):
                    add(subject, 'birth_date', rest, start, end)
                elif named(clean(rest)) and not re.search(r'\d', rest):
                    add(subject, 'birthplace', rest, start, end)
        m = re.fullmatch(r'(.+?) was (?:founded|established) in (\d{4})', line, re.I)
        if m and date_interval(m[2]):
            add(m[1], 'founding_year', m[2], start, end)
        m = re.fullmatch(r'(.+?) (?:has|had) a population of ([\d,]+)', line, re.I)
        if m and re.fullmatch(r'(?:\d+|\d{1,3}(?:,\d{3})+)', m[2]):
            add(m[1], 'population', str(int(m[2].replace(',', ''))), start, end,
                'past; requires explicit temporal reasoning' if ' had ' in line.lower() else '')
        m = re.fullmatch(r'(.+?) is (\d+(?:\.\d+)?) (metres?|meters?|cm|centimetres?|centimeters?) tall', line, re.I)
        if m:
            value = float(m[2]) / (100 if m[3].lower().startswith(('cm', 'centi')) else 1)
            add(m[1], 'height', f'{value:g} m', start, end)
        m = re.fullmatch(r'(.+?) is (?:a|an) (?:[\w-]+\s+){0,5}(magazine|newspaper|journal|newsletter|museum|university|college|school|company|organization|city|country|village|town|actor|actress|writer|director|singer|politician)(?: in (.+))?', line, re.I)
        if m:
            qualifier = 'time-qualified; requires explicit temporal reasoning' if TEMPORAL.search(line) else ''
            add(m[1], 'entity_type', m[2].lower(), start, end, qualifier)
            if m[2].lower() in ('magazine', 'newspaper', 'journal', 'newsletter'):
                add(m[1], 'publication_type', m[2].lower(), start, end, qualifier)
            if m[3] and m[2].lower() in ('city', 'village', 'town') and named(clean(m[3])):
                # "city in X" establishes location, not whether X is a country.
                add(m[1], 'location', m[3], start, end)
        m = re.fullmatch(r'(.+?) is located in the country of (.+)', line, re.I)
        if m:
            add(m[1], 'country', m[2], start, end)
    return relations


def date_interval(value):
    value = clean(value).replace(',', '')
    try:
        if re.fullmatch(r'\d{4}', value):
            year = int(value)
            return date(year, 1, 1).toordinal(), date(year, 12, 31).toordinal()
        months = {name.lower():i for i,name in enumerate(('January','February','March','April','May','June',
                   'July','August','September','October','November','December'),1)}
        m = re.fullmatch(r'(\d{1,2}) ([A-Za-z]+) (\d{4})', value)
        if m:
            day, month, year = int(m[1]), months[m[2].lower()], int(m[3])
        else:
            m = re.fullmatch(r'([A-Za-z]+) (\d{1,2}) (\d{4})', value)
            if not m:
                return None
            month, day, year = months[m[1].lower()], int(m[2]), int(m[3])
        ordinal = date(year, month, day).toordinal()
        return ordinal, ordinal
    except (ValueError, KeyError):
        return None


def update(runtime):
    s, plan = runtime.data, runtime.plan
    previous = [(r['subject'], r['predicate'], r['object'], r['qualifier'])
                for r in s['relations'] if r['predicate'] != 'mentions']
    by_key = {}
    for read in s['reads']:
        for row in extract_relations(read):
            key = (row['subject'], row['predicate'], row['object'], row['qualifier'])
            if key in by_key:
                by_key[key]['sources'].extend(span for span in row['sources'] if span not in by_key[key]['sources'])
            else:
                by_key[key] = row
    # Stable IDs, preserving existing lexical relation identifiers.
    old = {key:row for key,row in zip(previous,[r for r in s['relations'] if r['predicate'] != 'mentions'])}
    lexical = [r for r in s['relations'] if r['predicate'] == 'mentions']
    used = {r['relation_id'] for r in s['relations']}
    for key, row in by_key.items():
        if key in old:
            row['relation_id'] = old[key]['relation_id']
        else:
            i = len(used)+1
            while f'rel{i}' in used: i += 1
            row['relation_id'] = f'rel{i}'
            used.add(row['relation_id'])
    s['relations'] = lexical + list(by_key.values())
    reqs = []
    resolved = {}
    reason = 'unsupported_question' if not plan.supported else 'missing_evidence'
    ambiguous = set()
    title_groups = {}
    for read in s['reads']:
        title_groups.setdefault(tuple(tokens(alias(read['title']))), set()).add(read['title'])
    ambiguous = {key for key, titles in title_groups.items() if len(titles)>1}
    for spec in plan.requirements:
        req = dict(spec, evidence_ids=[])
        subject = spec['subject']
        if subject.startswith('@'):
            subject = resolved.get(subject[1:])
            if subject is None:
                reqs.append(req)
                continue
        req['subject'] = subject
        matches = [r for r in by_key.values() if r['predicate']==req['predicate'] and not r['qualifier'] and
                   (same(r['subject'], subject) or
                    (same(alias(r['subject']), subject) and tuple(tokens(subject)) not in ambiguous))]
        if tuple(tokens(alias(subject))) in ambiguous and '(' not in subject:
            reason = 'ambiguous_identity'
            reqs.append(req)
            continue
        values = {tuple(tokens(r['object'])) for r in matches}
        if len(values)>1:
            req['status'] = 'conflicted'
            req['evidence_ids'] = [r['relation_id'] for r in matches]
            for r in matches: r['status'] = 'conflicted'
            reason = 'multiple_values_require_resolution'
        elif matches:
            req['status'] = 'supported'
            req['evidence_ids'] = [r['relation_id'] for r in matches]
            resolved[req['requirement_id']] = matches[0]['object']
        reqs.append(req)
    s['requirements'] = reqs
    s['answer_candidate'] = dict(text='', field_type=plan.field_type, type_matches=None, evidence_ids=[])
    s['readiness'] = 'conflicted' if any(r['status']=='conflicted' for r in reqs) else 'needs_evidence'
    runtime.semantic_audit = dict(version=VERSION, question_supported=plan.supported, reason=reason,
        supported_slots=sum(r['status']=='supported' for r in reqs), total_slots=len(reqs))
    if not plan.supported or not reqs or any(r['status']!='supported' for r in reqs):
        return
    values = [resolved[r['requirement_id']] for r in reqs]
    answer = None
    if plan.mode == 'direct':
        answer = values[-1]
        if plan.answer_format=='year':
            match = re.search(r'\b\d{4}\b', answer)
            answer = match[0] if match else None
    elif plan.mode == 'both':
        # A different positive type does not prove absence of the requested type.
        answer = 'yes' if all(same(v, plan.value) for v in values) else None
    elif plan.mode == 'same':
        answer = 'yes' if same(values[0],values[1]) else 'no'
    elif plan.mode in ('minimum', 'maximum'):
        if reqs[0]['expected_value_type']=='date':
            intervals = [date_interval(v) for v in values]
        else:
            try:
                numbers = [float(v.removesuffix(' m')) for v in values]
                intervals = [(v,v) for v in numbers]
            except ValueError:
                intervals = []
        if intervals and all(intervals):
            a,b = intervals
            winner = 0 if a[1]<b[0] else 1 if b[1]<a[0] else None
            if winner is not None:
                if plan.mode=='maximum': winner = 1-winner
                answer = reqs[winner]['subject']
    if answer:
        evidence = list(dict.fromkeys(e for r in reqs for e in r['evidence_ids']))
        s['answer_candidate'].update(text=answer, type_matches=True, evidence_ids=evidence)
        s['readiness'] = 'candidate_ready'
        runtime.semantic_audit['reason'] = 'explicit_supported_rule'
    else:
        runtime.semantic_audit['reason'] = 'comparison_or_value_unresolved'
