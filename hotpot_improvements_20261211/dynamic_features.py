"""Ordered 40-dimensional contract; only the current state is accepted."""
from .evidence_state import alias, tokens, signature, comparison

VERSION = 'hotpot-dynamic-features-v1-draft'


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def coverage(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a))


def occurrences(needle, haystack):
    n = len(needle)
    return sum(haystack[i:i+n] == needle for i in range(len(haystack)-n+1)) if n else 0


def mean(values):
    return sum(values) / len(values) if values else 0.0


def maximum(values):
    return max(values, default=0.0)


def extract(runtime, doc_id, version=VERSION):
    if version != VERSION:
        raise ValueError('Incompatible feature version; old 19/34-dimensional trees are unsupported')
    s = runtime.data
    c = next((c for c in runtime.unread if c['doc_id'] == doc_id), None)
    if c is None:
        raise ValueError('Only a discovered, unread candidate can be ranked')
    q, question = tokens(s['query']['text']), tokens(s['question'])
    title, snippet = tokens(c['title']), tokens(c['snippet'])
    combined = title + snippet
    reads = s['reads']
    bodies = [tokens(r['text']) for r in reads]
    all_read = set(t for body in bodies for t in body)
    mention_counts = [occurrences(tokens(alias(c['title'])), b) for b in bodies]
    title_sim = [jaccard(tokens(r['title']), title) for r in reads]
    body_sim = [jaccard(body, combined) for body in bodies]
    gaps = [r for r in s['requirements'] if r['status'] != 'supported']
    def entity_fraction(status):
        entries = [e for e in s['entities'] if e['status'] == status]
        return mean([float(any(occurrences(tokens(n), combined) for n in [e['name']] + e['aliases'])) for e in entries])
    events = s['events']
    prior = [e for e in events if e['index'] < s['event_cursor'] and e['operation'] == 'search' and e['outcome'] in ('ok', 'no_result')]
    last = next(e['index'] for e in events if e['event_id'] == c['last_search_event'])
    recent = events[-5:]
    values = [jaccard(q,title), jaccard(q,snippet), jaccard(question,title), jaccard(question,snippet),
        coverage(q,title), coverage(q,snippet), coverage(question,title), coverage(question,snippet),
        float(bool(occurrences(title,question))), 1/c['best_rank'], 1/c['last_rank'], min(10,c['search_count'])/10,
        min(50,s['event_cursor']-last)/50, min(40,len(title))/40, min(100,len(snippet))/100,
        mean([float(n>0) for n in mention_counts]), maximum([min(5,n)/5 for n in mention_counts]),
        mean([float(bool(occurrences(tokens(alias(r['title'])),snippet))) for r in reads]),
        maximum(title_sim), mean(title_sim), maximum(body_sim), mean(body_sim),
        coverage(set(question)-all_read,combined), entity_fraction('observed'), entity_fraction('rejected'),
        mean([float(bool(occurrences(tokens(r['subject']),combined))) for r in gaps]),
        mean([coverage(tokens(r['predicate']),snippet) for r in gaps]),
        len(set(combined)-all_read)/max(1,len(set(combined))), min(50,len(reads))/50,
        min(500,len(runtime.unread))/500, len(gaps)/max(1,len(s['requirements'])),
        sum(r['status']=='conflicted' for r in s['relations'])/max(1,len(s['relations'])),
        mean([float(signature(e['argument'])==tuple(s['query']['signature'])) for e in prior]),
        min(10,runtime.no_gain)/10, mean([float(e['outcome']=='error') for e in recent]),
        s['budget']['actions_remaining']/50, s['budget']['model_calls_remaining']/50,
        s['budget']['seconds_remaining']/300, float(comparison(s['question'])),
        float(s['answer_candidate']['field_type']!='unknown')]
    if len(values) != 40 or not all(0 <= v <= 1 for v in values):
        raise ValueError('Feature contract violated')
    return [float(v) for v in values]
