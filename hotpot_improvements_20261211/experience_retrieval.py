"""Frozen, provenance-bearing historical step index, separate from task evidence.

Only workflow labels are returned to guidance; historical query strings, answers
and document IDs never become current-task actions or evidence.
"""
from collections import Counter
from dataclasses import dataclass
import math

from .evidence_state import ACTION, tokens


@dataclass(frozen=True)
class StepReference:
    task_id: str
    step_index: int
    scope: str
    terms: tuple
    route: tuple


class ExperienceIndex:
    def __init__(self, corpus, allowed_ids, scope='public_experience'):
        if scope not in ('public_experience', 'training_history'):
            raise ValueError('Experience index requires an explicit allowed source scope')
        allowed_ids = set(allowed_ids)
        seen = set()
        references = []
        for row in corpus:
            task_id = row['task_id']
            if task_id not in allowed_ids or task_id in seen:
                raise ValueError('Historical task outside frozen allowlist or duplicated')
            seen.add(task_id)
            steps = row['steps']
            before = row['initial_observation']
            parsed = [ACTION.fullmatch(s['action'].strip()) for s in steps]
            for i, step in enumerate(steps):
                match = parsed[i]
                if match and match[1] in ('search', 'read'):
                    # Prefix only, and no finish answer in index or visible advice.
                    terms = tuple(tokens(row['goal']) * 2 + tokens(before[:1600]))
                    route = []
                    for future in parsed[i:]:
                        if future and (not route or route[-1] != future[1]):
                            route.append(future[1])
                        if len(route) == 4:
                            break
                    references.append(StepReference(task_id, i, scope, terms, tuple(route)))
                before = step['observation']
        self.rows = tuple(references)
        self.counts = tuple(Counter(r.terms) for r in self.rows)
        df = Counter(word for c in self.counts for word in c)
        n = len(self.rows)
        self.idf = {word: math.log(1 + (n - count + 0.5)/(count + 0.5)) for word, count in df.items()}
        self.average = sum(len(r.terms) for r in self.rows)/max(1,n)
        self.postings = {}
        for i, counts in enumerate(self.counts):
            for word in counts:
                self.postings.setdefault(word, []).append(i)

    def retrieve(self, runtime, limit=2):
        s = runtime.data
        query = tokens(s['question']) * 2
        query += [word for r in s['reads'][-4:] for word in tokens(r['title'])]
        query += [word for e in s['entities'][-12:] if e['status'] == 'observed' for word in tokens(e['name'])]
        query += [word for r in s['requirements'] if r['status'] != 'supported' for word in tokens(r['subject']+' '+r['predicate'])]
        query = Counter(query)
        ranked = []
        candidates = set(i for word in query for i in self.postings.get(word, ()))
        for i in sorted(candidates):
            ref, counts = self.rows[i], self.counts[i]
            if ref.task_id == s['task_id']:
                continue
            length = len(ref.terms)/max(1,self.average)
            score = sum(self.idf.get(w,0)*counts[w]*2.2/(counts[w]+1.2*(0.25+0.75*length))*min(3,n)
                        for w,n in query.items() if counts[w])
            if score > 0:
                ranked.append((score,ref))
        ranked.sort(key=lambda row:(-row[0],row[1].task_id,row[1].step_index))
        result, routes = [], set()
        for score, ref in ranked:
            if ref.route in routes:
                continue
            routes.add(ref.route)
            result.append(dict(task_id=ref.task_id, step_index=ref.step_index,
                               scope=ref.scope, route=list(ref.route), score=score))
            if len(result) == limit:
                break
        return result


class ExperienceRefresh:
    def __init__(self, index):
        self.index = index
        self.previous = None
        self.task_id = None
        self.cached = []
        self.audit = []

    def update(self, runtime):
        s = runtime.data
        if self.task_id != s['task_id']:
            self.task_id, self.previous, self.cached, self.audit = s['task_id'], None, [], []
        fingerprint = (runtime.revision, len(s['reads']),
                       tuple(r['relation_id'] for r in s['relations'] if r['status']=='conflicted'),
                       runtime.no_gain if runtime.no_gain >= 2 else 0,
                       sum('identity_ambiguity' in d['flags'] for d in runtime.diagnostics))
        if fingerprint != self.previous:
            reason = []
            if self.previous is None: reason.append('initial')
            else:
                if fingerprint[0] != self.previous[0]: reason.append('new_observation')
                if fingerprint[1] != self.previous[1]: reason.append('new_read')
                if fingerprint[2] != self.previous[2]: reason.append('identity_or_value_conflict')
                if fingerprint[3] != self.previous[3] and fingerprint[3]: reason.append('no_progress')
                if fingerprint[4] != self.previous[4]: reason.append('identity_ambiguity')
            self.cached = self.index.retrieve(runtime)
            self.audit.append(dict(event_cursor=s['event_cursor'], reasons=reason,
                                   references=[dict(r) for r in self.cached]))
            self.previous = fingerprint
        return [dict(r,route=list(r['route'])) for r in self.cached]
