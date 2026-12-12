"""Frozen task/state lexical views with auditable reciprocal rank fusion."""
from collections import Counter
from dataclasses import dataclass
from copy import deepcopy
import math
from .evidence_state import ACTION, tokens, comparison

VERSION = 'history-dual-lexical-rrf-v2'


@dataclass(frozen=True)
class StepReference:
    task_id: str
    step_index: int
    scope: str
    task_terms: tuple
    state_terms: tuple
    route: tuple


class LexicalView:
    def __init__(self, documents):
        self.counts = tuple(Counter(words) for words in documents)
        df = Counter(w for counts in self.counts for w in counts)
        n = len(self.counts)
        self.idf = {w:math.log(1+(n-count+.5)/(count+.5)) for w,count in df.items()}
        self.average = sum(sum(c.values()) for c in self.counts)/max(1,n)
        self.postings = {}
        for i,counts in enumerate(self.counts):
            for word in counts: self.postings.setdefault(word,[]).append(i)

    def rank(self, query, excluded, limit):
        query = Counter(query)
        candidates = {i for word in query for i in self.postings.get(word,())} - excluded
        ranked = []
        for i in candidates:
            counts = self.counts[i]
            length = sum(counts.values())/max(1,self.average)
            score = sum(self.idf[w]*counts[w]*2.2/(counts[w]+1.2*(.25+.75*length))*min(3,n)
                        for w,n in query.items() if counts[w])
            if score>0: ranked.append((i,score))
        return sorted(ranked,key=lambda row:(-row[1],row[0]))[:limit]


def reciprocal_rank_fusion(rankings, k=60):
    if type(k) is not int or k<1: raise ValueError('Positive RRF k required')
    fused = {}
    for channel,rows in rankings.items():
        seen = set()
        for rank,(index,raw_score) in enumerate(rows,1):
            if index in seen: raise ValueError('Duplicate index within one retrieval view')
            seen.add(index)
            item = fused.setdefault(index,dict(score=0.0,view_ranks={},view_scores={}))
            item['score'] += 1/(k+rank)
            item['view_ranks'][channel] = rank
            item['view_scores'][channel] = raw_score
    return fused


class ExperienceIndex:
    def __init__(self, corpus, allowed_ids, scope='public_experience', recall=20, rrf_k=60):
        if scope not in ('public_experience','training_history'):
            raise ValueError('Experience index requires an explicit allowed source scope')
        if type(recall) is not int or not 1<=recall<=100: raise ValueError('Invalid view recall')
        if type(rrf_k) is not int or rrf_k<1: raise ValueError('Invalid RRF k')
        self.recall,self.rrf_k = recall,rrf_k
        allowed_ids,seen,references = set(allowed_ids),set(),[]
        for row in sorted(corpus,key=lambda r:r['task_id']):
            task_id = row['task_id']
            if task_id not in allowed_ids or task_id in seen:
                raise ValueError('Historical task outside frozen allowlist or duplicated')
            seen.add(task_id)
            steps,before = row['steps'],row['initial_observation']
            parsed = [ACTION.fullmatch(s['action'].strip()) for s in steps]
            for i,step in enumerate(steps):
                match = parsed[i]
                if match and match[1] in ('search','read'):
                    route = []
                    for future in parsed[i:]:
                        if future and (not route or route[-1]!=future[1]): route.append(future[1])
                        if len(route)==4: break
                    references.append(StepReference(task_id,i,scope,tuple(tokens(row['goal'])),
                        tuple(tokens(before[:1600])),tuple(route)))
                before = step['observation']
        self.rows = tuple(references)
        self.views = dict(task=LexicalView([r.task_terms for r in self.rows]),
                          state=LexicalView([r.state_terms for r in self.rows]))

    def queries(self,runtime):
        s = runtime.data
        task = tokens(s['question']) + tokens(s['answer_candidate']['field_type'])
        if comparison(s['question']): task += ['comparison']
        gaps = [r for r in s['requirements'] if r['status']!='supported']
        state = [word for r in gaps for word in tokens(r['subject']+' '+r['predicate'])]
        state += [word for r in s['reads'][-4:] for word in tokens(r['title'])]
        state += [word for e in s['entities'][-12:] if e['status']=='observed' for word in tokens(e['name'])]
        evidence_query = ' '.join(r['subject']+' '+r['predicate'] for r in gaps)
        state += [word for c in runtime.evidence_index.search(evidence_query,limit=2) for word in tokens(c['quote'][:250])]
        state += [word for d in runtime.diagnostics[-2:] for flag in d['flags'] for word in tokens(flag)]
        return dict(task=task,state=state)

    def retrieve(self,runtime,limit=5):
        if type(limit) is not int or not 1<=limit<=5: raise ValueError('Reference limit must be 1..5')
        queries = self.queries(runtime)
        excluded = {i for i,r in enumerate(self.rows) if r.task_id==runtime.data['task_id']}
        rankings = {name:view.rank(queries[name],excluded,self.recall) for name,view in self.views.items()}
        fused = reciprocal_rank_fusion(rankings,self.rrf_k)
        ordered = sorted(fused,key=lambda i:(-fused[i]['score'],self.rows[i].task_id,self.rows[i].step_index))
        result,seen = [],set()
        for i in ordered:
            ref = self.rows[i]
            if ref.task_id in seen: continue
            seen.add(ref.task_id)
            result.append(dict(task_id=ref.task_id,step_index=ref.step_index,scope=ref.scope,
                route=list(ref.route),**fused[i],retrieval_version=VERSION,
                view_queries={name:list(words) for name,words in queries.items()}))
            if len(result)==limit: break
        return result


class ExperienceRefresh:
    def __init__(self,index):
        self.index = index
        self.previous = self.task_id = None
        self.cached,self.audit = [],[]

    def update(self,runtime):
        s = runtime.data
        if self.task_id!=s['task_id']:
            self.task_id,self.previous,self.cached,self.audit = s['task_id'],None,[],[]
        fingerprint = (runtime.revision,len(s['reads']),
            tuple(r['relation_id'] for r in s['relations'] if r['status']=='conflicted'),
            runtime.no_gain//2,
            sum('identity_ambiguity' in d['flags'] for d in runtime.diagnostics),
            tuple((r['subject'],r['predicate'],r['status'],tuple(r['evidence_ids'])) for r in s['requirements']))
        if fingerprint!=self.previous:
            reason = ['initial'] if self.previous is None else []
            if self.previous is not None:
                if fingerprint[0]!=self.previous[0]: reason.append('new_observation')
                if fingerprint[1]!=self.previous[1]: reason.append('new_read')
                if fingerprint[2]!=self.previous[2]: reason.append('identity_or_value_conflict')
                if fingerprint[3]!=self.previous[3] and fingerprint[3]: reason.append('no_progress')
                if fingerprint[4]!=self.previous[4]: reason.append('identity_ambiguity')
                if fingerprint[5]!=self.previous[5]: reason.append('requirements_changed')
            self.cached = self.index.retrieve(runtime)
            self.audit.append(dict(event_cursor=s['event_cursor'],reasons=reason,references=deepcopy(self.cached)))
            self.previous = fingerprint
        return deepcopy(self.cached)
