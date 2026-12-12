"""Bounded, source-aware advice. Executes no tools and does not submit answers."""
import json
from pathlib import Path
from .experience_retrieval import ExperienceRefresh
from .dynamic_features import extract
from .query_planner import proposals

SKILLS = Path(__file__).resolve().parents[1]/'experiments/hotpot_state_design_20261211/skills.json'
VERSION = 'short-guidance-v2'


class ShortGuidance:
    def __init__(self,index,max_chars=900):
        if type(max_chars) is not int or max_chars<400: raise ValueError('Guidance needs at least 400 characters')
        self.refresh,self.max_chars = ExperienceRefresh(index),max_chars
        self.skills = {s['id']:s for s in json.loads(SKILLS.read_text(encoding='utf-8'))['skills']}

    def render(self,runtime):
        s = runtime.data
        refs = self.refresh.update(runtime)
        flags = {flag for d in runtime.diagnostics[-5:] for flag in d['flags']}
        gaps = [r for r in s['requirements'] if r['status']!='supported']
        risk = runtime.no_gain>=2 or s['readiness']=='conflicted' or 'identity_ambiguity' in flags
        priority = []
        if risk: priority.append('recover_wrong_branch')
        if flags & {'repeat_query','repeat_read','invalid_call'}: priority.append('deduplicate_search_and_read')
        if runtime.plan.mode in ('both','same','minimum','maximum'): priority.append('complete_comparison')
        priority.append('answer_field_and_submit')
        if gaps: priority.append('follow_missing_relation')
        if s['reads']: priority.append('track_entity_roles')
        ids = [i for i in dict.fromkeys(priority) if i in self.skills][:3]
        s['selected_skill_ids'] = ids
        if s['submission']=='submitted':
            return dict(text='Official tool submission confirmed; correctness is unknown.',retrieved_ids=[],
                        next_action=None,selected_skill_ids=ids,evidence=[],query_reason=None,version=VERSION)
        gap = gaps[0] if gaps else None
        gap_query = (gap['subject']+' '+gap['predicate']) if gap else s['question']
        evidence = runtime.evidence_index.search(gap_query,limit=6)
        ranked = []
        for c in runtime.unread:
            v = extract(runtime,c['doc_id'])
            score = sum(v[i]*w for i,w in ((2,1),(3,1),(6,1),(7,1),(9,.25),(15,1),(17,.5),(23,.5),(25,.8),(24,-1)))
            relevant = bool(v[2] or v[3] or v[23] or v[25])
            ranked.append((score,c['doc_id'],relevant))
        ranked.sort(key=lambda row:(-row[0],row[1]))
        queries = proposals(runtime)
        next_action,query_reason = None,None
        if s['readiness']=='candidate_ready' and s['answer_candidate']['text'] and s['answer_candidate']['type_matches'] is True:
            next_action = 'finish['+s['answer_candidate']['text']+']'
        elif queries and (risk or not ranked or not any(r[2] for r in ranked)):
            query_reason = queries[0]
            next_action = 'search['+queries[0]['query']+']'
        elif ranked:
            next_action = 'read['+ranked[0][1]+']'
        elif queries:
            query_reason = queries[0]
            next_action = 'search['+queries[0]['query']+']'
        protocol = 'Use actual hotpotqa_step; text finish[...] does not submit.'
        if 'text_finish_not_submitted' in flags:
            protocol = 'Text finish[...] occurred without submission; use the actual hotpotqa_step tool.'
        if 'identity_ambiguity' in flags:
            missing = 'disambiguate same-name identities; alias alone is insufficient'
        elif s['readiness']=='conflicted': missing = 'resolve multiple sourced values before answering'
        elif gap: missing = gap['subject'][:100]+' / '+gap['predicate']
        else: missing = 'no recognized open slot; verify the requested field'
        field = s['answer_candidate']['field_type']
        mandatory = [f'Requested field: {field}.',f'Missing: {missing}.',protocol]
        action_line = 'Next: call hotpotqa_step with '+json.dumps({'action':next_action},ensure_ascii=False)+'.' if next_action else 'Next: find a new evidence-grounded query; no untried action inferred.'
        if len('\n'.join(mandatory+[action_line]))>self.max_chars:
            next_action,query_reason = None,None
            action_line = 'Next: use a full discovered read command or a supported finish through hotpotqa_step.'
        if len('\n'.join(mandatory+[action_line]))>self.max_chars:
            mandatory[1] = 'Missing: resolve the current evidence gap or conflict.'
        lines = mandatory+[action_line]
        optional = []
        if risk or flags & {'repeat_query','repeat_read','invalid_call'}:
            optional.append('Recovery: avoid repeated/invalid calls; change the evidence branch after no progress.')
        if evidence:
            c = evidence[0]
            quote = c['quote'][:110]
            optional.append(f"Evidence [{c['doc_id']}:{c['start']}-{c['start']+len(quote)}]: {quote}")
        optional.append('Question: '+s['question'][:160])
        for line in optional:
            if len('\n'.join(lines+[line]))<=self.max_chars: lines.append(line)
        visible = []
        for ref in refs:
            line = 'Historical workflow (advice only): '+' -> '.join(ref['route'])+'.'
            if len('\n'.join(lines+[line]))<=self.max_chars:
                lines.append(line); visible.append(ref['task_id']); break
        text = '\n'.join(lines)
        if len(text)>self.max_chars: raise ValueError('Mandatory guidance cannot fit configured character limit')
        return dict(text=text,retrieved_ids=visible,next_action=next_action,selected_skill_ids=ids,
                    evidence=evidence,query_reason=query_reason,version=VERSION)
