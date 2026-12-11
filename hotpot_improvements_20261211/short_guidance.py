"""Advisory CPU policy; does not invoke tools or submit answers."""
import json
from pathlib import Path

from .experience_retrieval import ExperienceRefresh
from .dynamic_features import extract
from .evidence_state import signature, tokens

SKILLS = Path(__file__).resolve().parents[1]/'experiments/hotpot_state_design_20261211/skills.json'


class ShortGuidance:
    def __init__(self, index, max_chars=1100):
        if max_chars < 900:
            raise ValueError('Guidance limit must retain the question, gap and tool protocol')
        self.refresh = ExperienceRefresh(index)
        self.max_chars = max_chars
        self.skills = {s['id']:s for s in json.loads(SKILLS.read_text(encoding='utf-8'))['skills']}

    def render(self, runtime):
        s = runtime.data
        refs = self.refresh.update(runtime)
        flags = {flag for d in runtime.diagnostics[-5:] for flag in d['flags']}
        ids = ['answer_field_and_submit']
        if s['reads']: ids.append('track_entity_roles')
        if any(r['status'] != 'supported' for r in s['requirements']): ids.append('follow_missing_relation')
        if s['readiness'] == 'conflicted' or runtime.no_gain >= 2: ids.append('recover_wrong_branch')
        if 'identity_ambiguity' in flags and 'recover_wrong_branch' not in ids: ids.append('recover_wrong_branch')
        if flags & {'repeat_query','repeat_read','invalid_call'}: ids.append('deduplicate_search_and_read')
        s['selected_skill_ids'] = [i for i in ids if i in self.skills]
        kind = s['answer_candidate']['field_type']
        lines = ['Question: '+s['question'][:210], 'Requested field: '+kind+'.']
        if s['submission'] == 'submitted':
            return dict(text='Submission confirmed by the official tool acknowledgement. Correctness is not inferred.',
                        retrieved_ids=[], next_action=None, selected_skill_ids=list(s['selected_skill_ids']))
        gaps = [r for r in s['requirements'] if r['status'] != 'supported']
        if 'identity_ambiguity' in flags:
            lines.append('Missing: disambiguate same-name documents; a matching alias alone does not establish identity.')
        elif s['readiness'] == 'conflicted':
            lines.append('Missing: resolve conflicting identity/value evidence before answering; retain both sources.')
        elif gaps:
            lines.append('Missing: '+gaps[0]['subject'][:100]+' / '+gaps[0]['predicate'][:65]+'.')
        else:
            lines.append('Missing: no recognized open slot; verify the complete chain and requested field.')
        if s['reads']:
            lines.append('Read evidence: '+ '; '.join(r['title'][:48] for r in s['reads'][-3:])+'.')
        if flags & {'repeat_query','repeat_read'}:
            lines.append('Recovery: repeated query/read detected; change the evidence branch or choose an unread result.')
        if 'invalid_call' in flags:
            lines.append('Recovery: an invalid call supplied no usable evidence; copy a discovered ID for reading.')
        if runtime.no_gain >= 2:
            lines.append('Recovery: no progress; reconsider the current identity and return to the last grounded entity.')
        ranked = []
        for c in runtime.unread:
            v = extract(runtime,c['doc_id'])
            # Transparent temporary heuristic; no claim of a fitted 40-feature model.
            score = sum(v[i]*w for i,w in ((2,1),(3,1),(6,1),(7,1),(9,0.25),(15,1),(17,0.5),(23,0.5),(25,0.5),(24,-1)))
            ranked.append((score,c['doc_id']))
        ranked.sort(key=lambda row:(-row[0],row[1]))
        next_action = None
        if s['readiness']=='candidate_ready' and s['answer_candidate']['text'] and s['answer_candidate']['type_matches'] is True:
            next_action = 'finish['+s['answer_candidate']['text']+']'
        elif ranked:
            next_action = 'read['+ranked[0][1]+']'
        else:
            attempts = {signature(e['argument']) for e in s['events'] if e['operation']=='search' and e['outcome'] in ('ok','no_result')}
            queries = [s['question']]
            queries += [e['name'] for e in reversed(s['entities']) if e['status']=='observed']
            next_query = next((q for q in queries if tokens(q) and signature(q) not in attempts),None)
            if next_query:
                next_action = 'search['+next_query+']'
        if next_action:
            # Always preserve the full action even when the document ID is long.
            action_line = 'Next: call hotpotqa_step with '+json.dumps({'action':next_action},ensure_ascii=False)+'.'
        else:
            action_line = 'Next: search a new entity/relation grounded in the question or read evidence; no untried query was inferred.'
        protocol = 'Use actual hotpotqa_step tool calls. Text finish[...] does not submit. Submit a concise supported value with finish[value].'
        if 'text_finish_not_submitted' in flags:
            protocol = 'Text finish[...] was detected without submission. Call the actual hotpotqa_step tool with finish[your supported value].'
        # Trim whole optional lines; mandatory action/protocol never truncated.
        while len('\n'.join(lines+[action_line,protocol])) > self.max_chars and len(lines)>3:
            lines.pop()
        text = '\n'.join(lines+[action_line,protocol])
        visible_refs = []
        for ref in refs:
            line = 'Historical workflow (advice only): '+' -> '.join(ref['route'])+'.'
            if len(text)+len(line)+1 <= self.max_chars:
                text += '\n'+line
                visible_refs.append(ref['task_id'])
                break
        return dict(text=text,retrieved_ids=visible_refs,next_action=next_action,
                    selected_skill_ids=list(s['selected_skill_ids']))
