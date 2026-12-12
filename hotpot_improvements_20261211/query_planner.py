"""Gap-driven proposals using question slots and grounded current-task names."""
import re
from .evidence_state import signature

RELATION_TERMS = dict(operator=('operator operated by','operator organization'),
    founder=('founder founded by','founder'),author=('author written by','author'),
    education=('university education','attended graduated'),birthplace=('born birthplace','born in'),
    birth_date=('born date','birth year'),location=('location located in','location'),
    country=('country location','country'),founding_year=('founded year','established'),
    population=('population','population total'),height=('height tall','height'),
    entity_type=('type','kind'),publication_type=('publication type','magazine journal newspaper'),
    head_coach=('head coach','coach'), nearby_river=('river near','river bridge'),
    neonatal_patient_count=('neonatal patients number','neonatal patient count'),
    function_count=('number different functions','function count'))


def proposals(runtime):
    s = runtime.data
    used = {signature(e['argument']) for e in s['events'] if e['operation']=='search' and e['outcome'] in ('ok','no_result')}
    offered = set()
    result = []
    def offer(query,req_id='',evidence_ids=(),reason='question'):
        query = ' '.join(re.sub(r'[\[\]]',' ',query).split())[:600]
        key = signature(query)
        if not key or key in used or key in offered: return
        offered.add(key)
        result.append(dict(query=query,requirement_id=req_id,evidence_ids=list(evidence_ids),reason=reason))
    for req in s['requirements']:
        if req['status']=='supported' or req['subject'].startswith('@'): continue
        if req['predicate']=='requested relation': continue
        evidence = list(req['evidence_ids'])
        evidence += [e for r in s['requirements'] if r['status']=='supported' for e in r['evidence_ids']]
        predicate = req['predicate']
        terms_list = ('actor occupation',) if predicate=='entity_type/actor' else RELATION_TERMS.get(predicate,(predicate,))
        for terms in terms_list:
            offer(req['subject']+' '+terms,req['requirement_id'],dict.fromkeys(evidence),'missing_relation')
    offer(s['question'])
    for e in reversed(s['entities']):
        if e['status']=='observed': offer(e['name'],reason='observed_name')
    return result
