"""Adversarial semantic rules and task-local evidence boundary checks."""
import json
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator

from .evidence_state import DynamicState
from .evidence_index import EvidenceIndex
from .dynamic_features import extract
from .offline_replay import check_invariants
from .test_evidence_state_features import search, read


class SemanticsEvidenceTest(unittest.TestCase):
    def state(self, question, documents):
        s = DynamicState('rule-test',question)
        s.append(search(docs=[dict(id=str(i),title=t,snippet='') for i,(t,_) in enumerate(documents)]))
        for i,(title,text) in enumerate(documents):
            s.append(read(str(i),title,text))
            check_invariants(s)
        schema = Path(__file__).resolve().parents[1]/'experiments/hotpot_state_design_20261211/state.schema.json'
        Draft202012Validator(json.loads(schema.read_text())).validate(s.snapshot())
        return s

    def test_passive_and_active_direction(self):
        for text in ('Cedar Museum is operated by Cedar Foundation.', 'Cedar Foundation operates Cedar Museum.'):
            s = self.state('Which organization operates Cedar Museum?', [('Cedar Museum',text)])
            self.assertEqual(s.data['answer_candidate']['text'],'Cedar Foundation')
            relation = next(r for r in s.data['relations'] if r['predicate']=='operator')
            self.assertEqual((relation['subject'],relation['object']),('Cedar Museum','Cedar Foundation'))

    def test_mention_cannot_fill_relation(self):
        s = self.state('Who founded Cedar Museum?', [('Cedar Museum','Cedar Museum mentions Alice North.')])
        self.assertEqual(s.data['requirements'][0]['status'],'unknown')
        self.assertEqual(s.data['readiness'],'needs_evidence')

    def test_bridge_binding_and_late_evidence(self):
        docs = [('Cedar Book','Cedar Book was written by Alice North.'),
                ('Alice North','Alice North attended Willow University.')]
        s = DynamicState('bridge','Which university did the author of Cedar Book attend?')
        s.append(search(docs=[dict(id=str(i),title=t,snippet='') for i,(t,_) in enumerate(docs)]))
        s.append(read('1',*docs[1]))
        self.assertFalse(s.data['answer_candidate']['text'])
        s.append(read('0',*docs[0]))
        self.assertEqual(s.data['requirements'][1]['subject'],'Alice North')
        self.assertEqual(s.data['answer_candidate']['text'],'Willow University')
        self.assertEqual(len(s.data['answer_candidate']['evidence_ids']),2)
        check_invariants(s)

    def test_three_link_chain(self):
        s = self.state('Where was the founder of the operator of Cedar Museum born?', [
            ('Cedar Museum','Cedar Foundation operates Cedar Museum.'),
            ('Cedar Foundation','Cedar Foundation was founded by Alice North.'),
            ('Alice North','Alice North was born in Leeds.')])
        self.assertEqual(len(s.data['requirements']),3)
        self.assertEqual(s.data['answer_candidate']['text'],'Leeds')

    def test_comparison_requires_both_and_units(self):
        s = DynamicState('comparison','Which is taller, Alice North or Bob West?')
        s.append(search(docs=[dict(id='a',title='Alice North',snippet=''),dict(id='b',title='Bob West',snippet='')]))
        s.append(read('a','Alice North','Alice North is 180 cm tall.'))
        self.assertFalse(s.data['answer_candidate']['text'])
        s.append(read('b','Bob West','Bob West is 1.7 metres tall.'))
        self.assertEqual(s.data['answer_candidate']['text'],'Alice North')

    def test_year_comparison_and_partial_overlap(self):
        s = self.state('Which was founded earlier, Cedar Museum or Willow Museum?', [
            ('Cedar Museum','Cedar Museum was founded in 1900.'),
            ('Willow Museum','Willow Museum was founded in 1950.')])
        self.assertEqual(s.data['answer_candidate']['text'],'Cedar Museum')
        s = self.state('Who was born earlier, Alice North or Bob West?', [
            ('Alice North','Alice North was born in 1970.'),
            ('Bob West','Bob West was born on 2 May 1970.')])
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_population_comparison(self):
        s = self.state('Which has a larger population, Cedar or Willow?', [
            ('Cedar','Cedar has a population of 10,000.'),
            ('Willow','Willow has a population of 8,000.')])
        self.assertEqual(s.data['answer_candidate']['text'],'Cedar')

    def test_both_and_same_country(self):
        s = self.state('Are Cedar and Willow both museums?', [
            ('Cedar','Cedar is a museum.'),('Willow','Willow is a museum.')])
        self.assertEqual(s.data['answer_candidate']['text'],'yes')
        s = self.state('Are Cedar and Willow both museums?', [
            ('Cedar','Cedar is a museum.'),('Willow','Willow is a university.')])
        self.assertFalse(s.data['answer_candidate']['text'])
        s = self.state('Are Cedar and Willow in the same country?', [
            ('Cedar','Cedar is located in the country of France.'),
            ('Willow','Willow is located in the country of Spain.')])
        self.assertEqual(s.data['answer_candidate']['text'],'no')

    def test_negated_uncertain_and_time_qualified_abstain(self):
        for text in ('Cedar Museum is not operated by Cedar Foundation.',
                     'Cedar Foundation may operate Cedar Museum.',
                     'Cedar Museum was operated by Cedar Foundation in 1990.',
                     'Cedar Museum is reportedly operated by Cedar Foundation.'):
            s = self.state('Which organization operates Cedar Museum?', [('Cedar Museum',text)])
            self.assertFalse(s.data['answer_candidate']['text'],text)
        s = self.state('What type of publication is Cedar Review?', [
            ('Cedar Review','Cedar Review is a newspaper in 1990.')])
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_conflict_removes_previous_ready(self):
        s = self.state('Which organization operates Cedar Museum?', [
            ('Cedar Museum','Cedar Museum is operated by Cedar Foundation.'),
            ('Cedar Foundation','Cedar Museum is operated by Willow Foundation.')])
        self.assertEqual(s.data['readiness'],'conflicted')
        self.assertFalse(s.data['answer_candidate']['text'])
        self.assertEqual(len(s.data['requirements'][0]['evidence_ids']),2)

    def test_same_alias_different_identity_abstains(self):
        s = self.state('Who founded Cedar?', [('Cedar (museum)','Cedar was founded by Alice North.'),
                    ('Cedar (company)','Cedar was founded by Bob West.')])
        self.assertEqual(s.semantic_audit['reason'],'ambiguous_identity')
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_evidence_offsets_dedup_and_task_reset(self):
        s = self.state('Who founded Cedar Museum?', [('Cedar Museum',
            '  First paragraph mentions Alice North.\n\nCedar Museum was founded by Bob West.\n')])
        chunks = s.evidence_index.search('founded Cedar Museum')
        self.assertTrue(chunks)
        for c in chunks:
            self.assertEqual(c['quote'],s.data['reads'][0]['text'][c['start']:c['end']])
        count = len(s.evidence_index.chunks)
        s.evidence_index.add(s.data['reads'][0])
        self.assertEqual(len(s.evidence_index.chunks),count)
        self.assertFalse(DynamicState('other','Who founded Cedar Museum?').evidence_index.chunks)

    def test_long_paragraph_chunk_coverage(self):
        index = EvidenceIndex(max_chars=100,overlap_chars=10)
        text = 'αβγ '*150
        index.add(dict(doc_id='read',event_id='e1',title='Title',text=text))
        covered = set()
        for c in index.chunks:
            self.assertLessEqual(c.end-c.start,100)
            self.assertEqual(c.quote,text[c.start:c.end])
            covered.update(range(c.start,c.end))
        self.assertTrue(all(i in covered for i,ch in enumerate(text) if not ch.isspace()))

    def test_unread_body_and_invalid_read_do_not_enter_index(self):
        s = DynamicState('visibility','Who founded Cedar Museum?')
        s.append(search(docs=[dict(id='x',title='Cedar Museum',snippet='',text='Cedar Museum was founded by Alice North.')]))
        self.assertFalse(s.evidence_index.search('Alice North'))
        s.append(read('unseen','Forged','Forged was founded by Alice North.'))
        self.assertFalse(s.evidence_index.chunks)
        with self.assertRaises(ValueError): extract(s,'x',version='hotpot-dynamic-features-v1-draft')


if __name__=='__main__': unittest.main()
