"""Scoped question decomposition based on train-only pilot failure modes.

Fixtures test explicit entailment and abstention; they are not training labels.
"""
import unittest
from .evidence_state import DynamicState
from .query_planner import proposals
from .sample_export import export_state, build_sidecars
from .test_evidence_state_features import search, read
from . import test_semantics_evidence as evidence_tests


class ScopedSemanticsTest(unittest.TestCase):
    state = evidence_tests.SemanticsEvidenceTest.state

    def test_year_identity_and_additional_profile_remain_required(self):
        q = ('The 1905 Cedar football team represented Cedar College in the 1905 college football season, '
             'in their third year, they were under which head coach, and was an athletic director?')
        s = self.state(q, [('1913 Cedar football team',
            'In their third year under head coach Bob West, the team won seven games.')])
        self.assertEqual(s.data['requirements'][0]['subject'],'1905 Cedar football team')
        self.assertEqual(s.data['requirements'][0]['status'],'unknown')
        s.append(search(docs=[dict(id='a',title='1905 Cedar football team',snippet='')]))
        s.append(read('a','1905 Cedar football team',
            'In their third year under head coach Alice North, the team won seven games.'))
        self.assertEqual(s.data['requirements'][0]['status'],'supported')
        self.assertEqual(s.data['requirements'][1]['subject'],'Alice North')
        self.assertEqual(s.data['requirements'][1]['status'],'unknown')
        self.assertFalse(s.data['answer_candidate']['text'])
        self.assertFalse(s.semantic_audit['answer_rule_supported'])

    def test_intersection_list_does_not_prove_after_order(self):
        s = self.state('What interstate does Interstate 15 cross after Butte, Montana?',
            [('Interstate 15','Interstate 15 intersects Interstate 90 and Interstate 115.')])
        req = s.data['requirements'][0]
        self.assertEqual(req['subject'],'Interstate 15')
        self.assertEqual(req['predicate'],'crosses after Butte, Montana')
        self.assertEqual(req['status'],'unknown')
        self.assertIn('Butte',proposals(s)[0]['query'])
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_river_type_and_subject_direction(self):
        q = 'What river is close to the Cedar Bridge?'
        for title,text in [('Cedar Bridge','Cedar Bridge is close to Willow Town.'),
                           ('Other Bridge','Other Bridge is near Willow River.')]:
            s = self.state(q,[(title,text)])
            self.assertFalse(s.data['answer_candidate']['text'])
        s = self.state(q,[('Cedar Bridge','Cedar Bridge is near the Willow River.')])
        self.assertEqual(s.data['answer_candidate']['text'],'Willow River')

    def test_occupation_list_is_positive_attribute_not_exclusive_choice(self):
        s = self.state('Which of these film directors was also an actor: Alice North or Bob West?',[
            ('Alice North','Alice North (born September 10, 1954) is an American film director, screenwriter, actor, and cinematographer.'),
            ('Bob West','Bob West is a French film director.')])
        self.assertEqual([r['status'] for r in s.data['requirements']],['supported','unknown'])
        self.assertFalse(s.data['answer_candidate']['text'])
        self.assertNotEqual(s.data['readiness'],'conflicted')
        self.assertTrue(any(r['predicate']=='entity_type/actor' for r in s.data['relations']))

    def test_neonatal_count_not_total_patients_or_beds(self):
        q = 'Which hospital serves more neonatal patients, Cedar Hospital or Willow Hospital?'
        s = self.state(q,[('Cedar Hospital','Cedar Hospital serves 150,000 military personnel.'),
            ('Willow Hospital','Willow Hospital has 926 beds. Willow Hospital serves neonatal patients.')])
        self.assertEqual([r['predicate'] for r in s.data['requirements']],['neonatal_patient_count']*2)
        self.assertTrue(all(r['status']=='unknown' for r in s.data['requirements']))
        self.assertFalse(s.data['answer_candidate']['text'])
        s = self.state(q,[('Cedar Hospital','Cedar Hospital serves 300 neonatal patients.'),
                         ('Willow Hospital','Willow Hospital serves 200 neonatal patients.')])
        self.assertEqual(s.data['answer_candidate']['text'],'Cedar Hospital')

    def test_count_qualifiers_conflict_or_abstain(self):
        q = 'Which hospital serves more neonatal patients, Cedar Hospital or Willow Hospital?'
        for text in ('Cedar Hospital serves 300 neonatal patients annually.',
                     'Cedar Hospital serves 300 neonatal patients in 2005.',
                     'Cedar Hospital serves approximately 300 neonatal patients.'):
            s = self.state(q,[('Cedar Hospital',text)])
            self.assertEqual(s.data['requirements'][0]['status'],'unknown')
        s = self.state(q,[('Cedar Hospital','Cedar Hospital serves 300 neonatal patients. Cedar Hospital serves 200 neonatal patients.')])
        self.assertEqual(s.data['readiness'],'conflicted')

    def test_malformed_function_question_preserves_measure(self):
        q = 'Which of the device has the highest number of different functionsCedar Machine or  Willow ICON'
        s = self.state(q,[('Cedar Machine','Cedar Machine has 20 buttons.'),
                         ('Willow ICON','Willow ICON has 10 different functions.')])
        self.assertEqual([r['subject'] for r in s.data['requirements']],['Cedar Machine','Willow ICON'])
        self.assertEqual([r['status'] for r in s.data['requirements']],['unknown','supported'])
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_semantic_version_mismatch_rejected(self):
        s = DynamicState('train-task','Who founded Cedar Museum?'); s.append(search())
        exported = export_state(s); exported['semantic_version']='hotpot-semantic-rules-v2'
        with self.assertRaises(ValueError):
            build_sidecars(exported,dict(task_id='train-task',answer='X',support_titles=['Cedar Museum']),
                           question_split='train',allowed_ids={'train-task'})


if __name__ == '__main__':
    unittest.main()
