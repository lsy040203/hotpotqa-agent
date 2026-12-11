import json
import unittest

from .experience_retrieval import ExperienceIndex
from .short_guidance import ShortGuidance
from .evidence_state import DynamicState
from .test_evidence_state_features import search, read


def corpus():
    return [dict(task_id='public-other',goal='Who operates Cedar Museum?',
        initial_observation='Search for evidence.',steps=[
            search('Cedar Museum'),read(),
            dict(action='finish[HistoricalSecretAnswer]',observation='Answer submitted. Episode finished.')])]


class GuidanceTest(unittest.TestCase):
    def advisor(self):
        return ShortGuidance(ExperienceIndex(corpus(),{'public-other'}))

    def test_refresh_and_idempotence(self):
        s = DynamicState('current','Who operates Cedar Museum?'); a = self.advisor()
        a.render(s); self.assertEqual(len(a.refresh.audit),1)
        a.render(s); self.assertEqual(len(a.refresh.audit),1)
        s.append(search()); a.render(s)
        s.append(read()); a.render(s)
        self.assertIn('new_read',a.refresh.audit[-1]['reasons'])
        s.append(search()); a.render(s)
        s.append(search()); a.render(s)
        self.assertIn('no_progress',a.refresh.audit[-1]['reasons'])
        text = a.render(s)['text']
        self.assertIn('Recovery:',text)
        self.assertIn('Requested field:',text)
        self.assertIn('Missing:',text)

    def test_no_historical_answer_or_action_leaks(self):
        a = self.advisor(); s = DynamicState('current','Who operates Cedar Museum?')
        result = a.render(s)
        self.assertNotIn('HistoricalSecretAnswer',result['text'])
        self.assertNotIn('HistoricalSecretAnswer',str(a.refresh.index.rows))
        self.assertTrue(result['next_action'].startswith('search['))
        s.append(search(docs=[dict(id='current-id',title='Cedar Museum',snippet='Museum')]))
        result = a.render(s)
        self.assertEqual(result['next_action'],'read[current-id]')
        self.assertLessEqual(len(result['text']),1100)
        self.assertIn('hotpotqa_step',result['text'])

    def test_scope_and_same_task(self):
        with self.assertRaises(ValueError): ExperienceIndex(corpus(),{'train-elsewhere'})
        with self.assertRaises(ValueError): ExperienceIndex(corpus(),{'public-other'},scope='validation')
        index = ExperienceIndex(corpus(),{'public-other'})
        self.assertEqual(index.retrieve(DynamicState('public-other','Who operates Cedar Museum?')),[])

    def test_text_finish_and_ambiguous_identity(self):
        a = self.advisor(); s = DynamicState('current','Who operates Cedar Museum?')
        s.model_text('finish[Some answer]')
        result = a.render(s)
        self.assertIn('without submission',result['text'])
        self.assertEqual(s.data['submission'],'not_submitted')
        s.append(search(docs=[dict(id='x',title='Cedar (person)',snippet=''),dict(id='y',title='Cedar (organization)',snippet='')]))
        s.append(read('x','Cedar (person)','Cedar is a person.')); a.render(s)
        s.append(read('y','Cedar (organization)','Cedar is an organization.'))
        result = a.render(s)
        self.assertIn('identity_ambiguity',a.refresh.audit[-1]['reasons'])
        self.assertIn('disambiguate',result['text'])

    def test_comparison_slots_and_no_auto_submit(self):
        s = DynamicState('current','Are Cedar and Willow both museums?')
        self.assertEqual([r['subject'] for r in s.data['requirements']],['Cedar','Willow'])
        self.assertTrue(all(r['status']=='unknown' for r in s.data['requirements']))
        result = self.advisor().render(s)
        self.assertEqual(s.data['submission'],'not_submitted')
        self.assertFalse(result['next_action'].startswith('finish['))


if __name__ == '__main__':
    unittest.main()
