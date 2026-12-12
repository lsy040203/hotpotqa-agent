import unittest
from .experience_retrieval import ExperienceIndex, ExperienceRefresh, reciprocal_rank_fusion
from .short_guidance import ShortGuidance
from .query_planner import proposals
from .evidence_state import DynamicState, signature
from .test_evidence_state_features import search, read


def historical(task_id,goal,observation):
    return dict(task_id=task_id,goal=goal,initial_observation=observation,steps=[
        dict(action='search[historical query]',observation='[]'),
        dict(action='read[historical-id]',observation='historical observation'),
        dict(action='finish[HistoricalSecret]',observation='Answer submitted. Episode finished.')])


class RetrievalGuidanceV2Test(unittest.TestCase):
    def index(self):
        rows = [historical('other-a','Who founded Cedar Museum?','Cedar Museum founder Alice North'),
                historical('other-b','Which university did a writer attend?','Alice North university education')]
        return ExperienceIndex(rows,{r['task_id'] for r in rows})

    def test_rrf_uses_ranks_not_raw_score_scale(self):
        fused = reciprocal_rank_fusion(dict(task=[(0,999999),(1,1)],state=[(1,.01),(2,.009)]))
        self.assertAlmostEqual(fused[1]['score'],1/62+1/61)
        self.assertGreater(fused[1]['score'],fused[0]['score'])
        self.assertEqual(fused[1]['view_ranks'],dict(task=2,state=1))
        with self.assertRaises(ValueError): reciprocal_rank_fusion(dict(task=[(0,1),(0,1)]))

    def test_views_and_provenance_change_with_grounded_state(self):
        index = self.index()
        s = DynamicState('current','Which university did the author of Cedar Book attend?')
        initial=index.queries(s)
        s.append(search(docs=[dict(id='a',title='Cedar Book',snippet='')]))
        s.append(read('a','Cedar Book','Cedar Book was written by Alice North.'))
        after=index.queries(s)
        self.assertEqual(initial['task'],after['task'])
        self.assertNotEqual(initial['state'],after['state'])
        refs=index.retrieve(s)
        self.assertTrue(refs)
        for r in refs:
            self.assertAlmostEqual(r['score'],sum(1/(60+n) for n in r['view_ranks'].values()))
            self.assertTrue(set(r['view_ranks'])<= {'task','state'})
            self.assertNotIn('HistoricalSecret',str(r))

    def test_reference_dedup_and_scope(self):
        rows=[historical(f'public-{i}','Who founded Cedar Museum?','Cedar Museum founder') for i in range(8)]
        index=ExperienceIndex(rows,{r['task_id'] for r in rows})
        refs=index.retrieve(DynamicState('public-0','Who founded Cedar Museum?'))
        self.assertEqual(len(refs),5)
        self.assertEqual(len({r['task_id'] for r in refs}),5)
        self.assertNotIn('public-0',{r['task_id'] for r in refs})

    def test_refresh_stall_buckets_and_copy_isolation(self):
        s=DynamicState('current','Who founded Cedar Museum?')
        refresh=ExperienceRefresh(self.index())
        refresh.update(s)
        s.append(search()); refresh.update(s)
        s.append(search()); refresh.update(s)
        s.append(search()); returned=refresh.update(s)
        self.assertIn('no_progress',refresh.audit[-1]['reasons'])
        n=len(refresh.audit)
        s.append(search()); refresh.update(s)
        self.assertEqual(len(refresh.audit),n)
        if returned:
            returned[0]['view_ranks']['fake']=99
            self.assertNotIn('fake',refresh.update(s)[0]['view_ranks'])

    def test_query_follows_bound_bridge_and_deduplicates(self):
        s=DynamicState('current','Which university did the author of Cedar Book attend?')
        s.append(search(docs=[dict(id='a',title='Cedar Book',snippet='')]))
        s.append(read('a','Cedar Book','Cedar Book was written by Alice North.'))
        query=proposals(s)[0]
        self.assertIn('Alice North',query['query'])
        self.assertIn('university',query['query'])
        self.assertEqual(query['requirement_id'],'req2')
        self.assertTrue(query['evidence_ids'])
        s.append(search(query['query'],docs=[]))
        self.assertNotIn(signature(query['query']),[signature(r['query']) for r in proposals(s)])

    def test_guidance_bound_skills_action_and_evidence(self):
        s=DynamicState('current','Which university did the author of Cedar Book attend?')
        s.append(search(docs=[dict(id='a',title='Cedar Book',snippet='')]))
        s.append(read('a','Cedar Book','Cedar Book was written by Alice North.'))
        advisor=ShortGuidance(self.index(),max_chars=500)
        result=advisor.render(s)
        self.assertLessEqual(len(result['text']),500)
        self.assertLessEqual(len(result['selected_skill_ids']),3)
        self.assertIn('Alice North',result['next_action'])
        self.assertEqual(result,advisor.render(s))
        for c in result['evidence']:
            self.assertEqual(c['quote'],s.data['reads'][0]['text'][c['start']:c['end']])

    def test_long_ids_are_not_truncated_into_actions(self):
        s=DynamicState('current','Who founded Cedar Museum?')
        long_id='x'*2000
        s.append(search(docs=[dict(id=long_id,title='Cedar Museum',snippet='founder')]))
        result=ShortGuidance(self.index(),max_chars=400).render(s)
        self.assertLessEqual(len(result['text']),400)
        self.assertIsNone(result['next_action'])
        self.assertNotIn('read[x',result['text'])

    def test_invalid_read_does_not_supply_evidence_or_historical_ids(self):
        s=DynamicState('current','Who founded Cedar Museum?')
        s.append(read('historical-id','Cedar Museum','Cedar Museum was founded by HistoricalSecret.'))
        result=ShortGuidance(self.index()).render(s)
        self.assertFalse(result['evidence'])
        self.assertNotIn('HistoricalSecret',result['text'])
        self.assertNotIn('historical-id',result['next_action'])


if __name__=='__main__': unittest.main()
