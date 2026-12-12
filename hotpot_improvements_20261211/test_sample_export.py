from copy import deepcopy
import unittest
from .sample_export import export_state, build_sidecars, assign_question_weights
from .prepare_pilot import freeze
from .evidence_state import DynamicState
from .test_evidence_state_features import search,read


class SampleExportTest(unittest.TestCase):
    def setup_group(self):
        s=DynamicState('train-task','Which organization operates Cedar Museum?')
        s.append(search())
        annotation=dict(task_id='train-task',answer='ReferenceOnly',support_titles=['Cedar Museum'],source='test independent oracle')
        return s,export_state(s),annotation

    def test_budget_availability_is_exported(self):
        s,exported,_=self.setup_group()
        self.assertEqual(exported['candidates'][0]['feature_available'][35:38],[True,False,False])
        s.set_budget(model_calls_remaining=50,seconds_remaining=250)
        self.assertEqual(export_state(s)['candidates'][0]['feature_available'][35:38],[True,True,True])

    def test_unknown_is_masked_and_gold_cannot_mutate_features(self):
        s,exported,annotation=self.setup_group(); before=deepcopy(exported)
        labels,group=build_sidecars(exported,annotation,question_split='train',allowed_ids={'train-task'})
        self.assertEqual(exported,before)
        self.assertEqual(export_state(s),before)
        self.assertNotIn('ReferenceOnly',str(exported))
        self.assertEqual(labels[0]['rank']['target'],2)
        self.assertIsNone(labels[1]['rank']['target'])
        self.assertTrue(labels[1]['rank']['mask'])
        self.assertFalse(group['eligible'])
        self.assertTrue(all(r['readiness_target']=='unknown' for r in labels))

    def test_verified_negative_enables_group_and_provenance_required(self):
        _,exported,annotation=self.setup_group()
        with self.assertRaises(ValueError):
            build_sidecars(exported,annotation,question_split='train',allowed_ids={'train-task'},reviews={'b':dict(target=0)})
        labels,group=build_sidecars(exported,annotation,question_split='train',allowed_ids={'train-task'},
            reviews={'b':dict(target=0,reason='Independent mismatch check',source='manual audit example')})
        self.assertTrue(group['eligible'])
        self.assertEqual(labels[1]['rank']['annotation_class'],'verified_negative')
        copies=[dict(group,state_id='second')]
        weights=assign_question_weights([group]+copies,labels)
        self.assertTrue(all(r['sample_weight']==.5 for r in weights))

    def test_split_version_group_and_oracle_mismatch_fail_closed(self):
        _,exported,annotation=self.setup_group()
        for split,allowed in [('dev',{'train-task'}),('train',{'different'})]:
            with self.assertRaises(ValueError): build_sidecars(exported,annotation,question_split=split,allowed_ids=allowed)
        wrong=deepcopy(exported); wrong['candidates']=wrong['candidates'][:1]
        with self.assertRaises(ValueError): build_sidecars(wrong,annotation,question_split='train',allowed_ids={'train-task'})
        wrong=dict(annotation,task_id='different')
        with self.assertRaises(ValueError): build_sidecars(exported,wrong,question_split='train',allowed_ids={'train-task'})

    def test_no_positive_group_does_not_inject_gold(self):
        _,exported,annotation=self.setup_group()
        annotation['support_titles']=['Not Discovered']
        labels,group=build_sidecars(exported,annotation,question_split='train',allowed_ids={'train-task'})
        self.assertEqual(len(labels),2)
        self.assertEqual(group['reason'],'no_annotated_support_retrieved')
        self.assertTrue(all(r['rank']['mask'] for r in labels))

    def test_pilot_is_seeded_stratified_train_only(self):
        rows=[dict(task_id=f'train/{i}',original_id=str(i),source_split='train',experiment_split='train',
                   type='bridge' if i<6 else 'comparison',level='easy',question='Q') for i in range(12)]
        one=freeze(rows,[],set(),6,20261211)
        self.assertEqual(one,freeze(list(reversed(rows)),[],set(),6,20261211))
        self.assertEqual(one['strata'],{'bridge/easy':3,'comparison/easy':3})
        with self.assertRaises(ValueError): freeze(rows,[dict(original_id='0')],set(),6)
        wrong=deepcopy(rows); wrong[0]['answer']='leaked'
        with self.assertRaises(ValueError): freeze(wrong,[],set(),6)


if __name__=='__main__': unittest.main()
