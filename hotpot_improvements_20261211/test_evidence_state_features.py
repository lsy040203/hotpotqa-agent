"""Protocol and temporal-boundary checks; these do not measure QA accuracy."""
import copy
import json
from pathlib import Path
import unittest

from .dynamic_features import extract
from .evidence_state import DynamicState, effective_terms, signature

ROOT = Path(__file__).resolve().parents[1]


def search(query='Cedar Museum', docs=None):
    if docs is None:
        docs = [dict(id='a', title='Cedar Museum', snippet='Cedar Foundation operates Cedar Museum.'),
                dict(id='b', title='Cedar Foundation', snippet='A regional foundation.')]
    return dict(action=f'search[{query}]', valid=True, observation=json.dumps(docs))


def read(cid='a', title='Cedar Museum', text='Cedar Museum was founded by Cedar Foundation.'):
    return dict(action=f'read[{cid}]', valid=True,
                observation=json.dumps(dict(id=cid, title=title, text=text)))


class StateFeaturesTest(unittest.TestCase):
    def state(self):
        return DynamicState('local-check', 'Which organization operates Cedar Museum?')

    def test_schema_and_sources(self):
        from jsonschema import Draft202012Validator
        import importlib.util
        path = ROOT/'experiments/hotpot_state_design_20261211/verify_artifacts.py'
        # Reuse source-span semantics without importing split-building dependencies.
        import ast
        tree = ast.parse(path.read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'check_runtime_semantics')
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
        s = self.state()
        s.append(search()); s.append(read())
        Draft202012Validator(json.loads((path.parent/'state.schema.json').read_text())).validate(s.snapshot())
        ns['check_runtime_semantics'](s.snapshot())
        self.assertTrue(s.data['entities'])
        self.assertTrue(s.data['relations'])
        self.assertEqual(s.data['readiness'], 'needs_evidence')

    def test_prefix_and_idempotence(self):
        s = self.state()
        history = [search(), read()]
        s.sync(history[:1]); before = s.snapshot(); features = extract(s,'b')
        s.sync(history[:1]); self.assertEqual(before,s.snapshot())
        other = self.state(); other.sync(history[:1])
        self.assertEqual(features,extract(other,'b'))
        s.sync(history)
        self.assertEqual(len(s.data['reads']),1)
        with self.assertRaises(ValueError): s.sync(history[:1])
        self.assertNotEqual(features, extract(s,'b'))

    def test_illegal_read_and_mismatched_id(self):
        s = self.state(); s.append(read())
        self.assertFalse(s.data['reads']); self.assertFalse(s.data['entities'])
        self.assertEqual(s.data['events'][-1]['outcome'],'error')
        s.append(search())
        wrong = read(); wrong['observation'] = read('b')['observation']
        s.append(wrong); self.assertFalse(s.data['reads'])
        with self.assertRaises(ValueError): extract(s, 'unknown')

    def test_dedup_and_unbounded_multi_read(self):
        s = self.state()
        docs = [dict(id=str(i), title=f'Document {i}', snippet='Cedar Museum') for i in range(5)]
        s.append(search(docs=docs))
        for i in range(4): s.append(read(str(i), f'Document {i}', f'Document {i} mentions Cedar Museum.'))
        s.append(read('0','Document 0','This conflicting repeat must not replace earlier text.'))
        self.assertEqual(len(s.data['reads']),4)
        self.assertIn('repeat_read', s.diagnostics[-1]['flags'])
        self.assertTrue(s.data['reads'][0]['text'].startswith('Document 0'))
        self.assertEqual(len(extract(s,'4')),40)
        with self.assertRaises(ValueError): extract(s,'0')
        self.assertEqual(s.data['readiness'],'needs_evidence')

    def test_official_query_semantics(self):
        self.assertEqual(effective_terms('the a'), ['the','a'])
        self.assertEqual(effective_terms('THE Cedar_Museum café'), ['cedar_museum','café'])
        self.assertNotEqual(signature('café'),signature('cafe'))
        self.assertEqual(signature('Cedar museum'),signature('museum Cedar'))
        self.assertNotIn('after_cutoff', effective_terms(' '.join(['the']*40+['after_cutoff'])))
        s = self.state(); s.append(search()); s.append(search('Museum Cedar'))
        self.assertIn('repeat_query',s.diagnostics[-1]['flags'])
        s.append(search('Museum Cedar'))
        self.assertIn('stalled',s.diagnostics[-1]['flags'])
        self.assertEqual(extract(s,'b')[33],0.2)

    def test_only_whitelisted_inputs(self):
        s = self.state(); item = search()
        payload = json.loads(item['observation']); payload[1]['text'] = 'Future unread secret body'
        item['observation'] = json.dumps(payload); item['gold_answer'] = 'secret'
        s.append(item)
        other = self.state(); other.append(search())
        self.assertEqual(s.snapshot(),other.snapshot())
        self.assertEqual(extract(s,'b'),extract(other,'b'))
        with self.assertRaises(ValueError): extract(s,'b',version='article19')

    def test_submission_requires_acknowledged_tool(self):
        s = self.state(); s.model_text('finish[Foundation]')
        self.assertEqual(s.data['submission'],'not_submitted')
        s.append(dict(action='finish[Foundation]',valid=False,observation='invalid'))
        self.assertEqual(s.data['submission'],'not_submitted')
        s.append(dict(action='finish[Foundation]',valid=True,observation='not acknowledged'))
        self.assertEqual(s.data['submission'],'not_submitted')
        s.append(dict(action='finish[Foundation]',valid=True,observation='Answer submitted. Episode finished.'))
        self.assertEqual(s.data['submission'],'submitted')

    def test_simple_category_and_conflict(self):
        s = DynamicState('local-check','What type of publication is Northstar Review?')
        s.append(search(docs=[dict(id=str(i),title='Northstar Review',snippet='') for i in range(2)]))
        s.append(read('0','Northstar Review','Northstar Review is a quarterly magazine.'))
        self.assertEqual(s.data['answer_candidate']['text'],'magazine')
        self.assertEqual(s.data['readiness'],'candidate_ready')
        s.append(read('1','Northstar Review','Northstar Review is a newspaper.'))
        self.assertEqual(s.data['readiness'],'conflicted')
        self.assertFalse(s.data['answer_candidate']['text'])

    def test_budget_and_numeric_contract(self):
        s = self.state(); s.append(search())
        s.set_budget(actions_remaining=30,model_calls_remaining=20,seconds_remaining=150)
        v = extract(s,'b')
        self.assertEqual(v[35:38],[0.6,0.4,0.5])
        self.assertEqual(v[9:12],[0.5,0.5,0.1])
        self.assertTrue(all(0 <= f <= 1 for f in v))
        with self.assertRaises(ValueError): s.set_budget(seconds_remaining=float('nan'))
        with self.assertRaises(ValueError): s.set_budget(model_calls_remaining=1.5)

    def test_all_40_values_in_contract_order(self):
        s = DynamicState('numeric-fixture','Alpha Beta?')
        s.append(search('Alpha Beta',docs=[dict(id='r',title='Alpha',snippet=''),
            dict(id='c',title='Alpha Beta',snippet='Alpha Gamma')]))
        s.append(read('r','Alpha','Alpha Gamma'))
        expected = [1,1/3,1,1/3,1,.5,1,.5,1,.5,.5,.1,.02,.05,.02,
                    0,0,1,.5,.5,2/3,2/3,1,1,0,1,0,1/3,.02,.002,1,0,1,0,0,.96,0,0,0,0]
        self.assertEqual(len(expected),40)
        for i,(actual,want) in enumerate(zip(extract(s,'c'),expected)):
            self.assertAlmostEqual(actual,want,msg=f'feature index {i}')


if __name__ == '__main__':
    unittest.main()
