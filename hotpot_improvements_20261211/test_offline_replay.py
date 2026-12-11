import ast
import json
from pathlib import Path
import sys
import unittest

from .offline_replay import normalize_step, check_invariants, DEFAULT
from .evidence_state import DynamicState, effective_terms
from .test_evidence_state_features import search, read, ROOT


class ReplayTest(unittest.TestCase):
    def test_missing_validity_is_explicit(self):
        source = search(); source.pop('valid')
        source.update(score=1,success=True,gold_answer='secret')
        normalized,inferred=normalize_step(source)
        self.assertTrue(inferred)
        self.assertEqual(set(normalized),{'action','observation','valid'})
        s=DynamicState('replay','Which organization operates Cedar Museum?')
        s.append(normalized); check_invariants(s)
        invalid=dict(action='finish[Anything]',observation='finish[Anything]')
        self.assertFalse(normalize_step(invalid)[0]['valid'])

    def test_source_forgery_rejected(self):
        s=DynamicState('replay','Which organization operates Cedar Museum?')
        s.append(search()); s.append(read())
        check_invariants(s)
        s.data['entities'][0]['sources'][0]['quote']='forged'
        with self.assertRaises(AssertionError): check_invariants(s)

    def test_query_preprocessing_matches_official_source(self):
        path=ROOT/'official-source/wsdm2027-cup.github.io-main/starter-kit/environments/hotpotqa.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Adapter')
        perform=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='perform')
        branch=next(n for n in perform.body if isinstance(n,ast.If) and ast.unparse(n.test)=="operation == 'search'")
        statements=ast.Module(body=branch.body[:3],type_ignores=[])
        code=compile(statements,str(path),'exec')
        import re
        cases=['the a','Café cafe CEDAR_Museum',' '.join(['the']*40+['cutoff']),'!!!','A_B a_b the a','museum Cedar Cedar']
        for value in cases:
            ns=dict(value=value,re=re); exec(code,ns)
            self.assertEqual(effective_terms(value),ns['tokens'])

    def test_official_planning_adapter(self):
        starter=ROOT/'official-source/wsdm2027-cup.github.io-main/starter-kit'
        sys.path.insert(0,str(starter))
        try:
            from algorithms.base import PlanningInput, Guidance
            from .planning_adapter import DynamicHotpot
            with DEFAULT.open(encoding='utf-8') as f:
                corpus=[json.loads(next(f)) for _ in range(3)]
            method=DynamicHotpot()
            initial=PlanningInput('new-task','Who operates Cedar Museum?','',(),(),domain='hotpotqa')
            method.reset(initial,corpus)
            first=method.get_guidance(initial)
            self.assertIsInstance(first,Guidance)
            after=PlanningInput(initial.task_id,initial.goal,search()['observation'],('read[a]','read[b]'),(search(),),domain='hotpotqa')
            result=method.get_guidance(after)
            self.assertIn('read[',result.text)
            self.assertEqual(method.get_guidance(after),result)
            reset=PlanningInput('second-task',initial.goal,'',(),(),domain='hotpotqa')
            method.reset(reset,corpus)
            self.assertFalse(method.runtime.data['candidates'])
            self.assertFalse(method.runtime.data['reads'])
        finally:
            sys.path.remove(str(starter))


if __name__=='__main__':
    unittest.main()
