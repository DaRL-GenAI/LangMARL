import unittest
from fact_checker.checker import parse_claims, evaluate, checked_feedback

class TestChecker(unittest.TestCase):
    def test_true_false_unknown(self):
        claims = parse_claims({'claims':[
            {'text':'P0 added onion','metric':'onions_added','operator':'>=','threshold':1},
            {'text':'P0 delivered soup','metric':'soups_delivered','operator':'>=','threshold':1},
            {'text':'P0 had great teamwork','metric':None,'operator':None,'threshold':None}]})
        result = evaluate(claims, {'onions_added':0,'soups_delivered':2}, {'onions_added','soups_delivered'})
        self.assertEqual([x['status'] for x in result], ['Contradicted','Supported','Unclear'])
        self.assertIn('CONTRADICTED', checked_feedback('',result))
    def test_missing_is_unclear(self):
        c = parse_claims({'claims':[{'text':'delivered','metric':'soups_delivered','operator':'>=','threshold':1}]})
        self.assertEqual(evaluate(c, {'soups_delivered':0}, set())[0]['status'], 'Unclear')
    def test_reject_unsafe(self):
        c = parse_claims({'claims':[{'text':'hack','metric':'__import__','operator':'>=','threshold':1}]})
        self.assertEqual(c[0].metric, None)

if __name__ == '__main__': unittest.main()
