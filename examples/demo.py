import json
from fact_checker.checker import parse_claims, evaluate, checked_feedback
# Synthetic example only. No LLM call and no game was run.
claims = parse_claims({'claims':[
 {'text':'P0 added onions to the pot','metric':'onions_added','operator':'>=','threshold':1},
 {'text':'P0 delivered one soup','metric':'soups_delivered','operator':'==','threshold':1},
 {'text':'P0 demonstrated excellent teamwork','metric':None,'operator':None,'threshold':None}]})
checks = evaluate(claims, {'onions_added':0,'soups_delivered':1}, {'onions_added','soups_delivered'})
print(json.dumps({'data_type':'SYNTHETIC_DEMO_NOT_EXPERIMENTAL','checks':checks,
                  'checked_feedback':checked_feedback('',checks)}, indent=2))
