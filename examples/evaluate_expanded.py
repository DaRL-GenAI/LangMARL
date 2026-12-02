"""Evaluate the Case 3 checker on 40 controlled feedback examples.
Run from the LangMARL repository root: python3 -m examples.evaluate_expanded
"""
import csv
import json
import os
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from openai import OpenAI
from fact_checker.checker import check_agent

MODEL = os.getenv('CASE3_MODEL', 'qwen38-27b')
BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://openai.rc.asu.edu/v1')
DATA = Path('fact_checker/evaluation/expanded_cases.json')
OUT = Path('results/case3/expanded')


def normalize(s):
    return ' '.join(''.join(c.lower() if c.isalnum() else ' ' for c in s).split())


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def match_checks(gold, predicted):
    """One-to-one greedy text matching. Inspect mismatches manually."""
    remaining = set(range(len(predicted)))
    matches = []
    for g in gold:
        if not remaining:
            matches.append((g, None, None))
            continue
        idx = max(remaining, key=lambda i: similarity(g['text'], str(predicted[i].get('text', ''))))
        score = similarity(g['text'], str(predicted[idx].get('text', '')))
        if score < 0.35:
            matches.append((g, None, None))
        else:
            matches.append((g, predicted[idx], idx))
            remaining.remove(idx)
    return matches, remaining


def main():
    if not os.getenv('OPENAI_API_KEY'):
        raise SystemExit('OPENAI_API_KEY is missing')
    cases = json.loads(DATA.read_text(encoding='utf-8'))
    OUT.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=BASE_URL)
    rows = []
    failures = []
    with (OUT / 'predictions.jsonl').open('w', encoding='utf-8') as log:
        for n, case in enumerate(cases, 1):
            print(f"[{n}/{len(cases)}] {case['id']} ({case['category']})", flush=True)
            try:
                result = check_agent(
                    client=client, model=MODEL, agent='agent_0',
                    original_feedback=case['feedback'], counts=case['counts'],
                    complete_metrics=set(case['complete_metrics']))
                checks = result.get('checks', [])
                if not isinstance(checks, list):
                    raise ValueError('Checker result checks is not a list')
                log.write(json.dumps({'id': case['id'], 'model': MODEL, 'result': result}, default=str) + '\n')
                matches, extras = match_checks(case['gold_claims'], checks)
                for j, (gold, pred, idx) in enumerate(matches, 1):
                    label = str(pred.get('status', 'Invalid')) if pred is not None else 'MissingClaim'
                    rows.append(dict(case_id=case['id'], category=case['category'], claim_number=j,
                                     gold_text=gold['text'], gold=gold['status'], predicted=label,
                                     predicted_text=str(pred.get('text', '')) if pred else '',
                                     correct=label==gold['status'], matched=pred is not None))
                for idx in sorted(extras):
                    rows.append(dict(case_id=case['id'], category=case['category'], claim_number='extra',
                                     gold_text='', gold='ExtraClaim', predicted=str(checks[idx].get('status','Invalid')),
                                     predicted_text=str(checks[idx].get('text','')), correct=False, matched=False))
            except Exception as exc:
                failures.append({'case_id': case['id'], 'error': f'{type(exc).__name__}: {exc}'})
                log.write(json.dumps({'id':case['id'], 'error':f'{type(exc).__name__}: {exc}'})+'\n')
                for j,gold in enumerate(case['gold_claims'],1):
                    rows.append(dict(case_id=case['id'],category=case['category'],claim_number=j,
                                     gold_text=gold['text'],gold=gold['status'],predicted='APIError',
                                     predicted_text='',correct=False,matched=False))
            log.flush()
            time.sleep(0.1)

    columns = ['case_id','category','claim_number','gold_text','gold','predicted','predicted_text','correct','matched']
    with (OUT/'claim_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    with (OUT/'errors.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows([r for r in rows if not r['correct']])
    gold_rows=[r for r in rows if r['gold']!='ExtraClaim']
    correct=sum(r['correct'] for r in gold_rows)
    supported=[r for r in gold_rows if r['gold']=='Supported']
    false_removals=sum(r['predicted']!='Supported' for r in supported)
    missing=sum(r['predicted']=='MissingClaim' for r in gold_rows)
    extras=sum(r['gold']=='ExtraClaim' for r in rows)
    summary={
        'model':MODEL,'dataset':'synthetic controlled evidence',
        'cases':len(cases),'gold_claims':len(gold_rows),'correct_claims':correct,
        'claim_accuracy':correct/len(gold_rows) if gold_rows else None,
        'supported_claims':len(supported),'false_removals':false_removals,
        'false_removal_rate':false_removals/len(supported) if supported else None,
        'missing_claims':missing,'extra_claims':extras,'api_failures':failures,
        'by_category':{}
    }
    for cat in sorted({r['category'] for r in gold_rows}):
        rr=[r for r in gold_rows if r['category']==cat]
        summary['by_category'][cat]={'claims':len(rr),'correct':sum(r['correct'] for r in rr)}
    for label in ('Supported','Contradicted','Unclear'):
        tp=sum(r['gold']==label and r['predicted']==label for r in gold_rows)
        fp=sum(r['gold']!=label and r['predicted']==label for r in gold_rows)
        fn=sum(r['gold']==label and r['predicted']!=label for r in gold_rows)
        summary[label.lower()+'_precision']=tp/(tp+fp) if tp+fp else None
        summary[label.lower()+'_recall']=tp/(tp+fn) if tp+fn else None
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\nSUMMARY\n'+json.dumps(summary,indent=2))
    print('\nInspect errors.csv and predictions.jsonl; automatic text matching needs manual review.')

if __name__=='__main__':
    main()
