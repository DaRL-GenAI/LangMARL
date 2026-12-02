"""Case 3: LLM translates claims to safe declarative checks; Python evaluates them.
No generated Python code is ever executed.
"""
import json
from dataclasses import dataclass, asdict
from typing import Callable

ALLOWED_METRICS = {'onions_added','soups_delivered','soups_picked_up','useful_handoffs','pot_fill_events','redundant_pickups'}
ALLOWED_OPS = {'>', '>=', '==', '<=', '<'}

@dataclass
class Claim:
    text: str
    metric: str | None = None
    operator: str | None = None
    threshold: int | None = None


def parse_claims(payload):
    """Validate JSON emitted by LLM. Invalid claims are Unclear, not executable."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get('claims'), list):
        raise ValueError('Expected {"claims": [...]}')
    out = []
    for item in payload['claims'][:30]:
        if not isinstance(item, dict):
            continue
        metric, op, threshold = item.get('metric'), item.get('operator'), item.get('threshold')
        if metric not in ALLOWED_METRICS or op not in ALLOWED_OPS or type(threshold) is not int or threshold < 0:
            metric, op, threshold = None, None, None
        out.append(Claim(str(item.get('text',''))[:500], metric, op, threshold))
    return out


def evaluate(claims, event_counts, complete_metrics=None):
    """Only return Contradicted when relevant telemetry is known complete."""
    complete_metrics = set(complete_metrics or [])
    results = []
    for claim in claims:
        status, actual = 'Unclear', None
        if claim.metric in complete_metrics and claim.metric in event_counts:
            actual = event_counts[claim.metric]
            if type(actual) is int and actual >= 0:
                target = claim.threshold
                op = claim.operator
                valid = {'>':actual > target, '>=':actual >= target, '==':actual == target,
                         '<=':actual <= target, '<':actual < target}[op]
                status = 'Supported' if valid else 'Contradicted'
        results.append({**asdict(claim), 'actual':actual, 'status':status})
    return results


def checked_feedback(original, checks):
    """Create explicit evidence notes. Original text is not forwarded unfiltered."""
    notes = []
    for c in checks:
        if c['status'] == 'Supported':
            notes.append(f"SUPPORTED: {c['text']} (observed {c['metric']}={c['actual']}).")
        elif c['status'] == 'Contradicted':
            notes.append(f"CONTRADICTED: {c['text']} (observed {c['metric']}={c['actual']}; do not reinforce this claim).")
        else:
            notes.append(f"UNCLEAR / UNVERIFIED: {c['text']} (do not treat as positive evidence).")
    return '\n'.join(notes) if notes else 'No verifiable positive contribution claims extracted; do not infer positive credit.'


PROMPT = '''You are a claim-to-check translator, NOT a fact judge. Extract EVERY positive factual contribution claim about {agent} from the critic text. Return ONLY JSON of form {{"claims":[{{"text":"exact claim", "metric":"onions_added", "operator":">=", "threshold":1}}]}}. Use metric null, operator null, threshold null for vague/unverifiable claims. Only allowed metrics: {metrics}. Operators: >, >=, ==, <=, <. Never invent metrics. If a claim asserts a specific quantity, use == with that quantity; for "at least" use >=. Preserve exact agent attribution. Do not extract claims about other agents. Critic text: {feedback}'''


def llm_translate(client, model, agent, feedback):
    prompt = PROMPT.format(agent=agent, metrics=', '.join(sorted(ALLOWED_METRICS)), feedback=feedback)
    resp = client.chat.completions.create(model=model, messages=[{'role':'user','content':prompt}], temperature=0)
    content = resp.choices[0].message.content.strip()
    if content.startswith('```'):
        content = content.split('\n',1)[1].rsplit('```',1)[0]
    return parse_claims(content)


def check_agent(client, model, agent, original_feedback, counts, complete_metrics):
    claims = llm_translate(client, model, agent, original_feedback)
    checks = evaluate(claims, counts, complete_metrics)
    return {'agent':agent, 'original_feedback':original_feedback,
            'checks':checks, 'checked_feedback':checked_feedback(original_feedback, checks)}
