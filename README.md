## Case 3 — Fact-Checker: Reproduce the Controlled Evaluation

### What the checker does

The fact-checker converts positive claims in critic feedback into structured conditions (`metric`, `operator`, `threshold`), then evaluates those conditions against supplied event counts. Each claim is marked **Supported**, **Contradicted**, or **Unclear**. For example, if the critic says Agent 0 added an onion but the supplied count is zero, that claim is **Contradicted**. The controlled tests use synthetic event evidence, **not game-derived event logs**.

### Files required

Run the commands below from the repository root (`LangMARL/`). The Case 3 contribution should include:

```text
fact_checker/checker.py
fact_checker/evaluation_cases.json
fact_checker/evaluation/expanded_cases.json
examples/run_fact_checker.py
examples/evaluate_fact_checker.py
examples/evaluate_expanded.py
tests/test_checker.py
```

The project may also include `fact_checker/integration.py`, `fact_checker/audit.py`, `fact_checker/events.py`, and `tests/test_case3_integration.py` / `tests/test_case3_events.py`. These support integration and safety checks but are not necessary for the standalone API-backed evaluation commands below. Ensure the dataset and runner files are committed; generated output files are optional for reproduction.

### 1. Install the API client

Use the Python environment described in the main README, then install the OpenAI-compatible client if needed:

```bash
python3 -m pip install openai
```

### 2. Configure ASU API access

Obtain an **authorized** ASU Research Computing API key with access to `qwen38-27b`. In a macOS/Linux terminal:

```bash
read -rs OPENAI_API_KEY
# Paste the key and press Enter; it will not be echoed.
export OPENAI_API_KEY
export OPENAI_BASE_URL="https://openai.rc.asu.edu/v1"
```

Check configuration without displaying the secret:

```bash
python3 -c "import os; print('Key set:', bool(os.getenv('OPENAI_API_KEY'))); print('Endpoint:', os.getenv('OPENAI_BASE_URL'))"
```

Do **not** commit credentials or include them in submitted outputs. The standalone runners use `qwen38-27b`; changing `configs/overcooked/cramped_room_case3.json` alone does not change these scripts' model setting.

### 3. Run the tests

```bash
python3 -m unittest discover -s tests -p 'test_checker.py' -v
python3 -m unittest discover -s tests -p 'test_case3_integration.py' -v
python3 -m unittest discover -s tests -p 'test_case3_events.py' -v
```

The second and third commands apply if those test files are included. Passing these tests validates isolated checker and routing behavior, **not** an end-to-end Overcooked learning experiment.

### 4. Reproduce the API-backed demonstration

```bash
python3 -m examples.run_fact_checker
python3 -m json.tool results/case3/controlled_api_result.json
```

The example uses two claims: an onion-insertion claim with `onions_added=0` (**Contradicted**) and a soup-delivery claim with `soups_delivered=1` (**Supported**).

### 5. Reproduce the five-case pilot

```bash
python3 -m examples.evaluate_fact_checker
cat results/case3/evaluation.csv
```

Original reported result: **5/5 correctly classified claims (100%)**. This is a small controlled pilot.

### 6. Reproduce the expanded 40-case evaluation

```bash
python3 -m examples.evaluate_expanded
python3 -m json.tool results/case3/expanded/summary.json
cat results/case3/expanded/errors.csv
```

Generated files:

```text
results/case3/expanded/predictions.jsonl
results/case3/expanded/claim_results.csv
results/case3/expanded/errors.csv
results/case3/expanded/summary.json
```

The expanded dataset has **40 feedback scenarios** and **45 labeled claims** because five scenarios contain two claims each.

**Previously reported expanded results:**

| Measure | Reported value |
|---|---:|
| Claim-level accuracy | 43/45 (95.56%) |
| Supported claims incorrectly removed | 0/14 (0%) |
| Missing / extra claims | 0 / 0 |
| Processing failures | 2 (`expanded_023`, `expanded_025`) |

Category breakdown: Contradicted 8/8; missing evidence 5/5; multiple claims 10/10; numerical 7/8; supported 8/8; unclear 5/6.

**Interpretation caution:** The two recorded failures were a `NoneType`/`.strip()` error and a `JSONDecodeError`. Review `errors.csv`, `predictions.jsonl`, and the runner's denominator/matching logic to confirm how failures affect reported accuracy and extraction counts. API model responses can vary across reruns, so identical percentages are not guaranteed. The expected labels are synthetic ground truth and should be independently reviewed for a formal evaluation.

### 7. Troubleshooting

| Error | Check |
|---|---|
| Missing API credentials | Set and export `OPENAI_API_KEY` in the current terminal. |
| HTTP 401 | Confirm the key is valid for the ASU endpoint. |
| HTTP 404 | Confirm endpoint and model ID; the successful evaluation used `qwen38-27b`, not `gpt-4o-mini`. |
| `NoneType ... strip` / `JSONDecodeError` | Inspect and retain raw model output; record failures rather than silently counting them as correct. |
| `No module named overcooked_ai_py.mdp` | Affects gameplay integration, **not** the standalone controlled evaluation. |

### Scope of the result

These commands reproduce the **fact-checker's claim-verification evaluation using synthetic event counts**. They do not produce Case 3 game scores. A direct Case 1 / Case 2 / Case 3 gameplay comparison requires a working Overcooked environment, verified player-specific event extraction, and an end-to-end training/evaluation run with matched settings.
