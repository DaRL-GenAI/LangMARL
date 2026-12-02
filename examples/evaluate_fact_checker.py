import csv
import json
import os
from pathlib import Path

from openai import OpenAI
from fact_checker.checker import check_agent

MODEL = "qwen38-27b"
DATASET = Path("fact_checker/evaluation_cases.json")
OUTPUT = Path("results/case3")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")

    cases = json.loads(DATASET.read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)

    client = OpenAI(
        base_url="https://openai.rc.asu.edu/v1"
    )

    rows = []

    for case in cases:
        print(f"Evaluating {case['id']}...")

        result = check_agent(
            client=client,
            model=MODEL,
            agent="agent_0",
            original_feedback=case["feedback"],
            counts=case["counts"],
            complete_metrics=set(case["complete_metrics"]),
        )

        # Save complete evidence and verification.
        result_path = OUTPUT / f"{case['id']}.json"
        result_path.write_text(
            json.dumps(result, indent=2, default=str)
        )

        checks = result.get("checks", [])

        # Dataset contains one claim per case.
        if len(checks) == 1:
            predicted = checks[0]["status"]
        else:
            predicted = "ExtractionError"

        expected = case["expected"]
        correct = predicted == expected

        rows.append({
            "id": case["id"],
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
        })

        print(
            f"  Expected: {expected}, "
            f"Predicted: {predicted}, "
            f"Correct: {correct}"
        )

    csv_path = OUTPUT / "evaluation.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id", "expected", "predicted", "correct"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    correct_count = sum(row["correct"] for row in rows)

    print("\n=== CASE 3 EVALUATION SUMMARY ===")
    print("Model:", MODEL)
    print("Total cases:", total)
    print("Correct:", correct_count)

    if total:
        print(f"Accuracy: {correct_count / total:.2%}")

    print("Results saved to:", csv_path)


if __name__ == "__main__":
    main()