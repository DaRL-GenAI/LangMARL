"""Run Case 3 fact-checker using the ASU LLM API."""

import json
import os
from pathlib import Path

from openai import OpenAI
from fact_checker.checker import check_agent


MODEL = "qwen38-27b"
OUTPUT = Path("results/case3")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")

    client = OpenAI(
        base_url="https://openai.rc.asu.edu/v1"
    )

    # Controlled test: these counts are known,
    # synthetic evidence, not real Overcooked events.
    original_feedback = (
        "Agent 0 successfully added onions to the pot "
        "and delivered a soup."
    )

    counts = {
        "onions_added": 0,
        "soups_delivered": 1,
    }

    complete_metrics = {
        "onions_added",
        "soups_delivered",
    }

    print("Running Case 3 fact-checker...")
    print("Model:", MODEL)

    result = check_agent(
        client=client,
        model=MODEL,
        agent="agent_0",
        original_feedback=original_feedback,
        counts=counts,
        complete_metrics=complete_metrics,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT / "controlled_api_result.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print("\n=== FACT-CHECKER RESULT ===")
    print(json.dumps(result, indent=2, default=str))

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()