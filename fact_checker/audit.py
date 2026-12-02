import json
from pathlib import Path


def save_case3_audit(
    output_path,
    trajectory,
    original_feedback,
    verification,
):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "task_id": trajectory.task.get("task_id"),
        "original_feedback": original_feedback,
        "verification": verification,
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, default=str) + "\n"
        )