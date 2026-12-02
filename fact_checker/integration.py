from fact_checker.checker import check_agent


def verify_critic_feedback(
    client,
    model,
    agent,
    original_feedback,
    counts,
    complete_metrics,
):
    return check_agent(
        client=client,
        model=model,
        agent=agent,
        original_feedback=original_feedback,
        counts=counts,
        complete_metrics=complete_metrics,
    )


def route_checked_feedback(
    per_agent,
    learning_agent,
    verify_fn,
):
    """Replace only the learning agent's feedback.

    verify_fn receives the original feedback and returns
    the checker's verification result.
    """
    if learning_agent not in per_agent:
        raise KeyError(
            f"Missing learning agent: {learning_agent}"
        )

    original_feedback = per_agent[learning_agent]

    verification = verify_fn(original_feedback)

    if "checked_feedback" not in verification:
        raise ValueError(
            "Verification result has no checked_feedback"
        )

    checked = verification["checked_feedback"]

    if not isinstance(checked, str) or not checked.strip():
        raise ValueError("Checked feedback must be nonempty")

    updated = dict(per_agent)
    updated[learning_agent] = checked

    return updated, verification