"""Extract verified game events from Overcooked trajectories."""

SUPPORTED_METRICS = {
    "onions_added",
    "soups_delivered",
    "soups_picked_up",
    "useful_handoffs",
    "pot_fill_events",
    "redundant_pickups",
}


def extract_game_events(trajectory, agent="agent_0"):
    """Return verified counts and complete metric names.

    Only explicitly validated metrics may be marked complete.
    """

    if agent not in {"agent_0", "agent_1"}:
        raise ValueError(f"Unknown agent: {agent}")

    if not trajectory.steps:
        raise ValueError("Trajectory contains no steps")

    # Do not infer completed events from action names alone.
    # Actual event extraction will be implemented using
    # validated Overcooked state transitions.
    counts = {}
    complete_metrics = set()

    return counts, complete_metrics