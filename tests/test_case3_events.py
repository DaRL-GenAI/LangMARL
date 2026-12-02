import unittest
from types import SimpleNamespace

from fact_checker.events import extract_game_events


class TestCase3Events(unittest.TestCase):

    def test_incomplete_evidence_is_not_zero(self):
        trajectory = SimpleNamespace(
            steps=[{
                "timestep": 0,
                "agents": {
                    "0": {"parsed_ml_action": "pick up onion"}
                }
            }]
        )

        counts, complete = extract_game_events(
            trajectory,
            agent="agent_0",
        )

        self.assertNotIn("onions_added", complete)
        self.assertNotIn("onions_added", counts)


if __name__ == "__main__":
    unittest.main()