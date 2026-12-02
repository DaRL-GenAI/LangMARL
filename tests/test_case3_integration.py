import unittest
from unittest.mock import MagicMock

from fact_checker.integration import route_checked_feedback


class TestCase3Integration(unittest.TestCase):

    def test_checked_feedback_reaches_gradient(self):

        original_feedback = (
            "Agent 0 successfully added onions to the pot."
        )

        checked_feedback = (
            "Agent 0 added zero onions to the pot. "
            "The original contribution claim is contradicted."
        )

        # Controlled critic response.
        critic_result = {
            "per_agent": {
                "agent_0": original_feedback,
                "agent_1": "Agent 1 delivered soup."
            }
        }

        # Simulated checker output.
        mock_checker = MagicMock(
            return_value={
                "checked_feedback": checked_feedback,
                "claims": [
                    {
                        "status": "Contradicted",
                        "metric": "onions_added",
                        "observed": 0,
                    }
                ]
            }
        )

        # Route critic feedback through the checker.
        routed, verification = route_checked_feedback(
            per_agent=critic_result["per_agent"],
            learning_agent="agent_0",
            verify_fn=mock_checker,
        )

        # Mock the LangMARL gradient estimator.
        mock_optimizer = MagicMock()
        mock_optimizer.generate_gradient.return_value = (
            "Do not reinforce unsupported onion contributions."
        )

        mock_optimizer.generate_gradient(
            "Original learning policy",
            routed["agent_0"],
            "Cook and deliver soup",
            "agent_0",
        )

        # Capture the feedback actually supplied.
        feedback_used_for_gradient = (
            mock_optimizer.generate_gradient.call_args.args[1]
        )

        self.assertEqual(
            feedback_used_for_gradient,
            checked_feedback,
        )

        self.assertNotEqual(
            feedback_used_for_gradient,
            original_feedback,
        )

        # Ensure the fixed partner's feedback is unchanged.
        self.assertEqual(
            routed["agent_1"],
            "Agent 1 delivered soup.",
        )

        # Ensure original critic data was not overwritten.
        self.assertEqual(
            critic_result["per_agent"]["agent_0"],
            original_feedback,
        )

        mock_checker.assert_called_once_with(
            original_feedback
        )

        self.assertEqual(
            verification["claims"][0]["status"],
            "Contradicted",
        )


if __name__ == "__main__":
    unittest.main()