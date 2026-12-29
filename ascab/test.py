from math import isfinite
import unittest

import gymnasium as gym
import numpy as np


class EnvironmentTest(unittest.TestCase):
    def test_registered_environments_run_a_season(self):
        for split in ("Train", "Val"):
            for action_type in ("Discrete", "Continuous"):
                env_id = f"Ascab{split}Env-{action_type}"
                with self.subTest(env_id=env_id):
                    env = gym.make(env_id)
                    try:
                        observation, _ = env.reset(seed=42)
                        self.assertTrue(env.observation_space.contains(observation))

                        zero_action = 0 if action_type == "Discrete" else np.float32(0)
                        max_steps = (env.unwrapped.dates[1] - env.unwrapped.dates[0]).days
                        self.assertGreater(max_steps, 0)
                        for day in range(1, max_steps + 1):
                            observation, reward, terminated, truncated, info = env.step(zero_action)
                            self.assertTrue(env.observation_space.contains(observation))
                            self.assertTrue(isfinite(reward))
                            self.assertFalse(truncated)
                            self.assertEqual(len(info["Date"]), day)
                            self.assertEqual(terminated, day == max_steps)
                    finally:
                        env.close()


if __name__ == "__main__":
    unittest.main()
