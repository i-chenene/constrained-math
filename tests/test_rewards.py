import unittest

from cm.equations.rewards import Rewards


class RewardTests(unittest.TestCase):
    def test_shortcut(self):
        batch = (["x=18", "42+x=2(12+x)", "?"], ["42+x=2*(12+x)"]*3, [18]*3)
        for adaptive in (True, False):
            log = Rewards(adaptive)
            self.assertEqual(log.reward(*batch), [1, 1, 0])
            log.update(3)
            shortcut, faithful, invalid = log.reward(*batch)
            self.assertGreater(shortcut, invalid)
            self.assertEqual(faithful > shortcut, adaptive)

    def test_dual_update(self):
        log = Rewards(True)
        log.reward(["?"], ["x=1"], [1])
        log.update(1)
        with self.assertRaises(RuntimeError):
            log.update(1)
        for _ in range(24):
            log.reward(["x=1"], ["x=1"], [1])
            log.update(1)
        self.assertFalse(any(log.weights.values()))
