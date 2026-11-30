import unittest
from fractions import Fraction
from cm.common import CFG, OUT, read
from cm.rewards import answer, lagrangian_score, next_price, tokens


class Sanity(unittest.TestCase):
    def test_verifier(self):
        for text in ("+1/2", ".5", "3+4=1\nFinal answer: 0.50"):
            self.assertEqual(answer(text), Fraction(1, 2))
        for text in ("1/0", "1/2, 2", "Final answer: 1\nFinal answer: 2",
                     "Final answer: 1 or 2", "1/2 approximately", "0.5e0"):
            self.assertIsNone(answer(text))

    def test_count(self):
        self.assertEqual(tokens([9, 5, 0, 0], 5), (2, False))
        self.assertEqual(tokens([5], 5), (1, False))
        self.assertEqual(tokens([1, 2, 3], 5), (3, True))

    def test_projection(self):
        self.assertAlmostEqual(next_price(0.0, 48, 40, .05), .01)
        self.assertEqual(next_price(.01, 0, 40, .05), 0)
        self.assertEqual(next_price(.4, 40, 40, .05), .4)

    def test_marginal_token_price(self):
        short = lagrangian_score(correct=1, length=20, budget=40, price=.5)
        long = lagrangian_score(correct=1, length=40, budget=40, price=.5)
        self.assertEqual(short - long, 20 * .5 / 40)
        self.assertEqual(lagrangian_score(1, 80, 40, 0), 1)

    def test_identical_overbudget_draws(self):
        scores = [lagrangian_score(0, 80, 40, .5) for _ in range(4)]
        self.assertEqual([s - sum(scores)/4 for s in scores], [0.0] * 4)
        self.assertAlmostEqual(next_price(.5, 80, 40, .05), .55)

    def test_saved_smoke_steps(self):
        folder = OUT / "smoke" / str(CFG["seed"]) / "adaptive"
        if not (folder / "result.json").exists():
            self.skipTest("Run the GPU smoke test to check its recorded steps.")
        result = read(folder / "result.json")
        price = 0.0
        for i, row in enumerate(read(folder / "steps.json"), start=1):
            self.assertEqual(row["step"], i)
            self.assertEqual(row["draws"], CFG["groupsize"] * CFG["prompts_per_step"])
            self.assertEqual(row["price"], price)
            price = next_price(price, row["length"], result["selection"]["budget"], CFG["eta"])
            self.assertAlmostEqual(row["next_price"], price)
        self.assertEqual(i, 2)

