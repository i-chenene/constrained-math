import unittest

from cm.equations.rewards import Rewards
from cm.equations.evaluate import evaluate
from cm.equations.compare import STAGES, compare
from cm.equations.model import prompt


class RewardTests(unittest.TestCase):
    def test_unguided_prompt_and_scoring(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]

        row = dict(question="Deux tarifs", family="test", domain={"x": "positive integer", "y": "real"},
                   variables={"x": "quantity", "y": "price"}, equation="x+y=10;x-y=2", answer="x=6,y=4")
        args = Tokenizer(), row["question"], row["domain"], row["variables"]
        self.assertIn("quantity", prompt(*args))
        blind = prompt(*args, mode="unguided")
        self.assertNotIn("quantity", blind)
        self.assertNotIn("positive integer", blind)
        self.assertNotIn("une seule équation", blind)
        result = evaluate([row], lambda q: "a+b=10;b-a=2", mode="unguided")
        self.assertEqual(result["predictions"][0]["renaming"], {"a": "y", "b": "x"})
        self.assertTrue(result["total"]["form"])
        self.assertFalse(evaluate([row], lambda q: "a=6", mode="unguided")["total"]["valid"])
        self.assertFalse(evaluate([row], lambda q, **kw: "a+b=10;b-a=2")["total"]["correct"])

    def test_interval_reward(self):
        rewards = Rewards("fixed")
        a,b = rewards.reward(["2*x<6", "2*x<=6"], ["2x<6"]*2, ["x<3"]*2,
                             domain_json=['{"x":"real"}']*2)
        self.assertAlmostEqual(a-b, 1)
        self.assertTrue(rewards.batch[0]["solved"])
        self.assertFalse(rewards.batch[0]["unique"])

    batch = (["x=18", "42+x=2(12+x)", "42+x=24+2*x", "?"], ["42+x=2*(12+x)"]*4, [18]*4)

    def test_ablation(self):
        baseline = Rewards("grpo")
        self.assertEqual(baseline.reward(*self.batch), [1, 1, 1, 0])
        fixed, adaptive = Rewards("fixed"), Rewards("adaptive")
        scores = fixed.reward(*self.batch)
        self.assertEqual(scores, adaptive.reward(*self.batch))
        shortcut, reference, expanded, invalid = scores
        self.assertEqual(reference, expanded)
        self.assertAlmostEqual(reference - shortcut, 0.25)
        self.assertGreater(shortcut, invalid)
        fixed.update(4)
        with self.assertRaises(RuntimeError):
            adaptive.update(4)
        # Deliberately different from the batch used to train the policy.
        post = [adaptive.batch[0]] * 4
        adaptive.update(4, post_step=post)
        self.assertEqual(fixed.reward(*self.batch), scores)
        self.assertAlmostEqual(adaptive.weights["setup"], 0.25 + 0.05*0.95)
        self.assertAlmostEqual(adaptive.weights["valid"], 0.25 + 0.05*(0.95 - 1))
        self.assertEqual(adaptive.history[0]["rates"]["answer_only"], 0.25)
        self.assertEqual(adaptive.history[0]["varying_groups"], 1)

    def test_reference_supervision_is_opt_in(self):
        batch = (["x+1=19", "42+x=24+2*x"], ["42+x=2*(12+x)"]*2, [18]*2)
        a, b = Rewards("fixed").reward(*batch)
        self.assertEqual(a, b)
        a, b = Rewards("fixed", supervise_form=True).reward(*batch)
        self.assertAlmostEqual(b-a, 0.25)

    def test_alternatives_and_flat_groups(self):
        log = Rewards("adaptive")
        log.reward(["240/x=5+240/(x+4)"]*4, ["240/x-240/(x+4)=5"]*4, [12]*4,
                   alternatives=[["240/x=240/(x+4)+5"]]*4)
        log.update(4, post_step=log.batch)
        self.assertEqual(log.history[0]["rates"]["form"], 1)
        self.assertEqual(log.history[0]["varying_groups"], 0)

    def test_dual_update(self):
        log = Rewards("adaptive", weight=0)
        log.reward(["?"]*4, ["x+1=2"]*4, [1]*4)
        log.update(4, post_step=log.batch)
        with self.assertRaises(RuntimeError):
            log.update(4, post_step=log.batch)
        for _ in range(24):
            log.reward(["x+1=2"]*4, ["x+1=2"]*4, [1]*4)
            log.update(4, post_step=log.batch)
        self.assertFalse(any(log.weights.values()))

    def test_paired_comparison(self):
        rows = [dict(question=q, equation="42+x=2*(12+x)", answer=18, family="ages")
                for q in ["first", "second"]]
        reports = {}
        for stage in STAGES:
            outputs = {"first": "x=18", "second": "?"}
            if stage == "adaptive":
                outputs = {"first": "?", "second": "42+x=24+2*x"}
            reports[stage] = dict(evaluate(rows, outputs.__getitem__), stage=stage,
                                  split="validation", corpus="fixture")
        pairs = compare(reports)["adaptive_vs"]["fixed"]
        self.assertEqual(pairs["correct"], dict(gains=1, losses=1, difference=0))
        self.assertEqual(pairs["form"], dict(gains=1, losses=0, difference=0.5))
        with self.assertRaises(ValueError):
            compare({**reports, "fixed": dict(reports["fixed"], mode="unguided")})
        reports["fixed"]["predictions"].reverse()
        with self.assertRaises(ValueError):
            compare(reports)
