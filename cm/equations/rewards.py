"""Single-GPU dual update. One generation batch per optimizer step."""
from statistics import mean

from .algebra import score


class Rewards:
    targets = {"valid": 0.95, "unique": 0.90, "structure": 0.85}

    def __init__(self, adaptive):
        self.adaptive = adaptive
        self.weights = dict.fromkeys(self.targets, 0.0)
        self.batch = []
        self.history = []

    def reward(self, completions, equation, answer, **kwargs):
        self.batch = [score(text, gold, target)
                      for text, gold, target in zip(completions, equation, answer, strict=True)]
        return [float(row["correct"]) + sum(self.weights[k] * (row[k] - target)
                                             for k, target in self.targets.items())
                for row in self.batch]

    def update(self, expected):
        if len(self.batch) != expected:
            raise RuntimeError("Expected one full rollout per optimizer step.")
        rates = {k: mean(float(row[k]) for row in self.batch) for k in self.batch[0]}
        self.history.append(dict(step=len(self.history)+1, rates=rates, weights=self.weights.copy()))
        if self.adaptive:
            for k, target in self.targets.items():
                self.weights[k] = max(0.0, self.weights[k] + 0.05 * (target - rates[k]))
        self.batch = []
