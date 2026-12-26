"""ConstrainedSQL, Eq. (3) and Algorithm 1. One primal batch, then a fresh dual sample."""
import json
from math import isfinite
from statistics import mean

from .algebra import score


class Rewards:
    def __init__(self, mode, *, weight=0.25, eta=0.05, group_size=4, supervise_form=False):
        if mode not in ("grpo", "fixed", "adaptive"):
            raise ValueError(f"Unknown reward mode: {mode}")
        if not all(isfinite(x) and x >= 0 for x in (weight, eta)) or group_size < 2:
            raise ValueError("Invalid weight, dual learning rate or group size.")
        initial = 0.0 if mode == "grpo" else weight
        # A form match implies a correct answer. Keep it out of the default
        # constraints to avoid imposing a 95% accuracy floor by construction.
        third = "form" if supervise_form else "setup"
        self.targets = dict.fromkeys(("valid", "solved", third), 0.95)
        self.weights = dict.fromkeys(self.targets, initial)
        self.eta = eta if mode == "adaptive" else 0.0
        self.group_size = group_size
        self.config = dict(mode=mode, targets=self.targets.copy(), initial_weight=initial,
                           eta=self.eta, group_size=group_size)
        self.batch = []
        self.history = []

    def reward(self, completions, equation, answer, alternatives=None, domain_json=None, **kwargs):
        if alternatives is None:
            alternatives = [()] * len(completions)
        domains = [None] * len(completions) if domain_json is None else list(map(json.loads, domain_json))
        self.batch = [score(text, gold, int(target) if domain is None else target, refs, domain)
                      for text, gold, target, refs, domain in
                      zip(completions, equation, answer, alternatives, domains, strict=True)]
        # Combine the raw signals before TRL standardizes within prompt groups.
        self.scores = [float(row["correct"]) + sum(self.weights[k] * (row[k] - target)
                                                   for k, target in self.targets.items())
                       for row in self.batch]
        return self.scores

    def update(self, expected, *, post_step=None):
        if not self.batch or len(self.batch) != expected or expected % self.group_size:
            raise RuntimeError("Expected one full rollout per optimizer step.")
        if self.eta and (post_step is None or len(post_step) != expected):
            raise RuntimeError("Adaptive updates require fresh post-step generations.")
        rates = {k: mean(float(row[k]) for row in self.batch) for k in self.batch[0]}
        updated = self.weights.copy()
        post_rates, gaps = {}, {}
        if post_step:
            post_rates = {k: mean(float(row[k]) for row in post_step) for k in rates}
            gaps = {k: target - post_rates[k] for k, target in self.targets.items()}
            updated = {k: max(0.0, w + self.eta * gaps[k]) for k, w in self.weights.items()}
        g = self.group_size
        varying = [len(set(self.scores[i:i+g])) > 1 for i in range(0, expected, g)]
        self.history.append(dict(step=len(self.history)+1, rates=rates, weights=self.weights,
                                 next_weights=updated, post_rates=post_rates, gaps=gaps,
                                 mean_reward=mean(self.scores),
                                 varying_groups=mean(varying)))
        self.weights = updated
        self.batch = []
