"""Plot observed data. Select a fixed price on validation and compare paired test draws."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .common import CFG, OUT, ROOT, read, save, selection

ARMS = {
    "base": ("Initial policy", "#555555", "x"),
    "accuracy": ("Accuracy only", "#1f77b4", "o"),
    "fixed01": ("Fixed 0.1", "#e8709b", "^"),
    "fixed03": ("Fixed 0.3", "#c05a00", "v"),
    "fixed10": ("Fixed 1.0", "#d62728", "D"),
    "adaptive": ("Adaptive", "#4b2e83", "s"),
}


def finish(fig, path):
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png", ".svg"]:
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def calibration():
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), sharey=True)
    for cap in CFG["caps"]:
        data = read(OUT / f"calibration/{cap}/metrics.json")
        for axis, metric, title in zip(axes, ["accuracy", "mixed", "cap_rate"],
                                      ["Answer accuracy", "Mixed-correctness groups", "Cap hits"]):
            axis.plot([1, 2, 3], [data[str(i)][metric] for i in (1, 2, 3)],
                      marker="o" if cap == 64 else "s", label=f"{cap} tokens")
            axis.set(title=title, xlabel="Operations", xticks=[1, 2, 3], ylim=(-0.03, 1.03))
    axes[0].set_ylabel("Fraction")
    axes[-1].legend()
    finish(fig, OUT / "figures/calibration.png")


def intervals(draws, other, budget, seed):
    def grouped(rows):
        groups = {}
        for r in rows:
            groups.setdefault(r["id"], []).append([r["correct"], r["length"]])
        return {k: np.mean(v, axis=0) for k, v in groups.items()}
    a, b = grouped(draws), grouped(other)
    if a.keys() != b.keys():
        raise ValueError("Evaluation prompts differ.")
    keys = sorted(a)
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    idx = np.random.default_rng(seed).integers(len(x), size=(2000, len(x)))
    def report(values):
        return dict(estimate=float(values.mean()), ci95=np.quantile(values[idx].mean(axis=1), [.025, .975]).tolist())
    return dict(accuracy=report(x[:, 0]), gap=report(x[:, 1]-budget),
                delta_accuracy=report(x[:, 0]-y[:, 0]), delta_length=report(x[:, 1]-y[:, 1]))


def compare(seed, split, smoke):
    chosen = selection()
    budget = chosen["budget"]
    directory = OUT / ("smoke-evaluation" if smoke else "evaluation") / str(seed)
    target = directory / split
    runs = OUT / ("smoke" if smoke else "runs") / str(seed)
    arms = ["adaptive"] if smoke else list(CFG["prices"])
    val = {}
    for arm in arms:
        metrics = read(directory / "validation" / arm / "metrics.json")
        if metrics["selection"] != chosen:
            raise ValueError("Validation protocol mismatch.")
        val[arm] = metrics["all"]
    feasible = [arm for arm in arms if arm.startswith("fixed") and val[arm]["length"] <= budget]
    if not smoke and (seed != CFG["seed"] or split == "test"):
        pilot = read(OUT / "evaluation" / str(CFG["seed"]) / "validation/comparison.json")
        if pilot["selection"] != chosen:
            raise ValueError("Pilot validation decision uses a different calibration.")
        winner = pilot["validation_fixed_choice"]
    else:
        winner = max(feasible, key=lambda a: (val[a]["accuracy"], -val[a]["length"])) if feasible else None
    result = dict(seed=seed, validation_fixed_choice=winner, budget=budget, selection=chosen, arms={})
    fig, ax = plt.subplots(figsize=(4.3, 2.65))
    dynamics, axes = plt.subplots(2, 1, figsize=(5.2, 3.4), sharex=True)
    for arm in ["base", *arms]:
        folder = target / arm
        metrics = read(folder / "metrics.json")
        if metrics["selection"] != chosen:
            raise ValueError("Evaluation protocol mismatch.")
        rows = read(folder / "draws.json")
        reference = read(target / (winner or "base") / "draws.json")
        obs = metrics["all"]
        ci = intervals(rows, reference, budget, seed)
        result["arms"][arm] = dict(metrics=metrics, paired_reference=winner or "base", uncertainty=ci)
        name, color, marker = ARMS[arm]
        def errors(key):
            low, high = ci[key]["ci95"]
            center = ci[key]["estimate"]
            return [[center-low], [high-center]]
        ax.errorbar(obs["length"], obs["accuracy"], xerr=errors("gap"), yerr=errors("accuracy"),
                    label=name, color=color, marker=marker, capsize=2, linestyle="none")
        if arm != "base":
            steps = read(runs / arm / "steps.json")
            run = read(runs / arm / "result.json")
            result["arms"][arm]["training"] = {
                key: run[key] for key in ("seconds", "peak_allocated_mib", "peak_reserved_mib")
            }
            indices = [r["step"] for r in steps]
            axes[0].plot([0, *indices], [steps[0]["price"], *(r["next_price"] for r in steps)],
                         marker=marker, color=color, label=name)
            axes[1].plot(indices, [r["length"] for r in steps], marker=marker, color=color)
    axes[1].axhline(budget, color="grey", linestyle="--")
    axes[0].set_ylabel("Token price per budget")
    axes[1].set(ylabel="Mean generated tokens", xlabel="Optimizer step")
    axes[0].legend()
    ax.axvline(budget, color="grey", linestyle="--", label="Budget")
    label = "Smoke test" if smoke else split.capitalize()
    ax.set(xlabel="Mean generated tokens", ylabel="Answer accuracy", title=f"{label} · {split} · seed {seed}")
    ax.legend()
    save(target / "comparison.json", result)
    finish(fig, target / "accuracy_length.png")
    finish(dynamics, target / "training.png")
    print("Validation fixed choice:", winner)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plot", choices=["calibration", "validation", "test"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=CFG["seed"])
    args = p.parse_args()
    for font in (ROOT / "styles/fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    plt.style.use(ROOT / "styles/meta_fair.mplstyle")
    if args.plot == "calibration":
        calibration()
    else:
        compare(args.seed, args.plot, args.smoke)

