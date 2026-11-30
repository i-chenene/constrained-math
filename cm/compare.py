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
    "fixed03": ("Fixed 0.3", "#c65982", "v"),
    "fixed10": ("Fixed 1.0", "#984060", "D"),
    "adaptive": ("Adaptive", "#4b2e83", "s"),
}


def finish(fig, path):
    if not fig.get_constrained_layout():
        fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png", ".svg"]:
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def calibration():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45))
    for j, cap in enumerate(CFG["caps"]):
        data = read(OUT / f"calibration/{cap}/metrics.json")
        for ax, metric, title in zip(axes, ["accuracy", "mixed", "cap_rate"],
                                     ["Correct answers", "Mixed groups", "Reached token cap"]):
            levels = np.arange(1, 4)
            ax.bar(levels + (j - 0.5) * 0.34, [100 * data[str(i)][metric] for i in levels],
                   width=0.32, color=["#1f77b4", "#e8709b"][j], label=f"Cap {cap}")
            ax.set(xticks=levels, xlabel="Operations", title=title)
            ax.grid(axis="x", visible=False)
            ax.yaxis.set_major_formatter("{x:g}%")
    for ax in axes[:2]:
        ax.set_ylim(0, 80)
    axes[-1].set_ylim(0, 5)
    axes[0].legend()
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
    traces = {}
    for arm in ["base", *arms]:
        folder = target / arm
        metrics = read(folder / "metrics.json")
        if metrics["selection"] != chosen:
            raise ValueError("Evaluation protocol mismatch.")
        rows = read(folder / "draws.json")
        reference = read(target / (winner or "base") / "draws.json")
        ci = intervals(rows, reference, budget, seed)
        result["arms"][arm] = dict(metrics=metrics, paired_reference=winner or "base", uncertainty=ci)
        if arm != "base":
            steps = read(runs / arm / "steps.json")
            run = read(runs / arm / "result.json")
            result["arms"][arm]["training"] = {
                key: run[key] for key in ("seconds", "peak_allocated_mib", "peak_reserved_mib")
            }
            traces[arm] = steps
    save(target / "comparison.json", result)
    plot_comparison(result["arms"], budget, target)
    plot_training(traces, budget, target)
    print("Validation fixed choice:", winner)


def plot_comparison(results, budget, target):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.9))
    plane, scatter = plt.subplots(figsize=(4.8, 2.8))
    for y, (arm, result) in enumerate(results.items()):
        name, color, marker = ARMS[arm]
        obs = result["metrics"]["all"]
        for ax, value, label in zip(axes, [obs["accuracy"] * 100, obs["length"]],
                                    [f'{obs["correct_count"]}/{obs["draws"]}', f'{obs["length"]:.2f}']):
            ax.barh(y, value, height=0.46, color=color)
            ax.annotate(label, (value, y), xytext=(4, 0), textcoords="offset points", va="center")
        scatter.plot(obs["length"], 100 * obs["accuracy"], marker=marker, color=color,
                     linestyle="none", label=name)
    axes[0].set_yticks(range(len(results)), [ARMS[a][0] for a in results])
    axes[0].invert_yaxis()
    axes[0].set_title("Correct answers")
    axes[0].xaxis.set_major_formatter("{x:g}%")
    axes[1].set_title(f"Mean tokens (budget {budget:.2f})")
    axes[1].axvline(budget, color="#555555", linestyle=":", linewidth=1)
    for ax in axes:
        ax.set_xlim(0, ax.get_xlim()[1] * 1.24)
        ax.grid(axis="y", visible=False)
    scatter.axvline(budget, color="#555555", linestyle=":", label="Budget")
    scatter.set(xlabel="Mean generated tokens", ylabel="Accuracy (%)")
    scatter.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    finish(plane, target / "tradeoff.png")
    finish(fig, target / "accuracy_length.png")


def plot_training(traces, budget, target):
    fig = plt.figure(figsize=(7.1, 3.75), layout="constrained")
    grid = fig.add_gridspec(2, len(traces))
    price = fig.add_subplot(grid[0, :])
    adaptive = traces["adaptive"]
    price.step([0] + [r["step"] for r in adaptive],
               [adaptive[0]["price"]] + [r["next_price"] for r in adaptive],
               where="post", color=ARMS["adaptive"][1])
    price.set(title="Adaptive multiplier after each update", ylabel="Token price",
              xlim=(0, len(adaptive)))
    top = max(r["length"] for rows in traces.values() for r in rows) * 1.08
    for i, (arm, rows) in enumerate(traces.items()):
        ax = fig.add_subplot(grid[1, i])
        name, color, _ = ARMS[arm]
        ax.plot([r["step"] for r in rows], [r["length"] for r in rows], color=color, linewidth=1)
        ax.axhline(budget, linestyle=":", color="#555555", linewidth=1)
        ax.set(title=name, ylim=(0, top), xticks=[1, len(rows)], xlabel="Step")
        if i == 0:
            ax.set_ylabel("Tokens per answer")
        else:
            ax.tick_params(labelleft=False)
    finish(fig, target / "training.png")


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

