"""Run the whole pipeline, or the stages given by name: python -m scripts.brevet build annotate"""
import importlib
import sys

STAGES = ("crawl", "download", "exercises", "filtering", "build", "solvability", "annotate",
          "splits", "statistics")


def main():
    names = sys.argv[1:] or STAGES
    unknown = set(names) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages {sorted(unknown)}, choose from {', '.join(STAGES)}")
    sys.argv = sys.argv[:1]
    for name in names:
        print(f"== {name}", flush=True)
        importlib.import_module(f"scripts.brevet.{name}").main()


if __name__ == "__main__":
    main()
