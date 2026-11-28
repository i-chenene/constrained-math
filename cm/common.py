import hashlib
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CONFIG = ROOT / "experiment.toml"
CFG = tomllib.loads(CONFIG.read_text(encoding="utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection():
    chosen = read(OUT / "calibration/selection.json")
    if chosen["config"] != fingerprint(CONFIG) or chosen["data"] != fingerprint(OUT / "data/calibration.json"):
        raise ValueError("Calibration inputs changed. Recalibrate.")
    return chosen

