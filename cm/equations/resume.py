"""Colab checkpoint checks, usable before installing training dependencies."""
import hashlib
import json


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def experiment(project, data, options):
    """Partition saved runs by the exact inputs, independently of zip timestamps."""
    paths = [*sorted((project / "cm").rglob("*.py")), project / "experiment.toml",
             project / "pyproject.toml", project / "uv.lock", project / data]
    files = {path.relative_to(project).as_posix(): digest(path) for path in paths}
    payload = json.dumps(dict(files=files, options=options), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def check(path, expected):
    metadata = json.loads(path.read_text(encoding="utf8"))
    for key, value in expected.items():
        if key not in metadata or metadata[key] != value:
            raise ValueError(f"{path}: incompatible {key}.")
    return metadata


def trained(folder, seed, corpus, options):
    record = folder / "run.json"
    if not record.exists():
        return False
    check(record, dict(stage=folder.name, seed=seed, corpus=corpus, options=options))
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete checkpoint: {path}")
    return True


def evaluated(path, corpus, split, mode):
    if not path.exists():
        return False
    report = check(path, dict(corpus=corpus, stage=path.parent.name, split=split, mode=mode))
    if not report.get("predictions") or len(report["predictions"]) != report["total"]["n"]:
        raise ValueError(f"Incomplete evaluation: {path}")
    return True
