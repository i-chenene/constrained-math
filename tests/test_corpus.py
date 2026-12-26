import json
import tempfile
import unittest
from pathlib import Path

from cm.equations.corpus import load_corpus
from cm.equations.resume import evaluated, experiment, trained
from scripts.brevet.annotate import ERRATA, reviewed
from scripts.brevet.splits import alternatives


class CorpusTests(unittest.TestCase):
    def test_reviewed_inequalities(self):
        from cm.equations.evaluate import grade

        for name, (sha, equations, answer, _) in ERRATA.items():
            raw = dict(id=name, sha1=sha, equations=equations, answer=answer,
                       domain={"x": "nonnegative integer"}, split="test", group=name, question=name)
            row = reviewed(raw)
            self.assertEqual(raw["answer"], answer)
            self.assertEqual(reviewed(row), row)
            with self.assertRaises(ValueError):
                reviewed(dict(raw, sha1="changed"))
            loaded = self.load(dict(row, alternatives=alternatives(row)))["test"][0]
            self.assertTrue(grade(loaded, loaded["equation"], "guided")[0]["form"])
            if name.startswith("2015"):
                self.assertFalse(grade(loaded, equations[0], "guided")[0]["correct"])
                self.assertFalse(grade(loaded, "10+2*x<4*x;10+2*x<=50", "guided")[0]["correct"])
            else:
                self.assertTrue(grade(loaded, loaded["alternatives"][0], "guided")[0]["form"])

    def test_resume_requires_matching_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cm").mkdir()
            for name in ("cm/train.py", "uv.lock", "experiment.toml", "pyproject.toml", "data.jsonl"):
                (root / name).write_text("v1")
            options = {"beta": 0.04}
            key = experiment(root, "data.jsonl", options)
            self.assertNotEqual(key, experiment(root, "data.jsonl", {"beta": 0.1}))
            for name in ("cm/train.py", "data.jsonl"):
                (root / name).write_text("v2")
                self.assertNotEqual(key, experiment(root, "data.jsonl", options))
                (root / name).write_text("v1")
            folder = root / "sft"
            folder.mkdir()
            self.assertFalse(trained(folder, 42, "a", options))
            meta = dict(stage="sft", seed=42, corpus="a", options=options)
            (folder / "run.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                trained(folder, 42, "a", options)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                (folder / name).write_text("ok")
            self.assertTrue(trained(folder, 42, "a", options))
            for seed, corpus, config in [(43, "a", options), (42, "b", options), (42, "a", {})]:
                with self.assertRaises(ValueError):
                    trained(folder, seed, corpus, config)
            report = folder / "evaluation.json"
            report.write_text(json.dumps(dict(meta, mode="guided", split="test", predictions=[{}], total={"n": 1})))
            self.assertTrue(evaluated(report, "a", "test", "guided"))
            with self.assertRaises(ValueError):
                evaluated(report, "a", "test", "unguided")

    example = dict(question="Exemple des âges", equation="42+x=2(12+x)",
                   answer=18, split="train", group="demo-1")

    def load(self, *rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8-sig")
            return load_corpus(path)

    def test_import(self):
        splits = self.load(self.example)
        self.assertEqual(splits["train"][0]["equation"], "42+x=2*(12+x)")
        self.assertFalse(splits["test"])

    def test_extended_rows(self):
        system = dict(question="Deux nombres", group="a", split="train",
                      equations=["2x+y=7", "x-y=2"], variables={"x":"premier","y":"second"},
                      domain={"x":"integer","y":"integer"}, answer="x=3, y=1")
        inequality = dict(question="Prix", group="b", split="validation",
                          equations=["3x<10"], domain={"x":"nonnegative integer"},
                          answer="0<=x<=3")
        splits = self.load(self.example, system, inequality)
        self.assertEqual(splits["train"][1]["equation"], "2x+y=7;x-y=2")
        for change in (dict(answer="x=3, y=2"), dict(answer="x=3"), dict(annotation_status="pending"),
                       dict(domain={"x":"integer"}), dict(alternatives=["x+y=2;x-y=1"])):
            with self.assertRaisesRegex(ValueError, "ligne 1"):
                self.load(dict(system, **change))
        with self.assertRaisesRegex(ValueError, "ligne 1"):
            self.load(dict(inequality, answer="x<3"))

    def test_errors(self):
        for change in (dict(answer=19), dict(equation="x=18"), dict(split="dev"), dict(group="")):
            with self.assertRaisesRegex(ValueError, "ligne 1"):
                self.load(dict(self.example, **change))

    def test_leaks(self):
        for change in (dict(question="Variante", equation="x+1=19"),
                       dict(question="Variante", group="other", equation="2*(x+12)=x+42"),
                       dict(group="other", equation="x+1=19")):
            with self.assertRaisesRegex(ValueError, "ligne 2"):
                self.load(self.example, dict(self.example, split="test", **change))

    def test_expanded_leak_and_reference_alternatives(self):
        other = dict(self.example, split="test", question="Variante", group="other")
        with self.assertRaisesRegex(ValueError, "ligne 2"):
            self.load(self.example, dict(other, equation="x+42=24+2x"))
        with self.assertRaisesRegex(ValueError, "ligne 2"):
            self.load(dict(self.example, alternatives=["42-2*12=2*x-x"]),
                      dict(other, equation="42-2*12=2*x-x"))
        for bad in (["x=18"], ["18=(x)"], ["x+2=21"], ["42+x=24+2*x"], "42-x=24"):
            with self.assertRaisesRegex(ValueError, "ligne 1"):
                self.load(dict(self.example, alternatives=bad))
