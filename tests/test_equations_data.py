import re
import unittest

from cm.equations.algebra import parse
from cm.equations.baseline import predict
from cm.equations.data import dataset


class DataTests(unittest.TestCase):
    def test_splits(self):
        splits = dataset()
        self.assertEqual(splits, dataset())
        equations, wordings = set(), set()
        for split, rows in splits.items():
            current = {re.sub(r"\d+", "#", r["question"]) for r in rows}
            if split != "demo":
                self.assertFalse(wordings & current)
                wordings.update(current)
            for row in rows:
                structure = parse(row["equation"]).structure
                self.assertNotIn(structure, equations)
                equations.add(structure)
                if split in ("train", "demo"):
                    self.assertEqual(predict(row["question"]), row["equation"])

    def test_question(self):
        question = ("Un père a 42 ans et son fils a 12 ans.\nDans combien d’années le père "
                    "aura-t-il exactement le double de l’âge de son fils ?")
        self.assertEqual(predict(question), "42+x=2*(12+x)")
        with self.assertRaises(ValueError):
            predict("Qui est le capitaine ?")
