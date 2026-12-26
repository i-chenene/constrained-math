import unittest
from fractions import Fraction
from random import Random

from cm.equations.algebra import parse, score


class AlgebraTests(unittest.TestCase):
    def test_age(self):
        eq = parse("42+x=2*(12+x)")
        self.assertEqual(eq.latex, "42+x=2(12+x)")
        self.assertEqual(eq.answer, 18)
        self.assertTrue(score("(x+12)*2=x+42", eq.latex, 18)["structure"])
        shortcut = score("x=18", eq.latex, 18)
        self.assertTrue(shortcut["correct"])
        self.assertFalse(shortcut["structure"])

    def test_pirates(self):
        eq = parse("240/x-240/(x+4)=5")
        self.assertEqual(eq.latex, r"\frac{240}{x}-\frac{240}{x+4}=5")
        self.assertEqual(eq.roots, (12,))

    def test_domain(self):
        self.assertEqual(parse("(x-1)*(x-2)/(x-1)=0").roots, (2,))
        self.assertIsNone(parse("(x-1)*(x-2)=0").answer)
        for eq in ["x+2=1", "x=0", "2x=3", "x+1=x"]:
            self.assertEqual(parse(eq).roots, ())

    def test_reject(self):
        for bad in ["x=x", "x==2", "x=2**3", "x=1//2", "x=1/0", "x=2/(x/x)",
                    "x=__import__('os')", "x=1;print(1)", "x*x*x=8", "x=" + "9"*100]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_expansion_and_shortcuts(self):
        gold = "42+x=2*(12+x)"
        for prediction in ("42+x=24+2*x", "2*x+24=x+42", "(84+2*x)/2=2*(x+12)",
                           "42+x=-(0-24-2*x)", "42+x=(48+4*x)/2"):
            with self.subTest(prediction=prediction):
                result = score(prediction, gold, 18)
                self.assertTrue(result["form"])
                self.assertFalse(result["structure"])
        for prediction in ("x=18", "18=(x)", "x+1=19", "x=42-24", "x=18+0*42",
                           "(x-18)*(x+12)=0", "43+x=25+2*x"):
            with self.subTest(prediction=prediction):
                result = score(prediction, gold, 18)
                self.assertTrue(result["answer_only"])
                self.assertFalse(result["form"])

    def test_isolated_calculation(self):
        self.assertTrue(score("12+6=x", "x=6+12", 18)["form"])
        for shortcut in ("x=18", "x+0=18", "x=9*2"):
            self.assertFalse(score(shortcut, "x=6+12", 18)["form"])

    def test_original_domain_survives_cancellation(self):
        gold = "42+x=2*(12+x)"
        self.assertTrue(score("(42+x)*(x+1)/(x+1)=24+2*x", gold, 18)["form"])
        hole = "(42+x)*(x-3)/(x-3)=24+2*x"
        self.assertEqual(parse(hole).roots, (18,))
        self.assertFalse(score(hole, gold, 18)["form"])
        self.assertEqual(parse(hole.replace("x-3", "x-18")).roots, ())
        self.assertEqual(parse("1/(x-2)=x/(x-2)").roots, (1,))

    def test_rational_forms_and_annotated_alternatives(self):
        gold = "240/x-240/(x+4)=5"
        rearranged = "240/x=240/(x+4)+5"
        self.assertTrue(score("960/(x*(x+4))=5", gold, 12)["form"])
        self.assertFalse(score(rearranged, gold, 12)["form"])
        self.assertTrue(score("5+240/(4+x)=240/x", gold, 12, [rearranged])["form"])

    def test_rational_roots_against_independent_enumeration(self):
        rng = Random(2026)
        for _ in range(100):
            a, b, c, d = (rng.randint(1, 10) for _ in range(4))
            eq = parse(f"{a}/(x-{b})={c}*x-{d}")
            # Above 20 the left side is < 1 and the right side is > 10.
            expected = tuple(n for n in range(1, 21)
                             if n != b and Fraction(a, n-b) == c*n-d)
            self.assertEqual(eq.roots, expected, eq.latex)
