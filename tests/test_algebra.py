import unittest
from fractions import Fraction
from random import Random

from cm.equations.algebra import parse, score
from cm.equations.relations import solve_model
from sympy import FiniteSet, Interval, Range, Rational, sqrt


class AlgebraTests(unittest.TestCase):
    def test_exact_decimal_and_fraction(self):
        self.assertEqual(solve_model("0.3x=1").solutions, FiniteSet(Rational(10, 3)))
        self.assertEqual(solve_model("0.1x=-0.25").solutions, FiniteSet(Rational(-5, 2)))
        self.assertEqual(solve_model("x^2=2;x>0").solutions, FiniteSet(sqrt(2)))
        self.assertTrue(score("2x=0.5", "2x=1/2", "x=1/4")["form"])
        self.assertFalse(score("3x=0.999999", "3x=1", "x=1/3")["correct"])

    def test_intervals(self):
        self.assertEqual(solve_model("1<2x<=6").solutions, Interval.Lopen(Rational(1,2), 3))
        self.assertEqual(solve_model("1<2x<=6", {"x":"integer"}).solutions, Range(1,4))
        self.assertEqual(solve_model("1/(x-2)>0").solutions, Interval.open(2, float("inf")))
        hole = solve_model("(x-1)/(x-1)>0")
        self.assertNotIn(1, hole.solutions)
        self.assertIn(0, hole.solutions)
        self.assertFalse(score("x<=3", "2x<6", "x<3")["correct"])
        self.assertTrue(score("6>2*x", "2x<6", "x<3")["form"])
        self.assertFalse(score("x=2", "2x<6", "x<3")["correct"])
        self.assertTrue(score("x<=2", "2x<6", "x<3", domain={"x":"integer"})["correct"])

    def test_systems(self):
        gold = "2x+y=7;x-y=2"
        answer = "x=3, y=1"
        self.assertTrue(score("2=x-y;7=y+2*x", gold, answer)["form"])
        self.assertFalse(score("x=3;y=1", gold, answer)["setup"])
        self.assertFalse(score("x=3", gold, answer)["correct"])
        self.assertFalse(score("y=3;x=1", gold, answer)["correct"])
        self.assertEqual(solve_model("x*y=24;(x+1.5)y=28.8").solutions,
                         FiniteSet((Rational(15,2), Rational(16,5))))
        self.assertEqual(solve_model("x+y=10;x*y=16").solutions, FiniteSet((2,8),(8,2)))
        self.assertEqual(solve_model("x+y=10;x*y=16;x>y").solutions, FiniteSet((8,2)))
        self.assertEqual(solve_model("x+y=2;x/y=1;y=0").solutions, FiniteSet())
        self.assertEqual(solve_model("x/y=1;x+y=0").solutions, FiniteSet())

    def test_domain_and_finite_lattice(self):
        self.assertEqual(solve_model("2x=1", {"x":"integer"}).solutions, FiniteSet())
        self.assertEqual(solve_model("x^2=4", {"x":"real, x<0"}).solutions, FiniteSet(-2))
        domain = dict.fromkeys(("x","y"),"positive integer")
        self.assertEqual(solve_model("30x+50y=530", domain).solutions,
                         FiniteSet((1,10),(6,7),(11,4),(16,1)))
        self.assertTrue(score("x^2=4","x^2=4","x=-2 or x=2")["correct"])
        self.assertFalse(score("x=2","x^2=4","x=-2 or x=2")["correct"])

    def test_unsupported_relations(self):
        for bad in ["x+y=1", "x=1/0", "x^999=0", "x=foo()", "x=1;print(1)",
                    "x=__import__('os')", "x=2**3", "x="+"9"*400, "x=x", "x=>2"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                solve_model(bad)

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
