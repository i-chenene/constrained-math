import unittest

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
