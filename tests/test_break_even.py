import unittest

from scripts.kpa_break_even import estimate


class BreakEvenTests(unittest.TestCase):
    def test_no_extrapolation(self):
        a, b, c = [dict(tokens=s*10, sec=s, hold=dict(loss=n)) for s, n in
                   ((1, 5), (4, 4), (16, 3))]
        points = [a, b, c]
        self.assertIsNone(estimate(points, 2., True))
        self.assertIsNone(estimate(points, 6., False))
        self.assertEqual(estimate(points, 3.5, True)["sec"], 8.)
        self.assertEqual(estimate(points, 3.5, False)["sec"], 10.)
        self.assertEqual(estimate(points, 3.5, True)["tokens"], 80.)
        self.assertEqual(estimate(points, 4., True)["sec"], 4.)
        with self.assertRaises(ValueError):
            estimate([a, c, b], 4., True)
