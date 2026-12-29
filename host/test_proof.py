import unittest
from bench import CASES, fragment_trial
from export_proof import STATES, tables, vectors
from policy import normalize, PHRASES, PATTERNS


class ProofTests(unittest.TestCase):
    def test_regressions(self):
        for intent, texts in CASES.items():
            for text in texts:
                self.assertEqual(normalize(text.encode("ascii"))[0], intent, text)

    def test_layout(self):
        self.assertEqual(len(STATES), 15)
        self.assertEqual(len(list(vectors())), 15 * (29 + len(PHRASES)))
        transitions, offsets, catalog, phrases = [data for label, data in tables()]
        self.assertEqual(len(transitions), 90)
        self.assertLess(max(transitions), len(STATES))
        self.assertEqual(len(offsets), 15)
        self.assertLess(max(offsets), len(catalog))
        self.assertEqual(fragment_trial()[0], len(catalog))
        for _ in (*PHRASES, *PATTERNS):
            length = phrases[1]
            self.assertEqual(phrases[1 + length], 0)
            phrases = phrases[2 + length:]
        self.assertEqual(phrases, b"\0")
