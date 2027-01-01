"""Check documentation updates without requiring calculator binaries."""
import unittest
from results import END, START, render, replace_section


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(counts=[1,1,1],
                         facts=[dict(id=(i<<14)+1,aliases=["question"]) for i in range(3)],
                         replay={k:[len(k),len(k)] for k in ("1","12","13","123")},
                         alias_replay={k:[len(k),len(k)] for k in ("1","12","13","123")})
        self.report = {"DEMO":self.meta}

    def test_profiles(self):
        pages = render(self.report)
        self.assertIn("| 1 + 3 | 2 / 2 | 2 / 2 |", pages["docs/index.md"])
        self.assertIn("3 of 3 indexed", pages["README.md"])

    def test_mismatched_sets(self):
        self.meta["alias_replay"]["123"] = [2,2]
        with self.assertRaises(ValueError):
            render(self.report)

    def test_invalid_counts(self):
        for bad in ([1,0], [-1,1], [1.0,1], [0,0]):
            self.meta["replay"]["1"] = bad
            with self.assertRaises(ValueError):
                render(self.report)

    def test_idempotent_replacement(self):
        before = f"Heading\n{START}\nold\n{END}\nFootnote"
        after = replace_section(before, "new")
        self.assertEqual(after, before.replace("\nold\n", "\n\nnew\n\n"))
        self.assertEqual(replace_section(after, "new"), after)

    def test_invalid_markers(self):
        for text in ("", START, END+START, START+START+END):
            with self.assertRaises(ValueError):
                replace_section(text, "new")
