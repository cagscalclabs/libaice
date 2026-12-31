"""Check documentation updates without requiring calculator binaries."""
import unittest
from results import END, SETS, START, render, replace_section


class ResultTests(unittest.TestCase):
    def setUp(self):
        groups = ("v6", "lang_only", "v7")
        keys = [k for _, keys in SETS for k in keys]
        self.qa = {g: {k: [7, 2, 1] for k in keys} for g in groups}
        self.qa["columns"] = ["matches", "different_answers", "declined"]
        self.qa["v7"]["broad_unknown"] = [0, 1, 8]
        self.report = {"subjects": {"DEMO": {"concepts": 4, "triples": 3}}}

    def test_combined_cyber_and_independent_denominators(self):
        self.qa["v7"]["heldout"] = [6, 0, 4]
        pages = render(self.qa, self.report)
        self.assertIn("| 13 | 2 | 5 |", pages["docs/index.md"])
        self.assertIn("declined 8 of 9", pages["docs/index.md"])
        self.assertIn("7 of 10 broader", pages["README.md"])
        self.assertIn("14 / 4 / 2 | 14 / 4 / 2 | 13 / 2 / 5", pages["docs/reasoning.md"])

    def test_mismatched_sets(self):
        self.qa["v6"]["broad"] = [1, 0, 0]
        with self.assertRaises(ValueError):
            render(self.qa, self.report)

    def test_invalid_counts(self):
        for bad in ([1, 0], [2, -1, 9], [1, 2, 7.0], [0, 0, 0]):
            self.qa["v7"]["indexed"] = bad
            with self.assertRaises(ValueError):
                render(self.qa, self.report)

    def test_idempotent_replacement(self):
        before = f"Heading\n{START}\nold\n{END}\nFootnote"
        after = replace_section(before, "new")
        self.assertEqual(after, before.replace("\nold\n", "\n\nnew\n\n"))
        self.assertEqual(replace_section(after, "new"), after)

    def test_invalid_markers(self):
        for text in ("", START, END+START, START+START+END):
            with self.assertRaises(ValueError):
                replace_section(text, "new")
