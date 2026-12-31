"""Run with make test."""
import unittest
from reason_preview import Edge, consequences, geometry_fixture, prove
from import_v7 import clean_frames

LINK = Edge("rectangle", "subclass", "parallelogram", 1)
PROP = Edge("parallelogram", "always_has", "equal opposite sides", 2)


class ProofTests(unittest.TestCase):
    def test_chain(self):
        self.assertEqual(prove([PROP, LINK], "rectangle", PROP.target),
                         ("yes", {"yes": (1, 2)}))

    def test_no_converse(self):
        child = Edge("rectangle", "always_has", "right angles", 3)
        self.assertEqual(prove([LINK, child], "parallelogram", child.target)[0], "unknown")

    def test_no_guess(self):
        for relation in ("related", "example", "often_has", "can"):
            edge = Edge(LINK.subject, relation, LINK.target, 1)
            self.assertEqual(prove([edge, PROP], "rectangle", PROP.target)[0], "unknown")

    def test_no_inference_from_edited_sentence(self):
        self.assertEqual(geometry_fixture({1: "A rectangle is sometimes a parallelogram."}), [])

    def test_missing_or_negative(self):
        negative = Edge("rectangle", "always_has", "five sides", 4, True)
        self.assertEqual(prove([negative], "rectangle", "five sides")[0], "no")
        self.assertEqual(prove([negative], "rectangle", "six sides")[0], "unknown")

    def test_conflicting_property(self):
        contrary = Edge("rectangle", "always_has", PROP.target, 5, True)
        for edges in ([LINK, PROP, contrary], [contrary, PROP, LINK]):
            self.assertEqual(prove(edges, "rectangle", PROP.target)[0], "conflict")

    def test_conflicting_type(self):
        contrary = Edge("rectangle", "subclass", "parallelogram", 6, True)
        self.assertEqual(prove([LINK, contrary, PROP], "rectangle", PROP.target)[0], "conflict")

    def test_prefer_shorter_proof(self):
        direct = Edge("rectangle", "always_has", PROP.target, 3)
        self.assertEqual(prove([LINK, PROP, direct], "rectangle", PROP.target),
                         ("yes", {"yes": (3,)}))

    def test_only_indirect_properties_count(self):
        self.assertEqual(len(list(consequences([LINK, PROP]))), 1)
        direct = Edge("rectangle", "always_has", PROP.target, 8)
        self.assertEqual(list(consequences([LINK, PROP, direct])), [])

    def test_filter_preserves_valid_plans(self):
        valid = b"RSN7abcd" + bytes([1, 0, 20]) + b" what is its purpose"
        bad = b" what is its standard measurement"
        data = valid + bytes([1, 0, len(bad)]) + bad
        self.assertEqual(clean_frames(data), (valid, ["@"+bad.decode()]))
        with self.assertRaises(ValueError):
            clean_frames(data[:-1])

    def test_budget(self):
        self.assertEqual(prove([LINK, PROP]*13, "rectangle", PROP.target)[0], "limit")


if __name__ == "__main__":
    unittest.main()
