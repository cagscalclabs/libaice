import json
import unittest
from corpus import PROBES, TRAIN, EVAL, CHALLENGE
from golden import cases
from dialogue import DOMAINS, replies
from export_net import checksum, header, lexicon, payload
from natural import BLOCK
from neural import ACTIONS, CONTEXT, NAMES, WIDTH, MODEL, MATH, VOCAB, forward, infer, load, tokens, unpack


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()

    def test_weights(self):
        self.assertEqual(unpack([0x87, 0x0F, 0x91]), [7, -8, -1, 0, 1, -7])
        data = json.loads(MODEL.read_text())
        self.assertEqual(list(data["models"]), list(NAMES))
        for net in data["models"].values():
            self.assertEqual(sum(len(bytes.fromhex(row)) for row in net["head"]+net["embed"]),
                             (CONTEXT+2*ACTIONS)*WIDTH//2)
        for _, _, hidden, scores, _ in cases():
            self.assertTrue(all(0 <= x <= 15 for x in hidden))
            self.assertTrue(all(0 <= x <= WIDTH*15*15 for x in scores))
            direct = [sum(x*y for x,y in zip(hidden, row)) for row in self.model[1]]
            self.assertEqual([s-8*sum(hidden) for s in scores], direct)

    def test_prediction_depends_on_context(self):
        self.assertEqual(infer(self.model, "I tried that"), (0, 0))
        self.assertEqual(infer(self.model, "I tried that", (2, 1)), (4, 1))
        state = (0, 0)
        for text, expected in zip(("solve an equation", "3x+7=14", "i added 7"),
                                  ((2,1), (3,2), (5,2))):
            state = infer(self.model, text, state)
            self.assertEqual(state, expected)
        for p in range(6):
            for text in ("solve", "help", "i'm stuck"):
                self.assertNotIn(infer(self.model, text, (p,2))[0], (2,3))

    def test_invariance(self):
        for previous in range(6):
            for text in PROBES:
                self.assertEqual(infer(self.model, text, (previous,1)), (0,1))
            for n in (-75, 0, 7, 118):
                self.assertEqual(tokens(f"13Q + 4 = {n}"), [MATH])
                self.assertEqual(tokens(f"I added {n}"), tokens("I added 7"))
        self.assertEqual(tokens("help "*16), [])
        self.assertEqual(tokens("a "*32 + "help"), [])
        self.assertEqual(tokens("hello " + "a "*30 + "right"), [])
        for bad in ("", "  ", "hi\0", "ä", "a"*161):
            with self.assertRaises(ValueError):
                tokens(bad)

    def test_split(self):
        trained = {(p, t) for p, _, g in TRAIN for t in g.split("|")}
        for p, _, group in EVAL + CHALLENGE:
            for t in group.split("|"):
                self.assertNotIn((p,t), trained)

    def test_tie_and_margin(self):
        embed, _ = self.model
        self.assertEqual(forward((embed, [[1]*WIDTH]*ACTIONS), [1], 0)[2], 0)


class LexiconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [load(d, True) for d in range(len(NAMES))]

    def test_neutral_words_stay_out(self):
        for d, (_, _, words) in enumerate(self.models):
            self.assertFalse(words.keys() & (BLOCK | VOCAB.keys()))
            self.assertTrue(all(len(w) > 1 for w in words))
            for text in PROBES:
                for previous in range(ACTIONS):
                    self.assertEqual(infer(self.models[d], text, (previous, 1), d), (0, 1))

    def test_operands_do_not_matter(self):
        # Spelled numbers and single-letter names give identical features.
        for d, model in enumerate(self.models):
            for frame in ("i think it is {}", "my result was {}", "is it {}?", "the side is {} long"):
                seen = {tuple(tokens(frame.format(w), d, model[2]))
                        for w in ("two", "five", "zero", "hundred", "x", "b", "y")}
                self.assertEqual(len(seen), 1)

    def test_binary_format(self):
        """Decode the AppVar bytes independently and compare every word."""
        for d, (_, _, words) in enumerate(self.models):
            raw = lexicon(d)
            codes = [unpack(bytes(b ^ 0x88 for b in raw[i:i+12])) for i in range(0, 3072, 12)]
            table, found = raw[3072:], {}
            for k in range(26):
                at = table[2*k] | table[2*k+1] << 8
                while table[at]:
                    n = table[at]
                    word = chr(97+k) + table[at+1:at+n].decode()
                    found[word] = codes[table[at+n]]
                    at += n+1
            self.assertEqual(found, words)
            body = payload(d) + raw
            self.assertEqual(header(d)[8:10], len(body).to_bytes(2, "little"))
            self.assertEqual(tuple(header(d)[14:]), checksum(body))
            self.assertLessEqual(len(body)+16, 65500)

    def test_every_reply_is_a_question_or_invitation(self):
        for d in range(len(NAMES)):
            for action in range(ACTIONS):
                for text in replies(d, action):
                    self.assertTrue("?" in text or text.startswith("Tell me"), text)
                    self.assertFalse(any(c.isdigit() for c in text))
        self.assertTrue(all(len(topics) == 6 for topics in DOMAINS))


if __name__ == "__main__":
    unittest.main()
