import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import packs
from policy import complete


class PackTests(unittest.TestCase):
    question = b"What is a register?"
    answer = b"A register is a small storage location inside the CPU."

    def setUp(self):
        key = Ed25519PrivateKey.generate()
        self.dev = packs.developer("AIez80", self.question, self.answer, key)
        self.files = {"AIez80": self.dev, "Study": packs.educational("Study")}
        self.session = packs.Session(self.files, key.public_key().public_bytes_raw())

    def test_scoped_override(self):
        s = self.session
        s.prompt(b"help")
        before = s.state
        self.assertEqual(s.prompt_ex(self.question, "AIez80"), self.answer + b"\0")
        self.assertEqual(s.state, before)
        self.assertEqual(s.prompt(self.question), complete(self.question)[0])
        self.assertEqual(s.prompt_ex(self.question, "Study"), complete(self.question)[0])
        self.assertEqual(s.prompt_ex(b"Is x = 4 correct?", "AIez80"), complete(b"?")[0])
        self.assertEqual(s.state.hints, 1)

    def test_single_slot(self):
        with patch("packs._load", wraps=packs._load) as load:
            for name in ("AIez80", "AIez80", "Study", "Study", "AIez80"):
                self.session.prompt_ex(self.question, name)
            self.assertEqual(load.call_count, 3)

    def test_replacement_and_forgery(self):
        s = self.session
        s.prompt_ex(self.question, "AIez80")
        old = s._cache
        other = Ed25519PrivateKey.generate()
        for bad in [None, self.dev[:-1], self.dev + b"!", b"x" * 65536,
                    packs.developer("AIez80", self.question, self.answer, other)]:
            self.files["AIez80"] = bad
            with self.assertRaises(ValueError):
                s.prompt_ex(self.question, "AIez80")
            self.assertIs(s._cache, old)
        for i in range(len(self.dev)):
            data = bytearray(self.dev)
            data[i] ^= 1
            self.files["AIez80"] = bytes(data)
            with self.assertRaises(ValueError):
                s.prompt_ex(self.question, "AIez80")
        self.files["AIez80"] = packs.educational("AIez80")
        self.assertEqual(s.prompt_ex(self.question, "AIez80"), complete(self.question)[0])

    def test_atomic_switch(self):
        s = self.session
        s.prompt_ex(b"help", "Study")
        before = s.state, s._cache
        for text, cap in [(self.question, len(self.answer)), (b"help", 1), (b"x"*161, 128)]:
            with self.assertRaises(ValueError):
                s.prompt_ex(text, "AIez80", cap)
            self.assertEqual((s.state, s._cache), before)
        self.files["Alias"] = self.files["Study"]
        for name in ("Alias", "Missing", "", "A"*9, "a\0"):
            with self.assertRaises(ValueError):
                s.prompt_ex(self.question, name)
        self.assertEqual(s.prompt_ex(self.question, "AIez80", len(self.answer)+1),
                         self.answer + b"\0")
