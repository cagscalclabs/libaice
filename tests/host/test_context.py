"""Topic memory, follow-ups and bank cleanup, using a small ranked pack."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import capacity
import context
from levels import ROOT, compile_subject, rebuild_subject

FACTS = [
    ("What is mitosis?", "Mitosis is cell division that makes two identical cells.", 1),
    ("What are the phases of mitosis?", "The phases of mitosis are prophase, metaphase, anaphase and telophase.", 1),
    ("What is meiosis?", "Meiosis is cell division that makes four varied gametes.", 1),
    ("What are the phases of meiosis?", "The phases of meiosis repeat prophase through telophase twice.", 2),
    ("What is a ribosome?", "Ribosomes build proteins.", 1),
    ("Where do ribosomes occur?", "Ribosomes are located in the cytoplasm.", 2),
    ("How do mitosis and meiosis compare?", "Mitosis keeps the chromosome number while meiosis halves it.", 3),
    ("What does chlorophyll absorb?", "Chlorophyll absorbs light.", 3),
]


def fill_what_fits(body, candidates, label, real=capacity.pack):
    """These fixtures are far too small to fill an AppVar."""
    rows = list(candidates)
    with patch.object(capacity, "BUDGET", len(body)+6+6*len(rows)):
        return real(body, rows, label)


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        folder = Path(cls.tmp.name)
        cls.probe = folder/"probe"
        subprocess.run(["cc", "-O2", "-Itests/host/qa", "tests/host/qa/probe.c",
                        "src/lib/snark_math.c", "-o", cls.probe], check=True, cwd=ROOT.parent)
        with ZipFile(ROOT/"data/inputs/colab-v8.zip") as z:
            lang, reason = z.read("LANG.8xv"), z.read("REASON.8xv")
        rows = [dict(fact=f, level=n) for _, f, n in FACTS]
        cards = [dict(question=q, supports=[]) for q, _, _ in FACTS]
        _, info = compile_subject("BIO", rows, cards, lang[78:82])
        with patch.object(capacity, "pack", fill_what_fits):
            lang, reason = capacity.shared({"BIO": (rows, info)}, lang, reason)
            files = rebuild_subject("BIO", rows, info, lang[78:82], ranked=True)
            files = capacity.subject("BIO", rows, info, files)
        cls.paths = []
        for name, data in {**files, "LANG": lang, "REASON": reason}.items():
            cls.paths.append(folder/(name+".8xv"))
            cls.paths[-1].write_bytes(data)

    def chat(self, *prompts):
        return subprocess.run([self.probe, *self.paths], input="\n".join(prompts)+"\n",
                              text=True, capture_output=True, check=True).stdout.splitlines()

    def test_follow_up_uses_topic_and_synonym(self):
        # "stages" occurs in no fact. REASON relates it to "phases".
        self.assertEqual(self.chat("what is mitosis", "what are its stages")[-1], FACTS[1][1])

    def test_switch_keeps_the_request(self):
        self.assertEqual(self.chat("what is mitosis", "what are its stages", "what about meiosis")[-1],
                         FACTS[3][1])

    def test_compares_the_last_two_topics(self):
        self.assertEqual(self.chat("what is mitosis", "what is meiosis", "how are they different")[-1],
                         FACTS[6][1])

    def test_where_and_misses_stay_on_topic(self):
        replies = self.chat("what is a ribosome", "where are they", "what do they absorb")
        self.assertEqual(replies[1], FACTS[5][1])
        self.assertEqual(replies[2], "Nothing indexed on that for ribosome.")

    def test_forget_clears_the_topic(self):
        self.assertEqual(self.chat("what is mitosis", "/new", "what is it")[-1], "Ask about a topic first.")

    def test_back_returns_to_the_earlier_topic(self):
        self.assertEqual(self.chat("what is mitosis", "what is meiosis", "back", "what are its stages")[-1],
                         FACTS[1][1])

    def test_lone_property_stays_on_topic(self):
        self.assertEqual(self.chat("what is a ribosome", "what are the stages")[-1],
                         "Nothing indexed on that for ribosome.")

    def test_who_and_when_need_an_origin(self):
        for prompt in ("who first saw a ribosome", "when was mitosis first seen"):
            self.assertEqual(self.chat(prompt)[-1], "No matching entry in this pack.")

    def test_new_question_replaces_the_topic(self):
        self.assertEqual(self.chat("what is mitosis", "what does chlorophyll absorb")[-1], FACTS[7][1])

    def test_typos(self):
        for wrong in ("mitosys", "mitsis", "mitossis", "mitoiss"):
            self.assertEqual(self.chat("what is "+wrong)[-1], FACTS[0][1], wrong)

    def test_clean_merges_fragments_and_renumbers(self):
        rows = [dict(fact=f, level=1) for f in (
            "Meiosis is the process of cell division that makes",
            "Understand the basics of cells.",
            "Meiosis is the process of cell division that makes gametes.",
            "x > y means x is larger.", "y > x means x is larger.")]
        info = dict(counts=[5, 0, 0], facts=[
            dict(index=i+1, id=i+1, question=f"Question number {i}?", supports=s)
            for i, s in enumerate(([3], [1], [1, 2], [2], [3]))])
        context.clean(rows, info)
        self.assertEqual([(f["index"], f["id"], f["supports"]) for f in info["facts"]],
                         [(3, 1, []), (4, 2, []), (5, 3, [1])])
        self.assertEqual(info["facts"][0]["variants"], ["Question number 0?"])
        self.assertEqual(info["counts"], [3, 0, 0])
        self.assertEqual([p["merged"] for p in info["pruned"]], [3, None])

    def test_training_keeps_the_record_set(self):
        rows = [dict(fact=f,level=n) for _,f,n in FACTS]
        entries = [dict(index=i+1,id=i+1,question=q) for i,(q,_,_) in enumerate(FACTS)]
        before = {(f,k) for f,k,_ in context.term_weights(rows,entries)}
        after = {(f,k):w for f,k,w in context.train(rows,entries)}
        self.assertEqual(before,set(after))
        self.assertTrue(all(0<=w<=255 for w in after.values()))
        self.assertEqual(after,{(f,k):w for f,k,w in context.train(rows,entries)})

    def test_who_in_the_present_is_an_ordinary_question(self):
        self.assertEqual(self.chat("who or what builds proteins in ribosomes")[-1], FACTS[4][1])

    def test_stems(self):
        for a, b in [("decay", "decays"), ("bit", "bits"), ("logarithm", "logarithmic"),
                     ("isotope", "isotopes"), ("cosine", "cosines")]:
            self.assertEqual(context.stem(a), context.stem(b))


if __name__ == "__main__":
    unittest.main()
