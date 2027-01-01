"""Facts taught with ai_Train, using the production reader and a writable FILEIOC shim."""
import unittest

import test_context

FACTS = test_context.FACTS
MISS = "No matching entry in this pack."
LAMP = "The heat lamp is stored in cabinet nine."


class Train(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_context.Context.setUpClass.__func__(cls)

    chat = test_context.Context.chat

    def test_links_the_prompt_that_had_no_answer(self):
        replies = self.chat("who feeds the class hamster", "/train Priya and Sam do it on Fridays.",
                            "/new", "who feeds the class hamster", "who feeds the hamster")
        self.assertEqual(replies[:2], [MISS,"0"])
        self.assertEqual(replies[2:], ["Priya and Sam do it on Fridays."]*2)

    def test_answers_new_wordings_without_any_chat(self):
        for prompt in ("where is the heat lamp", "which cabinet has the lamp"):
            self.assertEqual(self.chat("/train "+LAMP, prompt), ["0",LAMP])

    def test_leaves_unrelated_answers_alone(self):
        before = self.chat(*(q for q,_,_ in FACTS))
        self.assertEqual(self.chat("what is mitosis", "/train "+LAMP, "/new", *(q for q,_,_ in FACTS))[2:], before)

    def test_keeps_the_indexed_answer(self):
        note = "Mitosis is on the Friday quiz."
        reply = self.chat("what is mitosis", "/train "+note, "what is mitosis")[-1]
        self.assertEqual(reply, note+" "+FACTS[0][1])

    def test_pronoun_takes_the_topic(self):
        self.assertEqual(self.chat("what is a ribosome", "/train They are on page 40 of the textbook.", "/new",
                                   "which textbook page covers ribosomes")[-1],
                         "They are on page 40 of the textbook.")

    def test_follow_up_and_repeat(self):
        replies = self.chat("/train "+LAMP, "where is the heat lamp", "which cabinet is it in", "repeat")
        self.assertEqual(replies[1:], [LAMP]*3)

    def test_general_facts_reach_every_session(self):
        replies = self.chat("/general "+LAMP, "where is the heat lamp", "/open LibAITrn",
                            "where is the heat lamp", "what is mitosis", "2x+3=9")
        self.assertEqual(replies[:5], ["0",LAMP,"0",LAMP,"No matching entry."])
        self.assertIn("x = 3", replies[5])

    def test_subject_facts_stay_in_the_subject(self):
        self.assertEqual(self.chat("/train "+LAMP, "/open LibAITrn", "where is the heat lamp")[-1],
                         "No matching entry.")

    def test_teaching_again_updates_in_place(self):
        # The room left fits the weights of a known fact, but not a new one.
        replies = self.chat("/train "+LAMP, "who warms the gecko", "/room 170", "/train "+LAMP,
                            "/room 170", "/train A new fact about the reptile tank.", "/new", "who warms the gecko")
        self.assertEqual(replies, ["0",MISS,"0","7",LAMP])

    def test_interrupted_write_keeps_earlier_facts(self):
        other = "The gecko tank is beside the window."
        # Enough room for the fact but not for the new count.
        room = 161+len(other)+1+1
        replies = self.chat("/train "+LAMP, f"/room {room}", "/train "+other, "/room 9999",
                            "where is the heat lamp", "where is the gecko tank", "/train "+other,
                            "where is the gecko tank", "where is the heat lamp")
        self.assertEqual(replies, ["0","7",LAMP,MISS,"0",other,LAMP])

    def test_rejects_bad_statements(self):
        self.assertEqual(self.chat("/train  ", "/train the of and", "/train "+"word "*50+"x"), ["2","2","4"])
        self.assertEqual(self.chat("/train "+("word "*50).strip()), ["0"])


if __name__ == "__main__":
    unittest.main()
