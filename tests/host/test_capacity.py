"""Full-bank packaging and the boundary between training and evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import actions
import capacity
import context
import levels


class CapacityTests(unittest.TestCase):
    def test_full_rows_sorted_no_padding(self):
        size = capacity.BUDGET
        for remainder in range(6):
            base = bytes(size-6-12-remainder)
            data = capacity.pack(base,[(7,31,1,9),(8,1,2,29),(2,2,3,10)],"fixture")
            self.assertEqual(len(data),size-remainder)
            self.assertEqual(capacity.strip(data),base)
            self.assertEqual(data[len(base):],bytes([1,0,0,2,0,29,31,0,0,1,0,9,12,0])+b"WGT1")
        with self.assertRaises(ValueError):
            capacity.pack(b"",[],"empty")

    def test_semantic_checkpoints_and_holdouts(self):
        rows = [dict(fact="A slope measures steepness.",level=1)]
        entry = dict(index=1,id=1,question="What is slope?",supports=[])
        info = dict(facts=[entry])
        banks = {"ALGEBRA":(rows,info)}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for label in actions.LABELS[:-1]:
                for style in ("formal","conversational","short","informal"):
                    levels.write(run/"actions"/label/(style+".json"),["show @"])
            fake = Mock()
            variants = ["What measures steepness?", "Which quantity describes incline?",
                        "How steep is a line?", "What measures rise over run?"]
            fake.LLM.return_value.generate.return_value = [
                Mock(outputs=[Mock(text=json.dumps({"1":variants}))])]
            with patch.dict("sys.modules",{"vllm":fake}):
                levels.teach(run,4,"plan",banks)
                fake.LLM.assert_not_called()
                levels.teach(run,4,"train",banks)
                levels.teach(run,4,"train",banks)
                fake.LLM.assert_called_once()
            capacity.attach(run,"ALGEBRA",rows,info)
            self.assertEqual(entry["heldout"],variants[-1])
            self.assertIn(variants[0],context.questions(entry))
            self.assertNotIn(variants[-1],context.questions(entry))
            trained = {key for _,key,_ in context.term_weights(rows,[entry])}
            self.assertIn(context.STEM|context.token(context.stem("incline")),trained)
            self.assertNotIn(context.STEM|context.token(context.stem("rise")),trained)
            rows[0]["fact"] = "A slope describes incline."
            self.assertFalse(next(capacity.checkpoints(run,"ALGEBRA",rows,info))[0].exists())

    def test_reject_misaligned_questions(self):
        batch = {"2":{"question":"What is a firewall?"}}
        for response in [{}, {"1":["wrong id"]}, {"2":["what is a firewall?"]*5}]:
            with self.assertRaises(ValueError):
                capacity.questions(response,batch)
