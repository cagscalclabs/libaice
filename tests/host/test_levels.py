"""Exercise the v8 compiler and all four installation profiles with the C runtime."""
from pathlib import Path
import subprocess
import struct
import sys
import json
from unittest.mock import Mock, patch
import tempfile
import unittest
from zipfile import ZipFile

import actions
import capacity
import context
from levels import language_base, reason_base, conv, with_triggers, teacher_card, fingerprint, ROOT, compile_subject, merge, replay, facts, validate_card, parse_output, teach, rebuild_subject

ROWS = [{"fact":f, "level":i+1} for i,f in enumerate([
    "A firewall filters network traffic.",
    "Packet filtering checks source addresses.",
    "Stateful filtering tracks connection state."])]
CARDS = [dict(question=q,supports=s) for q,s in zip(
    ["What is a firewall?", "What is packet filtering?", "What is stateful filtering?"],
    [[2,3],[3],[]])]


def fixture(folder):
    with ZipFile(ROOT/"data/inputs/colab-v8.zip") as z:
        lang, reason = z.read("LANG.8xv"), z.read("REASON.8xv")
    files, info = compile_subject("CYBER",ROWS,CARDS,lang[78:82])
    for name,data in {**files,"LANG":lang,"REASON":reason}.items():
        (folder/(name+".8xv")).write_bytes(data)
    return files, info, lang, reason


class Levels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        cls.probe = cls.folder/"probe"
        subprocess.run(["cc","-O2","-Itests/host/qa","tests/host/qa/probe.c",
                        "src/lib/snark_math.c","-o",cls.probe],check=True,cwd=ROOT.parent)
        cls.files, cls.info, cls.lang, cls.reason = fixture(cls.folder)

    def ask(self, levels, *prompts,lang=True):
        paths = [self.folder/f"CYBER{i}.8xv" for i in levels]
        if lang:
            paths.append(self.folder/"LANG.8xv")
        return subprocess.run([self.probe,*paths],input="\n".join(prompts)+"\n",
                              text=True,capture_output=True,check=True).stdout.splitlines()

    def test_fenced_and_incomplete_responses(self):
        self.assertEqual(parse_output("```JSON\n"+json.dumps(ROWS)+"\n```", facts), ROWS)
        with self.assertRaises(ValueError):
            parse_output(json.dumps(ROWS)[:-1], facts)

    def test_math_escapes(self):
        raw = r'{"question":"What is \(\sin(\theta) + \frac{1}{2}\)?","supports":[2,],}'
        card = parse_output(raw, lambda x: teacher_card(x, [2]))
        self.assertEqual(card, dict(question=r"What is \(\sin(\theta) + \frac{1}{2}\)?", supports=[2]))
        value = [r'\theta', 'π ",]"', 'line\nbreak', r'C:\test']
        self.assertEqual(parse_output(json.dumps(value), list), value)
        with self.assertRaises(ValueError):
            parse_output(raw[:-1], dict)

    def test_failed_link_keeps_next_batch_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run/"facts").mkdir()
            (run/"facts/CYBER.json").write_text(json.dumps(ROWS))
            folder = run/"links/CYBER"/fingerprint(ROWS)
            fake = Mock()
            outputs = ["{"]*3 + [json.dumps(c) for c in CARDS[1:]]
            fake.LLM.return_value.generate.side_effect = [
                [Mock(outputs=[Mock(text=s,finish_reason="stop")])] for s in outputs]
            with patch("levels.SUBJECTS", {"CYBER":"Cyber"}), patch.dict(sys.modules, {"vllm":fake}):
                teach(run, 1, "links")
                teach(run, 1, "links")
            fake.LLM.assert_called_once()
            fallback = json.loads((folder/"1.json").read_text())
            self.assertTrue(fallback["fallback"])
            self.assertIn("firewall", fallback["question"])
            self.assertEqual(fallback["supports"], [])
            self.assertEqual(json.loads((folder/"3.json").read_text()), CARDS[2])

    def test_completed_subject_skips_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run/"facts").mkdir()
            (run/"facts/CYBER.json").write_text(json.dumps(ROWS))
            with patch("levels.SUBJECTS", {"CYBER":"Cyber"}), patch.dict(sys.modules, {"vllm":None}):
                teach(run, 1, "facts")

    def test_link_repair(self):
        q = "What does solving equations involve?"
        for raw, expected in [
            ([70,25,23,11,65,84,24,22,137], [70,25,23]),
            ([2,70], [70]), ([[]], []), ([2,3,4], []),
            ([True,25,"25",None,"70",70,3.0], [25,70]),
            (None, []),
        ]:
            card = teacher_card(dict(question=q,supports=raw), [70,25,23,11])
            self.assertEqual(card,dict(question=q,supports=expected))
        with self.assertRaises(ValueError):
            teacher_card({"question":"", "supports":[70]}, [70])

    def test_recover_rejected_links_without_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run/"facts").mkdir()
            (run/"facts/CYBER.json").write_text(json.dumps(ROWS))
            folder = Path("links/CYBER")/fingerprint(ROWS)
            (run/folder).mkdir(parents=True)
            (run/folder/"1.json").write_text(json.dumps(CARDS[0]))
            diagnostics = run/"diagnostics"/folder
            diagnostics.mkdir(parents=True)
            for i in (2,3):
                raw = dict(question=CARDS[i-1]["question"], supports=[[],9999])
                output = json.dumps(raw) if i == 3 else r'{"question":"What is \sin(x)?","supports":[]}'
                (diagnostics/f"{i}.json").write_text(json.dumps({"output":output}))
            with patch("levels.SUBJECTS", {"CYBER":"Cyber"}), patch.dict(sys.modules, {"vllm":None}):
                teach(run, 4, "links")
            self.assertEqual(json.loads((run/folder/"1.json").read_text()),CARDS[0])
            self.assertEqual(json.loads((run/folder/"2.json").read_text())["supports"],[])
            self.assertEqual(json.loads((run/folder/"3.json").read_text()),CARDS[2])

    def test_exported_firewall_definition(self):
        with ZipFile(ROOT/"data/inputs/colab-v8.zip") as source:
            rows = json.loads(source.read("facts/CYBER.json"))
            info = json.loads(source.read("report.json"))["CYBER"]
            lang = source.read("LANG.8xv")
        files = rebuild_subject("CYBER", rows, info, lang[78:82])
        with tempfile.TemporaryDirectory() as d:
            for name, data in {**files, "LANG":lang, "REASON":self.reason}.items():
                (Path(d)/(name+".8xv")).write_bytes(data)
            for names in (["CYBER1","LANG"], [*files,"LANG","REASON"]):
                paths = [Path(d)/(name+".8xv") for name in names]
                result = subprocess.run([self.probe,*paths], check=True, capture_output=True,
                                        input="What is a firewall?\nWhat is a firewll\n", text=True)
                self.assertEqual(result.stdout.splitlines(), [rows[102]["fact"]]*2)

    def test_algebra_solve_for_in(self):
        with ZipFile(ROOT/"data/inputs/colab-v8.zip") as source, tempfile.TemporaryDirectory() as tmp:
            files = [source.extract(f"packs/ALGEBRA/ALGEBRA{i}.8xv",tmp) for i in (1,2,3)]
            lang = source.extract("LANG.8xv",tmp)
            reason = source.extract("REASON.8xv",tmp)
            for profile in ([files[0],lang], [*files,lang,reason]):
                result = subprocess.run([self.probe,*profile], text=True, capture_output=True,
                                        input="solve for x in -2x+8=32\nSolve for Y in -2y + 8 = 32?\nx+x=x\n",
                                        check=True)
                self.assertEqual([line.split(".")[0] for line in result.stdout.splitlines()],
                                 ["x = -12", "y = -12", "x = 0"])

    def test_weighted_actions(self):
        lang = with_triggers(self.lang)
        self.assertEqual(with_triggers(lang),lang)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"LANG.8xv").write_bytes(lang)
            def ask(name, prompt):
                files, _ = compile_subject(name, ROWS, CARDS, lang[78:82])
                paths = []
                for var, data in files.items():
                    path = folder/(var+".8xv")
                    path.write_bytes(data)
                    paths.append(path)
                return subprocess.run([self.probe,*paths,folder/"LANG.8xv"],input=prompt,
                                      capture_output=True,text=True,check=True).stdout.splitlines()

            questions = ["solve for x in -2x+8=32", "Tell me HOW to find x in -2x+8=32",
                         "find y in 2x=4", "what does solve for x mean in 2x=4?",
                         "explain 2x+3=7", "how to solve 2x=6"]
            answers = ask("ALGEBRA","\n".join(questions))
            self.assertTrue(answers[0].startswith("x = -12."))
            self.assertEqual(answers[1],"Collect terms: -2x = 24. Divide both sides by -2. x = -12.")
            self.assertTrue(all(a.startswith("No matching") for a in answers[2:4]))
            self.assertTrue(all(a.startswith("Collect terms") for a in answers[4:]))
            self.assertTrue(ask("CYBER",questions[-1])[0].startswith("x = 3."))
            self.assertEqual(ask("CYBER","what is a firewall?\ntell me how it works")[-1],
                             ROWS[1]["fact"])

    def test_weighted_paraphrase_reader(self):
        rows = ROWS+[dict(fact=f"Protocol number {j} carries messages.",level=1) for j in range(90)]
        cards = CARDS+[dict(question=f"Which protocol has number {j}?",supports=[]) for j in range(90)]
        files, info = compile_subject("CYBER",rows,cards,self.lang[78:82])
        # The two words are absent from the original vocabulary and facts.
        info["facts"][0]["variants"] = ["Which perimeter gateway shields computers?"]
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for var,raw in files.items():
                level = int(var[-1])
                body = raw[74:-2]
                with patch.object(capacity,"BUDGET",len(body)+6+6*(500 if level==1 else 12)):
                    weights = [r[1:] for r in capacity.postings("CYBER",rows,info)
                               if r[0] == level-1]
                    data = bytearray(capacity.pack(body,weights,var))
                data[23] |= 4
                struct.pack_into("<H",data,21,len(data)-24)
                path = Path(tmp)/(var+".8xv")
                path.write_bytes(capacity.wrap(var,data))
                paths.append(path)
            paths.append(self.folder/"LANG.8xv")
            out = subprocess.check_output([self.probe,*paths],
                  input="which perimeter gateway?\nmore detail\n",text=True)
            self.assertEqual(out.splitlines(),[row["fact"] for row in ROWS[:2]])
            self.assertTrue(self.ask("123","which perimeter gateway?")[0].startswith("No matching"))

    def test_cross_level_ambiguity_and_distinct_coverage(self):
        files, _ = compile_subject("CYBER", ROWS, CARDS, self.lang[78:82])
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for var in ("CYBER1","CYBER2"):
                body = files[var][74:-2]
                # Equal, strong matches in two independently installed levels.
                weights = [(1,context.STEM|context.token(context.stem(w)),1,180) for w in ("perimeter","gateway")]
                with patch.object(capacity,"BUDGET",len(body)+18):
                    data = bytearray(capacity.pack(body,weights,var))
                data[23] |= 4
                struct.pack_into("<H",data,21,len(data)-24)
                path = Path(tmp)/(var+".8xv")
                path.write_bytes(capacity.wrap(var,data))
                paths.append(path)
            def query(prompt, levels):
                return subprocess.check_output([self.probe,*paths[:levels],self.folder/"LANG.8xv"],
                                               input=prompt+"\n",text=True).strip()
            self.assertEqual(query("perimeter gateway",1),ROWS[0]["fact"])
            # One known word answers alone, but not as a small part of a request.
            self.assertEqual(query("perimeter",1),ROWS[0]["fact"])
            self.assertTrue(query("perimeter zebra quartz",1).startswith("No matching"))
            self.assertTrue(query("perimeter perimeter zebra quartz",1).startswith("No matching"))
            self.assertTrue(query("perimeter gateway",2).startswith("Several entries"))
            self.assertEqual(query("what is a firewall",2),ROWS[0]["fact"])

    def test_sparse_weights_round_trip(self):
        dense = actions.train({})
        packed = actions.compress(dense)
        self.assertEqual(packed[-4:],b"ACT2")
        self.assertLess(len(packed),len(dense))
        self.assertEqual(int.from_bytes(packed[-6:-4],"little"),len(packed)-6)
        columns = len(actions.LABELS)
        matrix = columns*8
        offsets = struct.unpack_from(f"<{actions.WIDTH+1}H",packed,matrix)
        data = packed[matrix+2*len(offsets):-6]
        self.assertEqual(len(data),offsets[-1])
        decoded = bytearray(packed[:matrix])
        for start,end in zip(offsets,offsets[1:]):
            row = bytearray(columns)
            records = iter(data[start:end])
            for code in records:
                value = code&15
                row[code>>4] = next(records) if value==8 else value if value<8 else value+240
            decoded.extend(row)
        self.assertEqual(decoded,dense[:-4])

    def test_shared_dictionary_required(self):
        lang = with_triggers(self.lang)
        files,info = compile_subject("CYBER",ROWS,CARDS,lang[78:82],shared=True)
        self.assertTrue(files["CYBER1"][74+23]&2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = []
            for name,data in {**files,"LANG":lang}.items():
                path = folder/(name+".8xv")
                path.write_bytes(data)
                paths.append(path)
            prompts = "define a firewall\ngo deeper\ncarry on\n"
            self.assertEqual(subprocess.check_output([self.probe,*paths],input=prompts,
                             text=True).splitlines(),[row["fact"] for row in ROWS])
            paths[-1].write_bytes(conv.wrap_ti8x([conv.build_var_entry("LANG",language_base(self.lang))]))
            self.assertEqual(subprocess.run([self.probe,*paths],input=prompts,text=True).returncode,3)

    def test_action_matrix(self):
        model = actions.train({})
        self.assertEqual(len(model),13*(1024+8)+4)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lang = with_triggers(self.lang)
            reason = conv.wrap_ti8x([conv.build_var_entry("REASON",reason_base(self.reason)+actions.compress(model))])
            rows = ROWS + [dict(level=2,fact="A firewall applies rules to packets.")]
            cards = CARDS + [dict(question="How firewall?", supports=[])]
            files,_ = compile_subject("CYBER",rows,cards,lang[78:82])
            paths = []
            for name, data in {**files,"LANG":lang,"REASON":reason}.items():
                path = folder/(name+".8xv")
                path.write_bytes(data)
                paths.append(path)
            def chat(*prompts, reasoning=True):
                return subprocess.run([self.probe,*(paths if reasoning else paths[:-1])],
                    input="\n".join(prompts),text=True,capture_output=True,check=True).stdout.splitlines()
            definition, packet, state, mechanism = [r["fact"] for r in rows]
            self.assertEqual(chat("what exactly is a firewll","go deeper","carry on"),
                             [definition,packet,state])
            self.assertEqual(chat("Hey, could you please define a firewall for me?",
                                  "can you tell me more about it"),[definition,packet])
            self.assertEqual(chat("would you mind explaining a firewall, please?"),[mechanism])
            # No LANG frame or trigger matches this wording.
            wording = "show the working for 2x+5=33"
            self.assertTrue(chat(wording)[0].startswith("Collect terms"))
            self.assertFalse(chat(wording,reasoning=False)[0].startswith("Collect terms"))
            self.assertEqual(chat("break down firewall", reasoning=False),[definition])
            self.assertEqual(chat("break down firewall","define firewall"),[mechanism,definition])
            self.assertEqual(chat("compare a firewall and packet filtering"),[definition+" "+packet])
            self.assertEqual(chat("can you elaborate"),["Ask about a topic first."])
            self.assertEqual(chat("what is a firewall","give me an example")[-1],
                             "No indexed example for this fact.")
            self.assertTrue(chat("solve for x in -2x+8=32","how did you get that")[-1]
                            .startswith("Collect terms: -2x = 24."))
            self.assertEqual(chat("define firewall","define packet filtering","give me the short version")[-1],packet)

    def test_action_generation_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            fake = Mock()
            sample = Mock(outputs=[Mock(text='["describe @ please"]')])
            fake.LLM.return_value.generate.side_effect = lambda prompts,*a,**kw: [sample]*len(prompts)
            with patch.dict(sys.modules,{"vllm":fake}):
                teach(run,8,"actions")
                teach(run,8,"actions")
            fake.LLM.assert_called_once()
            self.assertEqual(len(list((run/"actions").glob("*/*.json"))),48)
            with self.assertRaises(ValueError):
                actions.samples(["no placeholder", "two @ @"])

    def test_neural_math_routing(self):
        # These phrasings are outside the training templates.
        cases = [
            ("I need x from -2x+8=32", "x = -12."),
            ("could you isolate z from 2z+4=10", "z = 3."),
            ("if 3x-1=8 whats x", "x = 3."),
            ("get me the value of 25/5", "5."),
        ]
        for prompt, prefix in cases:
            with self.subTest(prompt=prompt):
                self.assertTrue(self.ask("123",prompt)[0].startswith(prefix))
        for prompt in ("what does x mean in 2x=4", "what kind of equation is 5x-1=7?",
                       "tell me about TI-84", "solve for y in x+2=4"):
            with self.subTest(prompt=prompt):
                self.assertTrue(self.ask("123",prompt)[0].startswith("No matching"))

    def test_equations_in_any_subject(self):
        prompts = ["solve for x: 2x + 3 = 7", "3(x+1)=9", "x/2 = 3", "0.5x = 2",
                   "3y + 1 = y + 2", "2x+1=8 for x", "x + 2 = x + 3", "x = x+0"]
        prefixes = ["x = 2.", "x = 2.", "x = 6.", "x = 4.", "y = 1/2.", "x = 7/2.",
                    "No solution", "Infinite solutions"]
        for profile in ("1","13","123"):
            for result,prefix in zip(self.ask(profile,*prompts),prefixes,strict=True):
                self.assertTrue(result.startswith(prefix),result)
        for prompt in ("x^2=9","x+y=3","x/0=2","x=1=2","x/2=3 for y"):
            self.assertFalse(self.ask("1",prompt)[0].startswith("x = "))

    def test_context_survives_misses_and_math(self):
        answers = self.ask("123", "What is a firewall?", "unknownword", "2x=4", "repeat",
                           "how does it work?", "more detail", "back", "previous topic")
        self.assertEqual(answers[3:], [ROWS[i]["fact"] for i in (0,1,2,1,0)])
        self.assertEqual(self.ask("1","what is a firewall?", "how does it work?")[-1],
                         ROWS[0]["fact"])
        self.assertTrue(self.ask("1","repeat")[0].startswith("Ask about"))

    def test_profiles(self):
        self.assertEqual(replay(self.probe,self.folder,self.files,self.lang,self.reason,
                                ROWS,self.info["facts"]),
                         {"1":[1,1],"12":[2,2],"13":[2,2],"123":[3,3]})

    def test_links_and_absent_level(self):
        q = "What is a firewll?"
        self.assertEqual(self.ask("123",q,"more detail","more detail","support"),
                         [r["fact"] for r in ROWS]+[ROWS[0]["fact"]])
        self.assertEqual(self.ask("13",q,"more details")[-1],ROWS[2]["fact"])
        self.assertTrue(self.ask("1",q,"more detail")[-1].startswith("No supporting"))

    def test_requires_core_and_lang(self):
        for parts,lang in [("23",True),("3",True),("1",False)]:
            with self.assertRaises(subprocess.CalledProcessError) as cm:
                self.ask(parts,"hello",lang=lang)
            self.assertEqual(cm.exception.returncode,3)

    def test_mixed_family(self):
        p = self.folder/"CYBER2.8xv"
        original = p.read_bytes()
        bad = bytearray(original)
        bad[74+17] ^= 1
        try:
            p.write_bytes(bad)
            self.assertTrue(self.ask("12","what is a firewall","support")[-1].startswith("No supporting"))
        finally:
            p.write_bytes(original)

    def test_invalid_metadata(self):
        for item in [True,0,4,"1"]:
            with self.assertRaises(ValueError):
                facts([dict(fact="x",level=item)])
        with self.assertRaises(ValueError):
            validate_card(dict(question="What is a firewall?", supports=[10]),[2,3])
        with self.assertRaises(ValueError):
            compile_subject("TOOLONG8",ROWS,CARDS,b"abcd")
        self.assertEqual(merge([ROWS,ROWS]),ROWS)

    def test_overflow_keeps_valid_references(self):
        rows = ROWS+[dict(fact="A network device has number "+str(i),level=1) for i in range(15)]
        cards = CARDS+[dict(question="Device number "+str(i),supports=[2]) for i in range(15)]
        files, info = compile_subject("CYBER",rows,cards,b"abcd",limit=650)
        self.assertTrue(info["overflow"])
        self.assertEqual(len(info["facts"])+len(info["overflow"]),len(rows))
        ids = {row["id"] for row in info["facts"]}
        self.assertTrue(all(set(row["supports"]) <= ids for row in info["facts"]))
        self.assertTrue(all(len(f)<=650+100 for f in files.values()))


if __name__ == "__main__":
    fixture(Path(sys.argv[1]))
