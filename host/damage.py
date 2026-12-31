"""Build damaged copies of the model AppVars for the CE rejection test."""
import json
from pathlib import Path
import subprocess

out = Path("proof/bin/damage")
out.mkdir(parents=True, exist_ok=True)
source = lambda name: Path("obj/minimal", name + ".bin").read_bytes()
flipped = bytearray(source("AIWORDS"))
flipped[-100] ^= 1
cases = {"AIWORDS": bytes(flipped), "AIMATH": source("AIMATH")[:-1],
         "AISCI": source("AIBLUE"), "AIEZ80": source("AIEZ80")}
for name, data in cases.items():
    raw = out/(name + ".bin")
    raw.write_bytes(data)
    subprocess.run(["convbin", "-j", "bin", "-k", "8xv", "-r", "-n", name, "-i", str(raw),
                    "-o", str(out/(name + ".8xv"))], check=True, stdout=subprocess.DEVNULL)
config = json.loads(Path("proof/autotest.json").read_text())
config["transfer_files"] = ["../clibs.8xg", "../libaice.8xv", *(n + ".8xv" for n in cases), "../AIDAMAGE.8xp"]
config["target"]["name"] = "AIDAMAGE"
config["sequence"] = ["delay|5000", "action|launch", "delay|2000", "hashWait|1"]
(out/"autotest.json").write_text(json.dumps(config))
