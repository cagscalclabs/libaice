"""Stage the tested calculator bundle, SDK and user documentation."""
import json
import re
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from results import BUNDLE, render

ROOT = Path(__file__).resolve().parents[2]


def assemble(root):
    source = root/"bin"/BUNDLE
    destination = root/"release"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir()
    with ZipFile(source) as bundle:
        subjects = json.loads(bundle.read("report.json"))
        render(subjects)
        files = ["LIBAICE.8xv", "AICHAT.8xp", "LANG.8xv", "REASON.8xv",
                 "INSTALL.txt", "report.json", "actions.json"]
        for name in subjects:
            if not re.fullmatch("[A-Z][A-Z0-9]{0,6}", name):
                raise ValueError("Invalid subject name")
            files.append(f"facts/{name}.json")
            for level in (1,2,3):
                var = f"{name}{level}"
                file = f"packs/{name}/{var}.8xv"
                data = bundle.read(file)
                if (data[60:68].rstrip(b"\0") != var.encode() or data[74:79] != b"LAIP\x08"
                        or data[80] != level-1):
                    raise ValueError(f"Expected engine revision v8 pack {var}")
                files.append(file)
        if len(files) != len(bundle.namelist()) or set(files) != set(bundle.namelist()):
            raise ValueError("Unexpected bundle contents")
        for file in files:
            if file.endswith(".8xv") and file!="LIBAICE.8xv":
                data = bundle.read(file)
                if not 63995 <= len(data)-76 <= 64000 or data[-6:-2]!=b"WGT1":
                    raise ValueError(f"Incomplete weight index for {file}")
            path = destination/file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(file))

    extras = {"src/libaice.h":"sdk/include/libaice.h",
              "bin/LIBAICE.lib":"sdk/lib/libload/libaice.lib",
              "LICENSE":"LICENSE"}
    for doc in (root/"docs").glob("*.md"):
        extras["docs/"+doc.name] = "docs/"+doc.name
    for src, dst in extras.items():
        path = destination/dst
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/src,path)
    archive = destination/"libaice.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for file in sorted(files+list(extras.values())):
            out.write(destination/file, file)
    with ZipFile(archive) as out:
        if out.testzip() or len(out.namelist()) != len(files)+len(extras):
            raise ValueError("Invalid release archive")
    print(archive, len(subjects), "subjects")


if __name__ == "__main__":
    assemble(ROOT)
