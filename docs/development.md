---
title: Building and training libaice
---

# Development guide

[Installation and benchmarks](index.md) · [Reasoning design](reasoning.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| `src/` | Public header, C runtime in lib, chat client, build and release tools |
| `obj/` | Temporary objects, staging files, QA reports and emulator harness |
| `bin/` | Calculator binaries, LibLoad descriptor and validated pack bundle |
| `release/` | Complete user distribution and SDK |
| `tests/host/` | Python unit tests, host C probe and question fixtures |
| `tests/smoke/` | CE verification harness |
| `training/` | Subject data, v7 pack compiler, archive importer and standalone Colab workflow |
| `docs/` | GitHub Pages source |

## Build from the repository root

Install CEdev, ce-libify, fasmg, Python 3.10 or later, Make and a host C
compiler. CI uses CEdev v16.0 and ce-libify v1.1.3. When installing ce-libify
from its source directory, run `make install CE_TOOLCHAIN_REF=v15.0 PYTHON=python3`.
This selects the last fasmg includes while keeping the v16 compiler.
The local build and tests use the Python standard library.
Qwen and its GPU dependencies stay in Colab.

```sh
make release
```

| Command | Result |
| --- | --- |
| `make` | Build LIBAICE and AICHAT against the local header and descriptor |
| `make install` | Explicitly install the SDK into CEdev |
| `make test` | Run host unit tests |
| `make packs` | Import the recorded Colab output, filter it, replay questions and create `bin/libaice-v7.zip` |
| `make test-qa` | Run pack validation and synthetic shard tests |
| `make verify-v7` | Run the CYBER smoke test using cemu-autotester |
| `make docs` | Rebuild packs and refresh the marked benchmark sections in the README and Pages |
| `make release` | Run unit and pack tests, then assemble `release/libaice-v7.zip` and its unpacked files |
| `make clean` | Remove obj, bin and release only |

For CEmu, set `CLIBS` to the CE libraries group and `AUTOTESTER_ROM` to a
local calculator ROM. The emulator test is separate from release assembly.
The test covers a short CYBER exchange and both shards. It does not measure
physical calculator speed or validate every subject.

## CI and releases

Pull requests against main, pushes to main, version tags and manual runs
build the distribution in GitHub Actions. The job runs `make release` and
checks that the generated results match the committed pages. Run `make docs`
and commit the updated Markdown when benchmarks change. The tables come
from validation.json and report.json inside the tested bundle. Edit the
surrounding prose outside the generated sections.

Download the libaice-v7 artifact for a CI build. Pushing a tag beginning
with v and a digit, such as `v7.0.1`, also publishes that tested ZIP as a
GitHub Release. CEmu requires a local ROM and runs separately.

The `archive/legacy-engines` branch retains the earlier assembly engine,
Flash App, training experiments and their tests at commit `0d30f02`.

## C API

The SDK includes `sdk/include/libaice.h` and
`sdk/lib/libload/libaice.lib`. Install those into the matching CEdev
directories or use the local paths as the chat build does. A minimal
session can request a specific subject.

```c
#include <libaice.h>

static char answer[AI_OUTPUT_CAPACITY];

uint8_t ask(void) {
    ai_options_t options = {
        .size = sizeof options, .mode = AI_MODE_CHAT,
        .reasoning = AI_REASONING_NORMAL, .pack = "CYBER"
    };
    uint8_t rc = ai_Init(&options);
    if (rc != AI_OK) return rc;
    rc = ai_Request("What is a firewall?", answer, sizeof answer, NULL, NULL);
    ai_Close();
    return rc;
}
```

Use `ai_ScanPacks` to enumerate subject heads. A missing chain part or
incompatible LANG can prevent initialization. `ai_Forget` resets the session.
`ai_SaveContext` and `ai_LoadContext` persist session state. The previous
fact used by pronouns resets on load. The public header defines status codes,
callbacks and buffer limits. REASON is detected by AppVar name.

## Data and Colab

The current [notebook](https://github.com/cagscalclabs/libaice/blob/main/training/colab/libaice-v7-colab.ipynb)
contains all 11 subjects and the host QA harness. Select an L4 or A100,
run the cells and authorize Drive. Qwen proposes source spans and question
patterns. Checkpoints are keyed by answer digest. Review generated cards
before distributing a new build.

Two data-only ZIPs under `training/data/inputs/` make the workflow reproducible.
`calibrated.zip` provides the baseline compressed facts and weights used
by the v7 trainer and comparison tests. `colab-v7.zip` contains the
recorded Colab subject files, LANG, REASON and metadata. Neither supplies
the executable runtime to the release build. Keep these inputs outside
generated directories.

Run `make notebook-v7` after changing the embedded source, data or
binaries. To try a new Colab export without replacing the recorded inputs,
run `make release COLAB_ZIP=/path/to/libaice-v7.zip`. The importer removes
known invalid patterns and checks that the source answers remain unchanged.
Review `obj/v7/audit.json`, `report.json` and `validation.json` before
updating the published results. The notebook and its build scripts are
for training and packaging. Editing a JSONL file alone does not update
facts in the compiled baseline.

## Pack layout and inference

A subject uses up to 16 chained AppVars. Each link carries a 24-byte header
with version, sequence, next name, checksum of the following link, payload
length and flags. The host verifies chains. The calculator reads the logical
stream in place with bounded scratch buffers.

The compact subject header contains display metadata, counts and a 256-byte
pair expansion table. A vocabulary and question index point into compressed
answer text. Five 24-bit offsets link a fact to its purpose, mechanism,
example and related fact. The missing offset is 0xffffff. Each sparse row
holds up to 40 pairs of a 16-bit term fingerprint and an 8-bit weight.

V7 inserts sorted six-byte clause records before the model pointer. Each
uses a 24-bit fact offset followed by three byte positions for the verb,
object and clause end. A four-byte LANG identifier and 16-bit clause count
precede the final 32-bit model pointer. LANG and REASON hold a magic tag,
compatibility identifier and bounded question patterns. The C reader
supports older v4 through v6 subjects through separate paths.
