CEDEV_TOOLCHAIN ?= $(shell cedev-config --prefix)
CE_LIBIFY ?= $(CEDEV_TOOLCHAIN)/bin/ce-libify
FASMG ?= $(CEDEV_TOOLCHAIN)/bin/fasmg
PYTHON ?= $(shell test -x /opt/homebrew/bin/python3.11 && echo /opt/homebrew/bin/python3.11 || echo python3)

.PHONY: all lib clean install chat packs release test subjects test-qa semantic test-semantic bundle-v6 calibrate verify-calibrated

# Default build:
#   bin/LIBAICE.8xv - LibLoad LAIP v4 HyperNet engine (~28 KiB, uses FILEIOC)
#   bin/libaice.lib - CEdev LibLoad import descriptor
#   bin/AICHAT.8xp  - Interactive chat client (zx0 compressed, archived)
all: lib chat

lib: bin/LIBAICE.8xv bin/LIBAICE.lib

bin/LIBAICE.8xv bin/LIBAICE.lib: src/libaice.h lib/aice_pack.h lib/knowledge.h lib/semantic.h lib/language.h lib/hypernet.c lib/snark_math.c lib/exports.txt host/fix_libify_asm.py
	mkdir -p bin obj/lib
	"$(CE_LIBIFY)" build --name LIBAICE --lib-version 1 --src lib --headers src --exports lib/exports.txt --depend fileioc --bin bin --obj obj/lib
	$(PYTHON) host/fix_libify_asm.py obj/lib/LIBAICE.asm
	"$(FASMG)" obj/lib/LIBAICE.asm bin/LIBAICE.8xv

clean:
	$(MAKE) -C chat clean
	$(RM) -r obj bin release

install: lib
	cp src/libaice.h "$(CEDEV_TOOLCHAIN)/include/libaice.h"
	rm -f "$(CEDEV_TOOLCHAIN)/lib/libload/LIBAICE.lib"
	cp bin/LIBAICE.lib "$(CEDEV_TOOLCHAIN)/lib/libload/libaice.lib"

chat: install
	$(MAKE) -C chat
	mkdir -p bin
	cp chat/bin/AICHAT.8xp bin/AICHAT.8xp

calibrate: lib
	$(PYTHON) training/calibrate.py
	$(PYTHON) host/qa/calibration.py
	$(PYTHON) training/calibrate.py --bundle

bin/libaice-v6-calibrated.zip:
	$(MAKE) calibrate

.PHONY: v7 notebook-v7 verify-v7
v7: lib bin/libaice-v6-calibrated.zip
	$(PYTHON) training/language.py build
	$(PYTHON) host/qa/calibration.py --v7 training/out/v7
	$(PYTHON) training/language.py bundle

notebook-v7: lib bin/libaice-v6-calibrated.zip
	$(PYTHON) training/colab/package_full.py --v7

verify-calibrated verify-v7:
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	mkdir -p obj/cal-smoke/src obj/cal-smoke/bin
	cp host/qa/ce_verify.c obj/cal-smoke/src/main.c
	cp host/qa/ce_verify.mk obj/cal-smoke/makefile
	cp host/qa/ce_verify.json obj/cal-smoke/bin/autotest.json
	$(PYTHON) host/subgroup.py "$(CLIBS)" obj/cal-smoke/bin/clibs.8xg LibLoad FILEIOC
	cp bin/LIBAICE.8xv training/out/$(if $(filter verify-v7,$@),v7,calibrated)/shards/CYBER/*.8xv obj/cal-smoke/bin/
	if test "$@" = verify-v7; then cp training/out/v7/LANG.8xv training/out/v7/REASON.8xv obj/cal-smoke/bin/; fi
	if test "$@" = verify-v7; then sed 's/"CYBER.8xv"/"LANG.8xv", "REASON.8xv", "CYBER.8xv"/' host/qa/ce_verify.json > obj/cal-smoke/bin/autotest.json; fi
	$(MAKE) -B -C obj/cal-smoke VERIFY_LANG=$(if $(filter verify-v7,$@),1,0)
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester obj/cal-smoke/bin/autotest.json

bundle-v6: lib test-semantic
	$(PYTHON) training/bundle_v6.py

semantic:
	$(PYTHON) training/semantic.py

test-semantic: semantic
	$(PYTHON) host/qa/check.py --v6

subjects:
	$(PYTHON) training/colab/build_subject_packs.py --out training/out

test-qa: subjects
	$(PYTHON) host/qa/check.py

packs:
	$(PYTHON) training/colab/build_subject_packs.py --snark-bank training/data/snark/phrase_bank.json --snark-data training/data/snark/snark_matrix_data.jsonl --out training/out
	rm -rf training/out/_tmp

release: all subjects
	test -f training/out/SNARK.8xg || $(MAKE) packs
	$(RM) -r release
	mkdir -p release/packs release/sdk/include release/sdk/lib/libload
	cp bin/LIBAICE.8xv bin/AICHAT.8xp release/
	cp training/out/*.8xg release/packs/
	cp src/libaice.h release/sdk/include/libaice.h
	cp bin/LIBAICE.lib release/sdk/lib/libload/libaice.lib
	cp README.md API.md PACKFORMAT.md INFERENCE.md release/

test:
	python3 -m unittest discover -s host -v

.PHONY: emulate
emulate: smoke
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	# Only the libraries the test uses (GRAPHX: a foreign AppVar the save must
	# refuse): the test ROM's archive is too small for all of clibs.
	python3 host/subgroup.py "$(CLIBS)" smoke/bin/clibs.8xg LibLoad FILEIOC GRAPHX
	cp bin/libaice.8xv smoke/autotest.json smoke/bin/
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester smoke/bin/autotest.json

.PHONY: proof proof-emulate bench
bench:
	python3 host/bench.py

proof: all
	python3 host/export_cases.py
	$(MAKE) -B -C proof

proof-emulate: proof $(MINIMAL_PACKS)
	$(MAKE) -B -C proof CHECK_PROOF=1
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	python3 host/subgroup.py "$(CLIBS)" proof/bin/clibs.8xg LibLoad FILEIOC
	cp bin/libaice.8xv $(MINIMAL_PACKS) proof/autotest.json proof/chat.json proof/chat_pack.json proof/bin/
	python3 host/unarchive.py obj/minimal/AIWORDS.8xv proof/bin/AIWORDS.8xv
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/autotest.json
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/chat.json
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/chat_pack.json

.PHONY: damage-test
damage-test: proof $(MINIMAL_PACKS)
	$(MAKE) -B -C proof CHECK_DAMAGE=1
	python3 host/subgroup.py "$(CLIBS)" proof/bin/clibs.8xg LibLoad FILEIOC
	cp bin/libaice.8xv proof/bin/
	python3 host/damage.py
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/damage/autotest.json

.PHONY: proof-time
proof-time: proof-emulate
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" python3 host/ce_timing.py

.PHONY: kernel-test train evaluate
kernel-test: smoke
	python3 host/golden.py
	mkdir -p obj/verify
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" -i 'VERIFY_KERNEL := 1' src/libaice.asm obj/verify/libaice.8xv
	# 49 KB with the golden cases, sent archived. The test ROM's archive is
	# tight: send only the libraries the smoke test uses. With LibLoad and
	# FILEIOC alone this build fails to launch in CEmu (archive placement; the
	# same file passes from RAM and with GRAPHX added), so GRAPHX goes too.
	python3 host/subgroup.py "$(CLIBS)" obj/verify/clibs.8xg LibLoad FILEIOC GRAPHX
	cp smoke/bin/AISMOKE.8xp obj/verify/
	# Every ai_Init re-runs the golden kernel cases in this build: allow 5 s.
	python3 -c "import json; j = json.load(open('smoke/autotest.json')); j['sequence'][2] = 'delay|5000'; json.dump(j, open('obj/verify/autotest.json', 'w'))"
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester obj/verify/autotest.json

# Open donor weights (30 MB, MIT). Only training needs them.
.PHONY: donor
DONOR_URL = https://huggingface.co/minishlab/potion-base-8M/resolve/main
donor:
	mkdir -p host/open
	cd host/open && for f in model.safetensors tokenizer.json; do \
	  test -f $$f || curl -fsSL -o $$f $(DONOR_URL)/$$f; done
	cd host/open && shasum -a 256 -c ../donor.sha256

train: donor
	python3 host/train.py

evaluate:
	python3 host/evaluate.py

# Weight-format cycle benchmark in CEmu. Prints cycles per weight.
.PHONY: bench-ce
bench-ce:
	$(MAKE) -C bench
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	cp "$(CLIBS)" bench/bin/clibs.8xg
	cp bench/autotest.json bench/bin/
	rm -f bench/bin/failure_hash1_num1_dump.bin
	-AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester -d bench/bin/autotest.json > /dev/null
	python3 host/bench_ce.py

# Generative engine vs host/lm/intref.py in CEmu. GEN_CKPT is a trained checkpoint.
.PHONY: gen-test gen-profile
GEN_CKPT ?= host/lm/assist.pt
GEN_PY ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo /opt/homebrew/bin/python3.11)
GEN_EXPECT = $(GEN_PY) -I host/lm/gen_expect.py $(GEN_CKPT)
GEN_LIB = INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" -i 'GEN_TEST := 1'
# The CE check of the generative engine (gentest/). Its library is a test
# build (extra export ai_GenState) kept out of bin/.
gen-test: all
	$(GEN_EXPECT)
	mkdir -p gentest/lib
	$(GEN_LIB) src/libaice.asm gentest/lib/libaice.8xv
	$(MAKE) -B -C gentest
	$(MAKE) gen-run

# Same with per-kernel cycle counts.
gen-profile: all
	$(GEN_EXPECT)
	mkdir -p gentest/lib
	$(GEN_LIB) -i 'GEN_PROFILE := 1' src/libaice.asm gentest/lib/libaice.8xv
	$(MAKE) -B -C gentest GEN_PROFILE=1
	$(MAKE) gen-run

.PHONY: gen-run
gen-run:
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	python3 host/subgroup.py "$(CLIBS)" gentest/bin/clibs.8xg LibLoad FILEIOC GRAPHX
	cp gentest/lib/libaice.8xv gentest/obj/AILANG.8xv gentest/obj/autotest.json gentest/bin/
	for p in AILANG1 AILANG2 AILANG3; do if grep -q $$p gentest/obj/autotest.json; then cp gentest/obj/$$p.8xv gentest/bin/; fi; done
	if grep -q AISUBJ gentest/obj/autotest.json; then cp gentest/obj/AISUBJ.8xv gentest/obj/AIOTHER.8xv gentest/obj/AITYPE1.8xv gentest/obj/AIRSVD.8xv gentest/bin/; fi
	rm -f gentest/bin/failure_hash1_num1_dump.bin
	-AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester -d gentest/bin/autotest.json > /dev/null
	$(GEN_PY) -I host/lm/gen_check.py

# Open training data. `make data` packs the generated corpora into data/
# (host/data.py); `make open-data` fetches the pinned upstream datasets
# (data/UPSTREAM.sha256, about 1.6 GB) and rebuilds the two open corpora.
.PHONY: data data-check open-data
data:
	python3 host/data.py pack
data-check:
	python3 host/data.py check
	.venv/bin/python -I host/fetch_open.py --check
open-data:
	.venv/bin/python -I host/fetch_open.py
