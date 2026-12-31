CEDEV_TOOLCHAIN ?= $(shell cedev-config --prefix)
LIBAICE_INCLUDE ?= $(CEDEV_TOOLCHAIN)/meta/libify
FASMG ?= fasmg
CONVBIN ?= $(CEDEV_TOOLCHAIN)/bin/convbin

.PHONY: all toaster app installer stub clean install chat test
MINIMAL_PACKS = obj/minimal/AIWORDS.8xv obj/minimal/AIRED.8xv obj/minimal/AIMATH.8xv obj/minimal/AISCI.8xv obj/minimal/AIEZ80.8xv obj/minimal/AIBLUE.8xv

# Single-file standalone GERONIMO.8xp build (zx0-compressed, archived, zero AppVars):
all: bin/GERONIMO.8xp

bin/GERONIMO.8xp: toaster/src/main.c toaster/src/snark_math.c toaster/src/toaster_matrix.h toaster/makefile
	$(MAKE) -C toaster
	mkdir -p bin
	rm -f bin/TOASTER.8xp
	cp toaster/bin/GERONIMO.8xp bin/GERONIMO.8xp

build/snark_engine.bin: src/snark_standalone.asm src/api.inc src/gen.inc src/math.inc host/lm/snark/AILANG_SINGLE.bin
	mkdir -p build
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/include/fasmg" "$(FASMG)" -n src/snark_standalone.asm build/snark_engine.bin

geronimo-gru: build/snark_engine.bin chat/src/main.c chat/src/engine_blob.s chat/makefile
	$(MAKE) -C chat
	mkdir -p bin
	cp chat/bin/GERONIMO.8xp bin/GERONIMO.8xp

bin/libaice.8xv bin/libaice.lib: src/libaice.asm src/api.inc src/session.inc src/pack.inc src/gen.inc src/math.inc obj/network.inc $(LIBAICE_INCLUDE)/library.inc
	mkdir -p bin
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" src/libaice.asm bin/libaice.8xv

stub: src/stub.asm $(LIBAICE_INCLUDE)/library.inc
	mkdir -p bin
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" src/stub.asm bin/libaice.8xv

app:
	$(MAKE) -C app
	mkdir -p bin
	rm -f bin/AICE.*.8xv
	"$(CONVBIN)" -j 8ek -k 8xv-split -n AICE -i app/bin/libAICE.8ek -o bin/AICE -m 65200

installer:
	$(MAKE) -C app/installer
	mkdir -p bin
	cp app/installer/bin/AICEINST.8xp bin/AICEINST.8xp

$(MINIMAL_PACKS): obj/network.inc
	@test -f "$@" || python3 host/export_net.py

obj/network.inc: host/export_net.py host/dialogue.py host/neural.py host/policy.py src/network.json src/lexicon.json
	mkdir -p obj/minimal
	python3 host/export_net.py

clean:
	$(MAKE) -C app clean
	$(MAKE) -C app/installer clean
	$(MAKE) -C chat clean
	$(MAKE) -C app/verify clean
	$(RM) -r obj bin build

.PHONY: smoke
smoke: bin/libaice.8xv bin/libaice.lib
	$(MAKE) -C smoke

install: bin/libaice.8xv bin/libaice.lib
	cp src/libaice.h "$(CEDEV_TOOLCHAIN)/include/libaice.h"
	cp bin/libaice.lib "$(CEDEV_TOOLCHAIN)/lib/libload/libaice.lib"

chat: bin/GERONIMO.8xp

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
