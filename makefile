CEDEV_TOOLCHAIN ?= $(shell cedev-config --prefix)
LIBAICE_INCLUDE ?= $(CEDEV_TOOLCHAIN)/meta/libify
FASMG ?= fasmg

.PHONY: all clean
PACKS = bin/AIWORDS.8xv bin/AIRED.8xv bin/AIMATH.8xv bin/AISCI.8xv bin/AIEZ80.8xv bin/AIBLUE.8xv
all: bin/libaice.8xv bin/libaice.lib $(PACKS)

$(PACKS): bin/network.inc
	@test -f "$@" || python3 host/export_net.py

bin/network.inc: host/export_net.py host/dialogue.py host/neural.py host/policy.py src/network.json src/lexicon.json
	mkdir -p bin
	python3 host/export_net.py

# library.inc emits both the AppVar and its import descriptor in one pass.
bin/%.8xv bin/%.lib: src/%.asm src/session.inc src/pack.inc src/gen.inc src/gentables.inc src/api.inc src/sha3.inc src/mldsa.inc src/keys.inc bin/network.inc $(LIBAICE_INCLUDE)/library.inc
	mkdir -p bin
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" "$<" "bin/$*.8xv"

clean:
	$(MAKE) -C proof clean
	$(MAKE) -C smoke clean
	$(RM) bin/libaice.8xv bin/libaice.lib bin/network.inc $(PACKS)

.PHONY: smoke test
smoke: all
	$(MAKE) -C smoke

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

proof-emulate: proof
	$(MAKE) -B -C proof CHECK_PROOF=1
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	cp "$(CLIBS)" proof/bin/clibs.8xg
	cp bin/libaice.8xv $(PACKS) proof/autotest.json proof/chat.json proof/chat_pack.json proof/bin/
	python3 host/unarchive.py bin/AIWORDS.8xv proof/bin/AIWORDS.8xv
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/autotest.json
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/chat.json
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/chat_pack.json

.PHONY: damage-test
damage-test: proof
	$(MAKE) -B -C proof CHECK_DAMAGE=1
	cp "$(CLIBS)" proof/bin/clibs.8xg
	cp bin/libaice.8xv proof/bin/
	python3 host/damage.py
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester proof/bin/damage/autotest.json

.PHONY: proof-time
proof-time: proof-emulate
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" python3 host/ce_timing.py

.PHONY: kernel-test train evaluate
kernel-test: smoke
	python3 host/golden.py
	mkdir -p bin/verify
	INCLUDE="$(LIBAICE_INCLUDE);$(CEDEV_TOOLCHAIN)/lib/libload" "$(FASMG)" -i 'VERIFY_KERNEL := 1' src/libaice.asm bin/verify/libaice.8xv
	# 49 KB with the golden cases, sent archived. The test ROM's archive is
	# tight: send only the libraries the smoke test uses. With LibLoad and
	# FILEIOC alone this build fails to launch in CEmu (archive placement; the
	# same file passes from RAM and with GRAPHX added), so GRAPHX goes too.
	python3 host/subgroup.py "$(CLIBS)" bin/verify/clibs.8xg LibLoad FILEIOC GRAPHX
	cp smoke/bin/AISMOKE.8xp bin/verify/
	# Every ai_Init re-runs the golden kernel cases in this build: allow 5 s.
	python3 -c "import json; j = json.load(open('smoke/autotest.json')); j['sequence'][2] = 'delay|5000'; json.dump(j, open('bin/verify/autotest.json', 'w'))"
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester bin/verify/autotest.json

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
# GEN_DEV=FLAGS (expert checkpoints): the subject pack is a dev pack with
# those capability flags, signed by a throwaway test key.
GEN_DEV ?=
GEN_EXPECT = .venv/bin/python -I host/lm/gen_expect.py $(GEN_CKPT) $(if $(GEN_DEV),--dev $(GEN_DEV))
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
	python3 host/subgroup.py "$(CLIBS)" gentest/bin/clibs.8xg LibLoad FILEIOC
	cp gentest/lib/libaice.8xv bin/AILANG.8xv gentest/obj/autotest.json gentest/bin/
	if grep -q AISUBJ gentest/obj/autotest.json; then cp bin/AISUBJ.8xv bin/AIOTHER.8xv gentest/bin/; fi
	if grep -q AIBADSIG gentest/obj/autotest.json; then cp bin/AIBADSIG.8xv bin/AIBADKEY.8xv gentest/bin/; fi
	rm -f gentest/bin/failure_hash1_num1_dump.bin
	-AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester -d gentest/bin/autotest.json > /dev/null
	.venv/bin/python -I host/lm/gen_check.py

# SHA-3 (and ML-DSA-44) on the CE against host references.
.PHONY: crypto-test
crypto-test: all
	mkdir -p gentest/lib
	$(GEN_LIB) src/libaice.asm gentest/lib/libaice.8xv
	$(MAKE) -B -C cryptotest
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	python3 host/subgroup.py "$(CLIBS)" cryptotest/bin/clibs.8xg LibLoad FILEIOC
	python3 host/mldsavec.py cryptotest/bin
	cp gentest/lib/libaice.8xv cryptotest/autotest.json cryptotest/bin/
	rm -f cryptotest/bin/failure_hash1_num1_dump.bin
	-AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester -d cryptotest/bin/autotest.json > /dev/null
	python3 host/cryptocheck.py

# Built-in dev-pack public keys (key ID = sorted order of keys/*.pub.pem).
src/keys.inc: host/pubkeys.py $(wildcard keys/*.pub.pem)
	python3 host/pubkeys.py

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
