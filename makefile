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
bin/%.8xv bin/%.lib: src/%.asm src/session.inc src/pack.inc bin/network.inc $(LIBAICE_INCLUDE)/library.inc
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
	cp "$(CLIBS)" smoke/bin/clibs.8xg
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
	cp "$(CLIBS)" bin/verify/clibs.8xg
	cp smoke/bin/AISMOKE.8xp smoke/autotest.json bin/verify/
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
