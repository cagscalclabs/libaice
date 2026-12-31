CEDEV_TOOLCHAIN ?= $(shell cedev-config --prefix)
CE_LIBIFY ?= $(CEDEV_TOOLCHAIN)/bin/ce-libify
FASMG ?= $(CEDEV_TOOLCHAIN)/bin/fasmg
PYTHON ?= python3
COLAB_ZIP ?= training/data/inputs/colab-v7.zip

.PHONY: all lib chat install clean packs v7 notebook-v7 docs release test test-qa verify-v7 smoke

all: chat

# Build both library files in one invocation, even under parallel make.
lib:
	mkdir -p bin obj/lib
	"$(CE_LIBIFY)" build --name LIBAICE --lib-version 1 --src src/lib --headers src --exports src/lib/exports.txt --depend fileioc --bin bin --obj obj/lib
	$(PYTHON) src/tools/fix_libify_asm.py obj/lib/LIBAICE.asm
	"$(FASMG)" obj/lib/LIBAICE.asm bin/LIBAICE.8xv

chat: lib
	$(MAKE) -f src/chat/Makefile
	cp obj/chat/link/AICHAT.8xp bin/

install: lib
	cp src/libaice.h "$(CEDEV_TOOLCHAIN)/include/libaice.h"
	cp bin/LIBAICE.lib "$(CEDEV_TOOLCHAIN)/lib/libload/libaice.lib"

# Rebuild from the audited Colab result, never from stale local pack files.
packs: all
	$(RM) -r obj/v7
	$(PYTHON) training/import_v7.py "$(COLAB_ZIP)" --out obj/v7
	cp obj/v7/libaice-v7.zip bin/

v7: packs

notebook-v7: all
	$(PYTHON) training/colab/package_full.py

test:
	PYTHONPATH=training:src/tools $(PYTHON) -m unittest discover -s tests/host -v

test-qa: packs
	$(PYTHON) tests/host/qa/check.py
	$(PYTHON) tests/host/qa/check.py --v6

docs: packs
	$(PYTHON) src/tools/results.py

release: test test-qa docs
	$(PYTHON) src/tools/release.py

verify-v7 smoke: packs
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	mkdir -p obj/cal-smoke/src obj/cal-smoke/bin
	cp tests/smoke/ce_verify.c obj/cal-smoke/src/main.c
	cp tests/smoke/ce_verify.mk obj/cal-smoke/makefile
	cp tests/smoke/ce_verify.json obj/cal-smoke/bin/autotest.json
	$(PYTHON) tests/host/subgroup.py "$(CLIBS)" obj/cal-smoke/bin/clibs.8xg LibLoad FILEIOC
	cp bin/LIBAICE.8xv obj/v7/shards/CYBER/*.8xv obj/v7/LANG.8xv obj/v7/REASON.8xv obj/cal-smoke/bin/
	$(MAKE) -B -C obj/cal-smoke VERIFY_LANG=1
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester obj/cal-smoke/bin/autotest.json

clean:
	$(RM) -r obj bin release
