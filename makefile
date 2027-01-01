CEDEV_TOOLCHAIN ?= $(shell cedev-config --prefix)
CE_LIBIFY ?= $(CEDEV_TOOLCHAIN)/bin/ce-libify
FASMG ?= $(CEDEV_TOOLCHAIN)/bin/fasmg
PYTHON ?= python3
COLAB_ZIP ?= training/data/inputs/colab-v8.zip

.PHONY: all lib chat install clean packs v8 notebook notebook-v7 notebook-v8 docs release test test-qa verify-v7 verify-v8 smoke

all: chat

# Build both library files in one invocation, even under parallel make.
lib:
	mkdir -p bin obj/lib
	PYTHON="$(PYTHON)" FASMG="$(FASMG)" "$(CE_LIBIFY)" build --fasmg "$(CURDIR)/src/tools/fasmg_escaped.sh" --define AICE_INDEXED_ONLY --name LIBAICE --lib-version 1 --src src/lib --headers src --exports src/lib/exports.txt --depend fileioc --bin bin --obj obj/lib

chat: lib
	$(MAKE) -f src/chat/Makefile
	cp obj/chat/link/AICHAT.8xp bin/

install: lib
	cp src/libaice.h "$(CEDEV_TOOLCHAIN)/include/libaice.h"
	cp bin/LIBAICE.lib "$(CEDEV_TOOLCHAIN)/lib/libload/libaice.lib"

# Engine revision v8 uses three independently packaged levels per subject.
packs: all
	$(PYTHON) training/levels.py import --source "$(COLAB_ZIP)" --run obj/v8
	cp obj/v8/libaice-v8.zip bin/libaice-v1.0.zip

v8: packs

notebook: notebook-v8

notebook-v7: all
	$(PYTHON) training/colab/package_full.py --v7

notebook-v8: all
	$(PYTHON) training/colab/package_full.py

test:
	PYTHONPATH=training:src/tools $(PYTHON) -m unittest discover -s tests/host -v

test-qa: packs
	$(PYTHON) tests/host/qa/check.py
	$(PYTHON) tests/host/qa/check.py --v6
	$(PYTHON) tests/host/qa/dialogue.py -s development -m 75 bin/libaice-v1.0.zip
	$(PYTHON) tests/host/qa/dialogue.py -s reserved -m 48 bin/libaice-v1.0.zip

docs: packs
	$(PYTHON) src/tools/results.py

release: test test-qa docs
	$(PYTHON) src/tools/release.py

verify-v7: all
	$(PYTHON) training/import_v7.py training/data/inputs/colab-v7.zip --out obj/v7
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

smoke: verify-v8

verify-v8: packs
	test -f "$(CLIBS)" && test -f "$(AUTOTESTER_ROM)"
	mkdir -p obj/levels/src obj/levels/bin
	cp tests/smoke/ce_verify.c obj/levels/src/main.c
	cp tests/smoke/ce_verify.mk obj/levels/makefile
	sed 's/"CYBER.8xv"/"CYBER2.8xv", "CYBER3.8xv"/' tests/smoke/ce_verify.json > obj/levels/bin/autotest.json
	$(PYTHON) -m zipfile -e bin/libaice-v1.0.zip obj/levels/bundle
	cp obj/levels/bundle/packs/CYBER/CYBER[123].8xv obj/levels/bundle/LANG.8xv obj/levels/bundle/REASON.8xv obj/levels/bin/
	$(PYTHON) tests/host/subgroup.py "$(CLIBS)" obj/levels/bin/clibs.8xg LibLoad FILEIOC
	cp bin/LIBAICE.8xv obj/levels/bin/
	$(MAKE) -B -C obj/levels VERIFY_LEVELS=1
	AUTOTESTER_ROM="$(AUTOTESTER_ROM)" cemu-autotester obj/levels/bin/autotest.json
