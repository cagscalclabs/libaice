NAME = AIPROOF
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz
ifdef CHECK_PROOF
NAME = AICHECK
CFLAGS += -DCHECK_PROOF
endif
ifdef CHECK_DAMAGE
NAME = AIDAMAGE
CFLAGS += -DCHECK_DAMAGE
endif
LIBLOAD_LIBS := $(filter-out %/libaice.lib,$(wildcard $(shell cedev-config --prefix)/lib/libload/*.lib)) $(abspath ../bin/libaice.lib)
EXTRA_HEADERS = obj/vectors.h ../src/libaice.h ../bin/libaice.lib
include $(shell cedev-config --makefile)
