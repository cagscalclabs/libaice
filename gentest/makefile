NAME = AIGEN
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz -Iobj
ifdef GEN_PROFILE
CFLAGS += -DGEN_PROFILE
endif
LIBLOAD_LIBS := $(filter-out %/libaice.lib,$(wildcard $(shell cedev-config --prefix)/lib/libload/*.lib)) $(abspath lib/libaice.lib)
EXTRA_HEADERS = obj/expect.h ../src/libaice.h lib/libaice.lib
include $(shell cedev-config --makefile)
