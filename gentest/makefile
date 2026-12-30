NAME = AIGEN
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz -Iobj
ifdef GEN_PROFILE
CFLAGS += -DGEN_PROFILE
endif
EXTRA_LIBLOAD_LIBS = $(abspath lib/libaice.lib)
EXTRA_HEADERS = obj/expect.h ../src/libaice.h lib/libaice.lib
include $(shell cedev-config --makefile)
