NAME = AIVERIFY
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz -I../../src
ifeq ($(VERIFY_LEVELS),1)
CFLAGS += -DVERIFY_LEVELS
else ifeq ($(VERIFY_LANG),1)
CFLAGS += -DVERIFY_LANG
endif
LIBLOAD_LIBS := $(filter-out %/libaice.lib,$(wildcard $(shell cedev-config --prefix)/lib/libload/*.lib)) $(abspath ../../bin/LIBAICE.lib)
EXTRA_HEADERS = ../../src/libaice.h ../../bin/LIBAICE.lib
include $(shell cedev-config --makefile)
