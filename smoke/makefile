NAME = AISMOKE
COMPRESSED = NO
CFLAGS = -Wall -Wextra -Oz
LIBLOAD_LIBS := $(filter-out %/libaice.lib,$(wildcard $(shell cedev-config --prefix)/lib/libload/*.lib)) $(abspath ../bin/libaice.lib)
EXTRA_HEADERS = ../src/libaice.h ../bin/libaice.lib
include $(shell cedev-config --makefile)
