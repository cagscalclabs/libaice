NAME = AICHAT
DESCRIPTION = "libaice v1.0 offline AI chat"
COMPRESSED = YES
COMPRESSED_MODE = zx0
ARCHIVED = YES
CFLAGS = -Wall -Wextra -Oz
SRCDIR = src/chat
OBJDIR = obj/chat
BINDIR = obj/chat/link
LIBLOAD_LIBS := $(filter-out %/libaice.lib %/LIBAICE.lib,$(wildcard $(shell cedev-config --prefix)/lib/libload/*.lib)) $(abspath bin/LIBAICE.lib)
EXTRA_HEADERS = src/libaice.h bin/LIBAICE.lib
include $(shell cedev-config --makefile)
