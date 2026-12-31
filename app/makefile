NAME = libAICE
APPLICATION = YES
APPLICATION_DESCRIPTION = "libAICE Offline AI Engine"
DESCRIPTION = "libAICE Offline AI Engine"
COMPRESSED = NO
ARCHIVED = NO
LTO = YES
HAS_PRINTF = NO
PREFER_OS_LIBC = NO

SRCDIR = src
OBJDIR = obj
BINDIR = bin

CFLAGS = -Wall -Wextra -O2
CXXFLAGS = -Wall -Wextra -O2
EXTRA_ASM_SOURCES = data/model_blob.s

override LINKER_SCRIPT = linker_script.ld
override CONVBIN = python3 convbin_app.py $(BIN)/convbin

# Do not link libaice.lib into the Flash App itself!
CEDEV_TOOLCHAIN := $(shell cedev-config --prefix)
LIBLOAD_LIBS := $(filter-out %/libaice.lib,$(wildcard $(CEDEV_TOOLCHAIN)/lib/libload/*.lib))

include $(shell cedev-config --makefile)
