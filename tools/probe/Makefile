# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

HIPCC ?= /opt/dtk/bin/hipcc
ROOT := $(abspath ../..)
RCCL_BUILD ?= $(ROOT)/build
OUT ?= $(ROOT)/tools/probe/coccl_probe
TARGET := $(OUT)
SOURCE := coccl_probe.cc

CPPFLAGS := -I$(ROOT)/src/coccl-extend -I$(RCCL_BUILD)/include -I/opt/mpi/include
HIP_ARCH ?=
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Wno-return-type --offload-arch=$(if $(strip $(HIP_ARCH)),$(HIP_ARCH),native)
LDFLAGS := -L$(RCCL_BUILD)/lib -L/opt/mpi/lib \
	-Wl,-rpath,$(RCCL_BUILD)/lib -Wl,-rpath,$(RCCL_BUILD)/plugins -Wl,-rpath,/opt/mpi/lib
LDLIBS := -Xlinker --no-as-needed -Xlinker $(RCCL_BUILD)/lib/librccl.so.1.0 -lmpi

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SOURCE) probe_common.h
	@mkdir -p $(dir $(TARGET))
	$(HIPCC) $(CPPFLAGS) $(CXXFLAGS) $(SOURCE) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -f $(TARGET)
