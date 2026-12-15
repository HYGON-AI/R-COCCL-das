# Build the calibration microbenchmark.
#
#   make calibrate                        (from the repository root; needs make new)
#   make -C tools/calibrate
#   RCCL_INC=... RCCL_LIBDIR=... make -C tools/calibrate
#
# calibrate is an ordinary user program: it links librccl through the public
# nccl API and adds nothing to the library. Run it through scripts/calibrate.sh
# (one mpirun per config variant; see the README).

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
ROCM_PATH ?= /opt/dtk
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ifneq ($(strip $(MPI_HOME)),)
MPICC ?= $(MPI_HOME)/bin/mpicc
else
MPICC ?= mpicc
endif
CFLAGS ?= -O2
RCCL_INC ?= $(ROOT)/build/include
RCCL_LIBDIR ?= $(ROOT)/build/lib
MPI_CFLAGS := $(shell $(MPICC) --showme:compile 2>/dev/null)
MPI_LIBS := $(shell $(MPICC) --showme:link 2>/dev/null)

ifeq ($(HIP_ARCH),)
HIP_ARCH := $(shell $(ROCM_PATH)/bin/rocminfo 2>/dev/null | \
  sed -n 's/^ *Name: *\(gfx[0-9a-zA-Z]*\)$$/\1/p' | head -1)
ifeq ($(HIP_ARCH),)
HIP_ARCH := gfx936
endif
endif

all: calibrate

calibrate: calibrate.cc
	@test -f "$(RCCL_INC)/rccl/rccl.h" -a -e "$(RCCL_LIBDIR)/librccl.so" || \
	  { echo "error: build include/lib not found; run 'make new' first" >&2; exit 1; }
	$(HIPCC) $(CFLAGS) --offload-arch=$(HIP_ARCH) $(MPI_CFLAGS) -I$(RCCL_INC) \
	  $< -o $@ $(MPI_LIBS) -L$(RCCL_LIBDIR) -Wl,-rpath,$(RCCL_LIBDIR) -lrccl

clean:
	rm -f calibrate

.PHONY: all clean
