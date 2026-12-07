# Build the correctness helpers.
#
#   make -C tests
#   RCCL_INC=/path/to/rccl/include make -C tests
#
# agbit and rsdump use MPI and HIP; HIPCC is used as the compiler driver so
# both rccl.h and hip_runtime.h are visible.

HIPCC ?= hipcc
MPICC ?= mpicc
CFLAGS ?= -O2
RCCL_INC ?=
MPI_CFLAGS := $(shell $(MPICC) --showme:compile 2>/dev/null)
MPI_LIBS := $(shell $(MPICC) --showme:link 2>/dev/null)

all: agbit rsdump

%: %.c
	$(HIPCC) $(CFLAGS) $(MPI_CFLAGS) $(if $(RCCL_INC),-I$(RCCL_INC)) $< -o $@ $(MPI_LIBS) -lrccl

clean:
	rm -f agbit rsdump

.PHONY: all clean
