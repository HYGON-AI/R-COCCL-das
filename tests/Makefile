# Build the correctness helpers and the standard rccl-tests subset.
#
#   make tests                 (from the repository root)
#   make -C tests              (direct)
#
# Outputs go to $(BUILD) (default: ../build/tests):
#   agbit, rsdump               small MPI correctness helpers
#   *_perf                      standard rccl-tests binaries
#
# The standard tests are the unmodified upstream sources under rccl-tests/.
# They are compiled here without the upstream build system so only the 12
# standard nccl* tests are built, and they link against the staged runtime in
# $(RCCL_LIBDIR) with an rpath. Because a DTK environment's LD_LIBRARY_PATH
# takes precedence over the binary's RUNPATH, run them after
# `source build/env.sh` (make smoke does this automatically).
#
# Variables:
#   RCCL_INC      directory with rccl/rccl.h  (default: ../build/include)
#   RCCL_LIBDIR   directory with librccl.so   (default: ../build/lib)
#   BUILD         output directory            (default: ../build/tests)
#   HIP_ARCH      gfx target (default: detected, else gfx936)
#   PERF_TESTS    standard tests to build (default: all 12)
#   HIPCC, MPICC, ROCM_PATH

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
RCCL_INC ?= $(ROOT)/build/include
RCCL_LIBDIR ?= $(ROOT)/build/lib
BUILD ?= $(ROOT)/build/tests
ROCM_PATH ?= /opt/dtk
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ifneq ($(strip $(MPI_HOME)),)
MPICC ?= $(MPI_HOME)/bin/mpicc
else
MPICC ?= mpicc
endif
HIPIFY ?= $(ROCM_PATH)/hip/bin/hipify/hipify-perl
CFLAGS ?= -O2

ifeq ($(HIP_ARCH),)
HIP_ARCH := $(shell $(ROCM_PATH)/bin/rocminfo 2>/dev/null | \
  sed -n 's/^ *Name: *\(gfx[0-9a-zA-Z]*\)$$/\1/p' | head -1)
ifeq ($(HIP_ARCH),)
HIP_ARCH := gfx936
endif
endif

HELPER_FLAGS := -x hip --offload-arch=$(HIP_ARCH)

MPI_CFLAGS := $(shell $(MPICC) --showme:compile 2>/dev/null)
MPI_LIBS := $(shell $(MPICC) --showme:link 2>/dev/null)

VENDOR := $(ROOT)/tests/rccl-tests
SRC := $(VENDOR)/src
VERIFIABLE := $(VENDOR)/verifiable

HIPIFY_DIR := $(BUILD)/hipify
OBJ_DIR := $(BUILD)/obj

PERF_ALL := all_reduce all_gather reduce_scatter alltoall broadcast reduce \
            scatter gather sendrecv alltoallv hypercube all_reduce_bias
PERF_TESTS ?= $(PERF_ALL)
PERF_BINS := $(PERF_TESTS:%=$(BUILD)/%_perf)

HIPCUFLAGS := -std=c++17 -O2 -w -fPIC \
              --gpu-max-threads-per-block=1024 -x hip \
              -D__HIP_PLATFORM_AMD__ -D__HIPCC__ --offload-arch=$(HIP_ARCH) \
              -I$(HIPIFY_DIR) -I$(SRC) -I$(VERIFIABLE) \
              -I$(RCCL_INC) -I$(ROCM_PATH)/include -I$(ROCM_PATH)/include/hip
ifneq ($(strip $(MPI_CFLAGS)),)
HIPCUFLAGS += -DMPI_SUPPORT $(MPI_CFLAGS)
endif

LINKFLAGS := $(MPI_LIBS) -L$(RCCL_LIBDIR) -Wl,-rpath,$(RCCL_LIBDIR) \
             -Wl,--no-as-needed -lrccl -Wl,--as-needed \
             -L$(ROCM_PATH)/lib -lhsa-runtime64 -lamdhip64 -ldl -lstdc++ -lrt -pthread

# The HCU entry point substitutes target progress for raw command echoes.
# Standalone builds still use their original compiler/linker output.
run_hip = $(if $(COCCL_HCU_LOG),@printf '==> %s %s\n' '$(1)' "$@"; bash "$(COCCL_HCU_LOG)" )$(HIPCC)

COMMON_OBJS := $(OBJ_DIR)/common.o $(OBJ_DIR)/verifiable.o \
               $(OBJ_DIR)/timer.o $(OBJ_DIR)/git_version.o

.PHONY: all perf helpers clean
.SECONDARY:
.PRECIOUS: $(HIPIFY_DIR)/%.cu.cpp $(OBJ_DIR)/%.o

all: helpers perf

helpers: $(BUILD)/agbit $(BUILD)/rsdump
perf: $(PERF_BINS)

$(BUILD)/agbit: agbit.c $(RCCL_INC)/rccl/rccl.h
	@mkdir -p $(BUILD)
	$(HIPCC) $(CFLAGS) $(HELPER_FLAGS) $(MPI_CFLAGS) -I$(RCCL_INC) $< -o $@ \
	  $(MPI_LIBS) -L$(RCCL_LIBDIR) -Wl,-rpath,$(RCCL_LIBDIR) -lrccl

$(BUILD)/rsdump: rsdump.c $(RCCL_INC)/rccl/rccl.h
	@mkdir -p $(BUILD)
	$(HIPCC) $(CFLAGS) $(HELPER_FLAGS) $(MPI_CFLAGS) -I$(RCCL_INC) $< -o $@ \
	  $(MPI_LIBS) -L$(RCCL_LIBDIR) -Wl,-rpath,$(RCCL_LIBDIR) -lrccl

# Hipify the CUDA-flavoured upstream sources into $(HIPIFY_DIR).
$(HIPIFY_DIR)/%.cu.cpp: $(SRC)/%.cu
	@mkdir -p $(HIPIFY_DIR)
	$(HIPIFY) -quiet-warnings $< > $@

$(HIPIFY_DIR)/verifiable.cu.cpp: $(VERIFIABLE)/verifiable.cu
	@mkdir -p $(HIPIFY_DIR)
	$(HIPIFY) -quiet-warnings $< > $@

$(HIPIFY_DIR)/%.h: $(SRC)/%.h
	@mkdir -p $(HIPIFY_DIR)
	$(HIPIFY) -quiet-warnings $< > $@

$(HIPIFY_DIR)/verifiable.h: $(VERIFIABLE)/verifiable.h
	@mkdir -p $(HIPIFY_DIR)
	$(HIPIFY) -quiet-warnings $< > $@

HIPIFIED_HDRS := $(HIPIFY_DIR)/common.h $(HIPIFY_DIR)/rccl_float8.h \
                 $(HIPIFY_DIR)/verifiable.h

GEN_VERSION := $(OBJ_DIR)/git_version.cpp
$(GEN_VERSION):
	@mkdir -p $(OBJ_DIR)
	@echo 'const char* rcclTestsGitHash = "coccl-tests";' > $@

$(OBJ_DIR)/common.o: $(HIPIFY_DIR)/common.cu.cpp $(HIPIFIED_HDRS) $(GEN_VERSION)
	@mkdir -p $(OBJ_DIR)
	$(call run_hip,compile) $(HIPCUFLAGS) -c -o $@ $<

$(OBJ_DIR)/verifiable.o: $(HIPIFY_DIR)/verifiable.cu.cpp $(HIPIFIED_HDRS)
	@mkdir -p $(OBJ_DIR)
	$(call run_hip,compile) $(HIPCUFLAGS) -c -o $@ $<

$(OBJ_DIR)/timer.o: $(SRC)/timer.cc $(SRC)/timer.h
	@mkdir -p $(OBJ_DIR)
	$(call run_hip,compile) $(HIPCUFLAGS) -c -o $@ $<

$(OBJ_DIR)/git_version.o: $(GEN_VERSION)
	@mkdir -p $(OBJ_DIR)
	$(HIPCC) -O2 -fPIC -c -o $@ $<

$(OBJ_DIR)/%.o: $(HIPIFY_DIR)/%.cu.cpp $(HIPIFIED_HDRS) $(GEN_VERSION)
	@mkdir -p $(OBJ_DIR)
	$(call run_hip,compile) $(HIPCUFLAGS) -c -o $@ $<

$(BUILD)/%_perf: $(OBJ_DIR)/%.o $(COMMON_OBJS)
	@mkdir -p $(BUILD)
	$(call run_hip,link) -o $@ $^ $(LINKFLAGS)

clean:
	rm -rf $(BUILD)
