# R-COCCL-das -- build and test entry point
#
# Usage (from the repository root):
#   export RCCL_SRC=/path/to/custom-rccl        # RCCL 2.22.3 source tree
#   export CODECS_DIR=/path/to/coccl-codecs-dcu # optional; auto-detected if
#                                               # cloned next to this repo
#   make new        patch + build RCCL, build codecs, stage into build/
#   make tests      build agbit/rsdump + the 12 standard rccl-tests binaries
#   make check      inspect build/lib, build/plugins (ldd, symbols, dlopen)
#   make check-compliance  run local license and HCU build-output checks
#   make smoke      run built-in AllGather smoke (default 1n4r)
#   make package    copy build/{lib,plugins,cfg} into dist/coccl
#   make calibrate  build the per-machine calibration tool
#   make clean      remove build/, dist/ and built helpers
#
# Topology / smoke options:
#   make smoke TOPO=1n4r SIZE=67108864 ITERS=5
#   make smoke TOPO=2n8r HOSTFILE=/path/to/hostfile
#
# Other variables: JOBS, BUILD_DIR, OUT, SWEEP, HIP_ARCH.

SHELL := /usr/bin/env bash
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
JOBS ?= $(shell nproc 2>/dev/null || echo 4)
BUILD_DIR ?= $(ROOT)/build
OUT ?= $(ROOT)/dist/coccl
RCCL_SRC ?=
CODECS_DIR ?=
TOPO ?= 1n4r
SIZE ?= 67108864
ITERS ?= 5
HOSTFILE ?=
SMOKE_CFG ?=
SWEEP ?=
HIP_ARCH ?=
MPI_HOME ?=

# Use a sibling coccl-codecs-dcu checkout if CODECS_DIR was not given.
ifeq ($(strip $(CODECS_DIR)),)
  ifneq ($(wildcard $(ROOT)/../coccl-codecs-dcu/Makefile),)
    CODECS_DIR := $(abspath $(ROOT)/../coccl-codecs-dcu)
  endif
endif

RECURSE = $(MAKE) --no-print-directory RCCL_SRC="$(RCCL_SRC)" \
          CODECS_DIR="$(CODECS_DIR)" BUILD_DIR="$(BUILD_DIR)" JOBS="$(JOBS)" \
          HIP_ARCH="$(HIP_ARCH)"

.PHONY: all new prepare rccl-build stage codecs tests check smoke package \
        calibrate calibrate-run calibrate-clean tests-clean clean help check-compliance

all: new

new:
	@$(RECURSE) prepare
	@$(RECURSE) rccl-build
	@$(RECURSE) stage
	@$(RECURSE) codecs
	@echo "==> build ready in $(BUILD_DIR)  (source $(BUILD_DIR)/env.sh)"

prepare:
	@test -n "$(strip $(RCCL_SRC))" || \
	  { echo "error: set RCCL_SRC=/path/to/rccl-2.22.3 source tree" >&2; exit 2; }
	@./scripts/prepare.sh "$(RCCL_SRC)"

rccl-build:
	@test -n "$(strip $(RCCL_SRC))" || \
	  { echo "error: set RCCL_SRC=/path/to/rccl-2.22.3 source tree" >&2; exit 2; }
	@./scripts/build.sh "$(RCCL_SRC)" "$(JOBS)"

stage:
	@test -n "$(strip $(RCCL_SRC))" || \
	  { echo "error: set RCCL_SRC=/path/to/rccl-2.22.3 source tree" >&2; exit 2; }
	@./scripts/stage.sh "$(RCCL_SRC)" "$(BUILD_DIR)"

codecs:
	@if [ -z "$(strip $(CODECS_DIR))" ]; then \
	  echo "==> no codecs directory found (set CODECS_DIR); skipping codec plugins"; \
	else \
	  ./scripts/build-codecs.sh "$(CODECS_DIR)" "$(BUILD_DIR)" "$(JOBS)"; \
	fi

tests:
	@test -f "$(BUILD_DIR)/lib/librccl.so" || \
	  { echo "error: $(BUILD_DIR)/lib/librccl.so missing; run 'make new' first" >&2; exit 1; }
	@$(MAKE) -C "$(ROOT)/tests" -j"$(JOBS)" \
	  RCCL_INC="$(BUILD_DIR)/include" \
	  RCCL_LIBDIR="$(BUILD_DIR)/lib" \
	  BUILD="$(BUILD_DIR)/tests" MPI_HOME="$(MPI_HOME)" \
	  COCCL_HCU_LOG="$(ROOT)/scripts/hcu-build-log.sh" \
	  $(if $(strip $(HIP_ARCH)),HIP_ARCH="$(HIP_ARCH)")

check:
	@./scripts/check.sh "$(BUILD_DIR)"

check-compliance:
	@bash tests/check-compliance.sh

smoke: tests
	@COCCL_BUILD="$(BUILD_DIR)" TOPO="$(TOPO)" SIZE="$(SIZE)" ITERS="$(ITERS)" \
	  HOSTFILE="$(HOSTFILE)" SMOKE_CFG="$(SMOKE_CFG)" MPI_HOME="$(MPI_HOME)" \
	  ./scripts/smoke.sh

package:
	@./scripts/package.sh "$(BUILD_DIR)" "$(OUT)"

calibrate:
	@$(MAKE) -C "$(ROOT)/tools/calibrate" -j"$(JOBS)" \
	  RCCL_INC="$(BUILD_DIR)/include" RCCL_LIBDIR="$(BUILD_DIR)/lib" \
	  MPI_HOME="$(MPI_HOME)"

calibrate-run: calibrate
	@COCCL_BUILD="$(BUILD_DIR)" MPI_HOME="$(MPI_HOME)" ./scripts/calibrate.sh $(if $(strip $(SWEEP)),"$(SWEEP)")

calibrate-clean:
	@$(MAKE) -C "$(ROOT)/tools/calibrate" clean

tests-clean:
	@$(MAKE) -C "$(ROOT)/tests" BUILD="$(BUILD_DIR)/tests" clean

clean:
	rm -rf "$(BUILD_DIR)" "$(ROOT)/dist" "$(ROOT)/tools/calibrate/calibrate"

help:
	@awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$(ROOT)/Makefile"
