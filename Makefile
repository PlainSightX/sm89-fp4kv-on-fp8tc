CUDA ?= /usr/local/cuda
ARCH ?= sm_89
NVCC ?= $(CUDA)/bin/nvcc
CXX ?= g++

empty :=
space := $(empty) $(empty)
BUILD ?= build/$(subst $(space),+,$(strip $(ARCH)))

PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
NVFLAGS := -std=c++17 -O3 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC

SHARED_LIB := $(BUILD)/libsm89_fp4kv.so
CUDA_TEST_BIN := $(BUILD)/test_sm89_fp4kv_cuda

.PHONY: all lib test clean

all: lib $(CUDA_TEST_BIN)

lib: $(SHARED_LIB)

$(BUILD):
	mkdir -p $@

$(BUILD)/sm89_fp4kv_kernels.o: csrc/sm89_fp4kv_kernels.cu include/sm89_fp4kv.hpp | $(BUILD)
	$(NVCC) -Iinclude $(NVFLAGS) -c $< -o $@

$(SHARED_LIB): $(BUILD)/sm89_fp4kv_kernels.o
	$(NVCC) $(NVFLAGS) -shared $^ -o $@

$(CUDA_TEST_BIN): tests/test_sm89_fp4kv_cuda.cu $(SHARED_LIB)
	$(NVCC) -Iinclude $(NVFLAGS) $< -L$(BUILD) -lsm89_fp4kv -Xlinker -rpath,$(abspath $(BUILD)) -o $@

test: $(CUDA_TEST_BIN)
	$(abspath $(CUDA_TEST_BIN))

clean:
	rm -rf build $(SHARED_LIB) $(CUDA_TEST_BIN) $(BUILD)/sm89_fp4kv_kernels.o
