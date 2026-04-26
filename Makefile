CXX       := clang++
CXXFLAGS  := -std=c++17 -O2 -g
NVCC      := nvcc
NVCCFLAGS := -std=c++17 -g

CPU_SRCS  := $(wildcard bench/cpu/*.cpp)
CPU_BINS  := $(patsubst bench/cpu/%.cpp,bin/cpu/%,$(CPU_SRCS))
CUDA_SRCS := $(wildcard bench/cuda/*.cu)
CUDA_BINS := $(patsubst bench/cuda/%.cu,bin/cuda/%,$(CUDA_SRCS))

bin/cpu:
	mkdir -p $@

bin/cuda:
	mkdir -p $@

bin/cpu/%: bench/cpu/%.cpp ops/ops.cpp bench/bench.cpp | bin/cpu
	$(CXX) $(CXXFLAGS) $^ -o $@

bin/cuda/%: bench/cuda/%.cu ops/ops.cpp kernels/kernels.cu bench/bench.cpp | bin/cuda
	$(NVCC) $(NVCCFLAGS) $^ -o $@

cpu: $(CPU_BINS)
cuda: $(CUDA_BINS)
all: cpu cuda

run-cpu-%: bin/cpu/%
	./$<

run-cuda-%: bin/cuda/%
	./$<

clean:
	rm -rf bin ops/*.o kernels/*.o
