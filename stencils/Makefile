NVCC = nvcc
ARCH = compute_80
CXXFLAGS = -O3

N ?= 8
K ?= 2
G ?= 2

SIZES ?= 1024 65536 1048576 16777216 67108864 268435456
ITERATIONS ?= 10 100
GPUS ?= 1 2
RUNS ?= 5
RESULTS ?= benchmark_results.csv

.PHONY: all run direct buffered benchmark clean

all: stencil_direct stencil_buffered

stencil.ptx: stencil.cu
	$(NVCC) -ptx -arch=$(ARCH) $< -o $@

stencil_direct: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DBUFFERED=0 $< -lcuda -o $@

stencil_buffered: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DBUFFERED=1 $< -lcuda -o $@

direct: stencil_direct
	./stencil_direct $(N) $(K) $(G)

buffered: stencil_buffered
	./stencil_buffered $(N) $(K) $(G)

run: all
	@echo "Direct stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_direct $(N) $(K) $(G)
	@echo "Buffered stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_buffered $(N) $(K) $(G)

# Writes CSV rows (variant,gpus,n,k,run,ms) to stdout and $(RESULTS).
benchmark: all
	@set -e; \
	echo "variant,gpus,n,k,run,ms" > $(RESULTS); \
	cat $(RESULTS); \
	for n in $(SIZES); do \
		for k in $(ITERATIONS); do \
			for g in $(GPUS); do \
				for r in $$(seq 1 $(RUNS)); do \
					for v in direct buffered; do \
						out=$$(./stencil_$$v $$n $$k $$g); \
						ms=$$(echo "$$out" | awk '/Execution time:/ {print $$3}'); \
						echo "$$v,$$g,$$n,$$k,$$r,$$ms" | tee -a $(RESULTS); \
					done; \
				done; \
			done; \
		done; \
	done

clean:
	rm -f stencil_direct stencil_buffered stencil.ptx