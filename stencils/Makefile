NVCC = nvcc
ARCH = compute_80
CXXFLAGS = -O3

N ?= 8
K ?= 2
G ?= 2

SIZES ?= 16777216 67108864 268435456
ITERATIONS ?= 10 100
GPUS ?= 1 2
PREFETCH ?= 0 1
VARIANTS ?= direct halo halo_unified halo_wide
RUNS ?= 5
RESULTS ?= benchmark_results.csv

.PHONY: all run direct halo halo_unified halo_wide benchmark clean

all: stencil_direct stencil_direct_prefetch stencil_halo stencil_halo_unified stencil_halo_wide

stencil.ptx: stencil.cu
	$(NVCC) -ptx -arch=$(ARCH) $< -o $@

stencil_direct: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) $< -lcuda -o $@

stencil_direct_prefetch: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DPREFETCH=1 $< -lcuda -o $@

stencil_halo: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DHALO=1 $< -lcuda -o $@

stencil_halo_unified: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DHALO=1 -DUNIFIED=1 $< -lcuda -o $@

stencil_halo_wide: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DHALO=1 -DUNIFIED=1 -DWIDE=1 $< -lcuda -o $@

# Reference only, not part of `all` or `benchmark`.
stencil_buffered: buffered.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) $< -lcuda -o $@

direct: stencil_direct
	./stencil_direct $(N) $(K) $(G)

halo: stencil_halo
	./stencil_halo $(N) $(K) $(G)

halo_unified: stencil_halo_unified
	./stencil_halo_unified $(N) $(K) $(G)

halo_wide: stencil_halo_wide
	./stencil_halo_wide $(N) $(K) $(G)

run: all
	@echo "Direct stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_direct $(N) $(K) $(G)
	@echo "Halo stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_halo $(N) $(K) $(G)
	@echo "Unified-memory halo stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_halo_unified $(N) $(K) $(G)
	@echo "Wide-halo (no exchange) stencil (n=$(N), k=$(K), gpus=$(G))"
	./stencil_halo_wide $(N) $(K) $(G)

# Writes CSV rows (variant,prefetch,gpus,n,k,run,ms) to stdout and $(RESULTS).
benchmark: all
	@set -e; \
	echo "variant,prefetch,gpus,n,k,run,ms" > $(RESULTS); \
	cat $(RESULTS); \
	for n in $(SIZES); do \
		for k in $(ITERATIONS); do \
			for g in $(GPUS); do \
				for r in $$(seq 1 $(RUNS)); do \
					for p in $(PREFETCH); do \
						if [ $$p = 1 ]; then s=_prefetch; else s=; fi; \
						for v in $(VARIANTS); do \
							[ $$v != direct ] && [ $$p = 1 ] && continue; \
							out=$$(./stencil_$$v$$s $$n $$k $$g); \
							ms=$$(echo "$$out" | awk '/Execution time:/ {print $$3}'); \
							echo "$$v,$$p,$$g,$$n,$$k,$$r,$$ms" | tee -a $(RESULTS); \
						done; \
					done; \
				done; \
			done; \
		done; \
	done

clean:
	rm -f stencil_direct stencil_direct_prefetch stencil_halo stencil_halo_unified stencil_halo_wide stencil_buffered stencil.ptx