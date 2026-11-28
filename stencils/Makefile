NVCC = nvcc
ARCH = compute_80
CXXFLAGS = -O3

N ?= 8
K ?= 2

SIZES ?= 1024 65536 1048576 16777216 67108864 268435456
ITERATIONS ?= 1 10 100
RUNS ?= 5

.PHONY: all run direct buffered benchmark clean

all: stencil_direct stencil_buffered

stencil.ptx: stencil.cu
	$(NVCC) -ptx -arch=$(ARCH) $< -o $@

stencil_direct: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DBUFFERED=0 $< -lcuda -o $@

stencil_buffered: main.cpp stencil.ptx
	$(NVCC) $(CXXFLAGS) -DBUFFERED=1 $< -lcuda -o $@

direct: stencil_direct
	./stencil_direct $(N) $(K)

buffered: stencil_buffered
	./stencil_buffered $(N) $(K)

run: all
	@echo "Direct stencil (n=$(N), k=$(K))"
	./stencil_direct $(N) $(K)
	@echo "Buffered stencil (n=$(N), k=$(K))"
	./stencil_buffered $(N) $(K)

benchmark: all
	@set -e; \
	for n in $(SIZES); do \
		for k in $(ITERATIONS); do \
			for r in $$(seq 1 $(RUNS)); do \
				echo "Direct: n=$$n k=$$k run=$$r"; \
				./stencil_direct $$n $$k; \
				echo "Buffered: n=$$n k=$$k run=$$r"; \
				./stencil_buffered $$n $$k; \
			done; \
		done; \
	done

clean:
	rm -f stencil_direct stencil_buffered stencil.ptx