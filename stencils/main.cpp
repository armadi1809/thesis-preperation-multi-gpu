#include <cuda.h>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

// Prefetch each GPU's slice before timing, so Unified Memory migration
// is excluded from the measurement.
#ifndef PREFETCH
#define PREFETCH 0
#endif

// Each GPU keeps its slice (plus one halo cell per side) in device memory
// and only exchanges the boundary values with its neighbours each iteration.
#ifndef HALO
#define HALO 0
#endif

// With HALO: keep the per-GPU segments (slice + halos) in one Unified Memory
// allocation instead of device memory. Segments are padded to 2 MiB so no
// page is shared between GPUs.
#ifndef UNIFIED
#define UNIFIED 0
#endif

// With HALO: use halos of width k (stencil radius * iterations), filled once
// before the loop. Each iteration recomputes a region one cell narrower per
// side, so no data is exchanged between GPUs inside the loop.
#ifndef WIDE
#define WIDE 0
#endif

void check(CUresult err)
{
    if (err != CUDA_SUCCESS)
    {
        const char *msg;
        cuGetErrorString(err, &msg);
        std::cerr << msg << std::endl;
        std::exit(1);
    }
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? std::stoi(argv[1]) : 8;
    int k = argc > 2 ? std::stoi(argv[2]) : 2;

    int num_gpus = argc > 3 ? std::stoi(argv[3]) : 2;
    int count = n / num_gpus;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    int w = WIDE ? k : 1; // halo width per side (HALO only)
    int local_n = count + 2 * w;

    if (HALO && w > count)
    {
        std::cerr << "halo width " << w << " exceeds slice size " << count << "\n";
        return 1;
    }

    std::vector<CUdevice> devices(num_gpus);
    std::vector<CUcontext> contexts(num_gpus);
    std::vector<CUmodule> modules(num_gpus);
    std::vector<CUfunction> kernels(num_gpus);

    std::vector<CUdeviceptr> cur(num_gpus), nxt(num_gpus);

    check(cuInit(0));

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuDeviceGet(&devices[g], g));

        check(cuDevicePrimaryCtxRetain(
            &contexts[g], devices[g]));

        check(cuCtxSetCurrent(contexts[g]));

        check(cuModuleLoad(
            &modules[g], "stencil.ptx"));

        check(cuModuleGetFunction(
            &kernels[g], modules[g], "stencil_direct"));

#if HALO && !UNIFIED
        // Layout: [left halo | count elements | right halo].
        check(cuMemAlloc(&cur[g], local_n * sizeof(float)));
        check(cuMemAlloc(&nxt[g], local_n * sizeof(float)));
#endif
    }

    check(cuCtxSetCurrent(contexts[0]));

#if HALO && UNIFIED
    size_t page = 2 << 20;
    size_t seg = (local_n * sizeof(float) + page - 1) / page * page;

    CUdeviceptr cur_base, nxt_base;
    check(cuMemAllocManaged(&cur_base, num_gpus * seg, CU_MEM_ATTACH_GLOBAL));
    check(cuMemAllocManaged(&nxt_base, num_gpus * seg, CU_MEM_ATTACH_GLOBAL));

    for (int g = 0; g < num_gpus; g++)
    {
        cur[g] = cur_base + g * seg;
        nxt[g] = nxt_base + g * seg;
    }
#endif

    CUdeviceptr xs, ys;

    check(cuMemAllocManaged(
        &xs, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    check(cuMemAllocManaged(
        &ys, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    // Initialize input on the CPU.
    float *input = reinterpret_cast<float *>(xs);

    for (int i = 0; i < n; i++)
        input[i] = 3.0f * i;

#if PREFETCH
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

        size_t offset = size_t(g) * count * sizeof(float);
        size_t bytes = size_t(count) * sizeof(float);

        check(cuMemPrefetchAsync(xs + offset, bytes, devices[g], nullptr));
        check(cuMemPrefetchAsync(ys + offset, bytes, devices[g], nullptr));
    }

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuCtxSynchronize());
    }
#endif

#if HALO
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

        size_t left = (size_t(g) * count + n - w) % n;
        size_t mine = size_t(g) * count;
        size_t right = (size_t(g) + 1) * count % n;

        check(cuMemcpy(cur[g], xs + left * sizeof(float),
                       w * sizeof(float)));
        check(cuMemcpy(cur[g] + w * sizeof(float),
                       xs + mine * sizeof(float),
                       count * sizeof(float)));
        check(cuMemcpy(cur[g] + (w + count) * sizeof(float),
                       xs + right * sizeof(float),
                       w * sizeof(float)));
    }

#if UNIFIED
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemPrefetchAsync(cur[g], seg, devices[g], nullptr));
        check(cuMemPrefetchAsync(nxt[g], seg, devices[g], nullptr));
    }

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuCtxSynchronize());
    }
#endif
#endif
    // futhark stencil can a realostic compiler do this
    // unified memory with explicit mempry management..

    auto start = std::chrono::steady_clock::now();
    // Stencil iterations.
    for (int j = 0; j < k; j++)
    {
#if HALO && !WIDE
        // Exchange all halos before launching any kernel, so no copy is
        // queued behind a neighbour's running kernel.
        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

            int left = (g + num_gpus - 1) % num_gpus;
            int right = (g + 1) % num_gpus;

            // Halos are left neighbour's last and right neighbour's first element.
#if UNIFIED
            check(cuMemcpyAsync(
                cur[g],
                cur[left] + count * sizeof(float),
                sizeof(float), nullptr));
            check(cuMemcpyAsync(
                cur[g] + (count + 1) * sizeof(float),
                cur[right] + sizeof(float),
                sizeof(float), nullptr));
#else
            check(cuMemcpyPeerAsync(
                cur[g], contexts[g],
                cur[left] + count * sizeof(float), contexts[left],
                sizeof(float), nullptr));
            check(cuMemcpyPeerAsync(
                cur[g] + (count + 1) * sizeof(float), contexts[g],
                cur[right] + sizeof(float), contexts[right],
                sizeof(float), nullptr));
#endif
        }
#endif

        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

#if HALO
#if WIDE
            // Valid input region shrinks by one cell per side each iteration.
            int first = j + 1, len = local_n - 2 * (j + 1);
#else
            int first = 1, len = count;
#endif
            blocks = (len + threads - 1) / threads;
            void *args[] = {
                &cur[g], &nxt[g], &local_n, &first, &len};
#else
            int offset = g * count;
            void *args[] = {
                &xs, &ys, &n, &offset, &count};
#endif

            check(cuLaunchKernel(
                kernels[g],
                blocks, 1, 1,
                threads, 1, 1,
                0, nullptr,
                args, nullptr));
        }

        // Wait for all GPUs.
        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));
            check(cuCtxSynchronize());
        }

#if HALO
        std::swap(cur, nxt);
#else
        std::swap(xs, ys);
#endif
    }

    auto end = std::chrono::steady_clock::now();

#if HALO
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemcpy(xs + size_t(g) * count * sizeof(float),
                       cur[g] + w * sizeof(float),
                       count * sizeof(float)));
    }
#endif

    double ms = std::chrono::duration<double, std::milli>(
                    end - start)
                    .count();

    std::cout << "Execution time: " << ms << " ms\n";

    // Print result.
    float *result = reinterpret_cast<float *>(xs);

    for (int i = 0; i < std::min(n, 16); i++)
        std::cout << result[i] << " ";

    std::cout << "\n";

    // Free Unified Memory.
    check(cuCtxSetCurrent(contexts[0]));
    check(cuMemFree(xs));
    check(cuMemFree(ys));

#if HALO && UNIFIED
    check(cuMemFree(cur_base));
    check(cuMemFree(nxt_base));
#endif

    // Cleanup.
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

#if HALO && !UNIFIED
        check(cuMemFree(cur[g]));
        check(cuMemFree(nxt[g]));
#endif

        check(cuModuleUnload(modules[g]));
        check(cuCtxSetCurrent(nullptr));
        check(cuDevicePrimaryCtxRelease(devices[g]));
    }
}